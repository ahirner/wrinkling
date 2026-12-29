import base64
import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter


PREFILL_LAYERS = 28
FORGE = Path(__file__).resolve().parents[2] / "build/glimmer-ane/third_party/anemll-forge/coreai"


def require_ane(models):
    if str(FORGE) not in sys.path:
        sys.path.append(str(FORGE))
    from inspect_coreai_cache import inspect_package

    build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    cache = Path.home() / "Library/Caches/coreai-cache"
    for model in models:
        placement = inspect_package(model.path, model.function_names, cache, build, sys.executable)
        if placement["status"] != "fully_ane":
            raise RuntimeError(f"Expected ANE placement for {model.path.name}, got {placement['status']}")


def verified_path(tokens, parents, predictions, remaining, eos):
    children = {(parent, token): i for i, (parent, token) in enumerate(zip(parents, tokens)) if i}
    path = [0]
    while len(path) < remaining:
        token = int(predictions[path[-1]])
        child = children.get((path[-1], token))
        if token in eos or child is None:
            break
        path.append(child)
    return path


def prompt_tokens(processor, bos, request):
    ids, images = [bos], {}
    for segment in request.get("prompt_segments") or [{"text": request["prompt"]}]:
        if "ids" in segment:
            tokens = segment["ids"]
        elif "text" in segment:
            tokens = processor.tokenizer.encode(segment["text"], add_special_tokens=False)
        else:
            from PIL import Image

            data = base64.b64decode(segment["image"]["data"], validate=True)
            with Image.open(BytesIO(data)) as image:
                batch = processor(text=processor.image_token, images=[image], add_special_tokens=False)
            images[len(ids), hashlib.sha256(data).digest()] = batch
            tokens = batch["input_ids"][0].tolist()
        ids.extend(tokens[1:] if len(ids) == 1 and tokens[:1] == [bos] else tokens)
    return ids, images


class GlimmerSession:
    propose = None

    def __init__(self, path, context, max_patches, *, cache_prefix=True):
        from ane_spec import DRAFT, MLX, make_tree_drafter
        from mlx_vlm import load
        from mlx_vlm.speculative.drafters import load_drafter

        self.context = context
        self.cache_prefix = cache_prefix
        config = json.loads((Path(MLX) / "generation_config.json").read_text())
        self.bos, self.eos = config["bos_token_id"], set(config["eos_token_id"])
        target, self.processor = load(MLX, lazy=True)
        vision = self.processor.image_processor
        vision.max_image_tokens = min(vision.max_image_tokens, max_patches // vision.merge_size**2)
        self.drafter, _ = load_drafter(DRAFT)
        self.tree = make_tree_drafter(self.drafter, target, propose=self.propose)
        self.model = self._load(path, target)
        self.reset()

    def reset(self):
        self.session = None
        self.prefix = []
        self.pending = self.cache = None

    @staticmethod
    def _embed_images(target, images):
        import mlx.core as mx

        batches = list(images.values())
        ids = mx.concatenate([batch["input_ids"] for batch in batches], axis=1)
        inputs = {k: mx.concatenate([batch[k] for batch in batches]) for k in ("pixel_values", "image_grid_thw")}
        encoded = target.get_input_embeddings(ids, **inputs).inputs_embeds
        mx.eval(encoded)
        embeddings = []
        cursor = 0
        for (start, _), batch in images.items():
            end = cursor + batch["input_ids"].shape[1]
            embeddings.append((start, encoded[:, cursor:end]))
            cursor = end
        return embeddings

    def _replace_prompt(self, ids, images, session):
        self.reset()
        return 0

    def _prefill(self, ids, images, session, check_cancelled):
        from ane_spec import DWIN

        reused = len(self.prefix)
        if self.session == session and len(ids) > reused and ids[:reused] == self.prefix:
            images = {}
        else:
            reused = self._replace_prompt(ids, images, session)
        first, vision_ms = self._append(ids[reused:], images, check_cancelled)
        pending = self.pending.shape[-2]
        if self.cache is None or pending == DWIN:
            self.cache = self.drafter.make_cache()
            for layer in self.cache:
                layer.offset = len(ids) - pending
        return first, reused, vision_ms

    def generate(self, request, cancelled, emit):
        from tokenizers.decoders import DecodeStream

        def check_cancelled():
            if cancelled.is_set():
                raise InterruptedError

        start = perf_counter()
        ids, images = prompt_tokens(self.processor, self.bos, request)
        budget = self.context - len(ids)
        requested = request["max_new_tokens"]
        if budget < 1 or (requested > budget and not request.get("max_new_tokens_is_default")):
            return dict(error="Context length exceeded", code="context_length_exceeded", context_overflow=dict(
                prompt_tokens=len(ids), context_length=self.context, completion_tokens=max(requested, 0)))
        limit = min(budget, requested) if requested > 0 else budget
        session = (request.get("session_id"), tuple(images))
        check_cancelled()
        first, reused, vision_ms = self._prefill(ids, images, session, check_cancelled)
        prefilled = perf_counter()
        backend = self.processor.tokenizer.backend_tokenizer
        decoder = DecodeStream(skip_special_tokens=False)
        generated, batch = [], [first]
        stops = set(request["stop"])
        matched = None
        while True:
            check_cancelled()
            for token in batch:
                generated.append(token)
                if token in self.eos:
                    break
                text = decoder.step(backend, token)
                if text in stops:
                    matched = text
                    break
                if text:
                    emit(text)
            if matched or generated[-1] in self.eos or len(generated) == limit:
                break
            batch = self._verify(generated[-1], limit - len(generated))
        end = perf_counter()
        stopped = matched is not None or generated[-1] in self.eos
        # The last prediction has no KV row yet. Muse supplies the EOT in the next prompt.
        if matched:
            self.reset()
        else:
            self.prefix = ids + generated[:-1]
            self.session = session
        return dict(done=True, finish_reason="stop" if stopped else "length", matched_stop=matched,
                    generated_token_ids=generated[:-1] if stopped else generated,
                    prompt_tokens=len(ids), completion_tokens=len(generated), reused_prompt_tokens=reused,
                    prefilled_prompt_tokens=len(ids) - reused, vision_encoder_ms=vision_ms,
                    prefill_ms=(prefilled - start) * 1000, decode_ms=(end - prefilled) * 1000,
                    total_ms=(end - start) * 1000)


class Glimmer(GlimmerSession):
    def _load(self, directory, target):
        from glimmer_rt import GlimmerANE

        model = GlimmerANE(directory)
        if self.context > model.ctx:
            raise ValueError(f"ANE context cannot exceed {model.ctx} tokens")
        model.load()
        require_ane([*model.models, model.head_m])
        print(f"Verified ANE placement for 52 layers and head. Prefill starts with {PREFILL_LAYERS} GPU layers.", flush=True)
        return model

    def reset(self):
        super().reset()
        if hasattr(self.model, "_ecache"):
            self.model._ecache.clear()

    def _cold_prefill(self, ids, images, check_cancelled):
        from ane_spec import MLX
        from hybrid_prefill import Hybrid
        from mlx_vlm.utils import load_model

        # Only the shared embeddings and output head are needed by DFlash during decoding.
        target = load_model(Path(MLX), lazy=True)
        target.language_model.model.embed_tokens = self.drafter.embed_tokens
        hybrid = Hybrid(target, self.model, PREFILL_LAYERS // 4)
        with hybrid.pool:
            start = perf_counter()
            embeddings = self._embed_images(target, images) if images else []
            vision_ms = (perf_counter() - start) * 1000 if images else 0.0
            logits, self.pending = hybrid.prefill(ids, images=embeddings, check_cancelled=check_cancelled)
        return logits, vision_ms

    def _append(self, ids, images, check_cancelled):
        import numpy as np
        from ane_spec import DWIN

        if self.pending is None:
            logits, vision_ms = self._cold_prefill(ids, images, check_cancelled)
            return int(logits[-1].argmax()), vision_ms

        features = [self.pending]
        for a, b in self.model.segments(len(ids), self.model.pos):
            check_cancelled()
            logits = self.model.step(ids[a:b], want_logits=b == len(ids))
            if b > len(ids) - DWIN:
                features.append(self.model.features(b - a))
        self.pending = np.concatenate(features)[-DWIN:]
        return int(logits[-1].argmax()), 0.0

    def _verify(self, anchor, remaining):
        if self.model.pos + self.drafter.config.block_size > self.context:
            token = self.model.step([anchor], argmax=True)
            self.pending = self.model.features(1)
            return [int(token[0])]
        import mlx.core as mx

        hidden = mx.array(self.pending[None], dtype=mx.bfloat16)
        tokens, parents, depth, mask = self.tree(anchor, hidden, self.cache)
        predictions = self.model.step(tokens, commit=False, argmax=True, tree=(depth, mask))
        path = verified_path(tokens, parents, predictions, remaining, self.eos)
        self.model.commit_path(path)
        self.pending = self.model.features(path)
        return [int(predictions[i]) for i in path]
