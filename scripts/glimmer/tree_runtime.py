"""Verify DFlash2 trees on MLX and prepare the next draft's context on ANE."""

import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_vlm.models.base import scaled_dot_product_attention
from mlx_vlm.models.cache import BufferedRotatingKVCache, KVCache

from ane_runtime import GlimmerSession, require_ane, verified_path


PREFILL_CHUNK = 512
# A full prompt chunk needs about 32 ANE calls. Leave at least 128 GPU
# tokens to cover those calls before the first draft needs the result.
MIN_OVERLAP_TOKENS = 128


def can_cache_prefix(ids, images):
    # Shorter prompts project the first chunk together with the tail on the GPU.
    return (len(ids) >= PREFILL_CHUNK + MIN_OVERLAP_TOKENS
            and all(start >= PREFILL_CHUNK for start, _ in images))


class ANEProjector:
    def __init__(self, path):
        import coreai_bridge as bridge

        model = bridge.Model(path, compute="ane")
        early = model.function("early")
        finish = model.function("finish")
        require_ane([model])
        inputs = {name: early.buffer("input", name) for name in early.input_names}
        self.inputs = [inputs[f"x{i}"] for i in range(len(inputs))]
        partial = early.buffer("output", "partial")
        self.last = finish.buffer("input", "last")
        self.output = finish.buffer("output", "kv")
        self.early = bridge.Plan([early.bind(inputs, {"partial": partial})])
        self.finish = bridge.Plan([finish.bind({"partial": partial, "last": self.last}, {"kv": self.output})])
        self.early.run()
        self.finish.run()

    def run(self, early, last):
        for buf, rows in zip(self.inputs, np.asarray(early), strict=True):
            buf.np[0, :, 0, :len(rows)] = rows.T
        self.early.run()
        rows = np.asarray(last)[0]
        self.last.np[0, :, 0, :len(rows)] = rows.T
        self.finish.run()

    def prefill(self, taps):
        width = self.output.np.shape[-1]
        kv = np.empty((1, taps.shape[1], self.output.np.shape[1]), dtype=np.float16)
        for start in range(0, taps.shape[1], width):
            batch = taps[:, start:start + width]
            self.run(batch[:-1], batch[-1:])
            kv[0, start:start + width] = self.output.np[0, :, 0, :batch.shape[1]].T
        return kv

    def select(self, path):
        return mx.array(self.output.np[0, :, 0, :].T[path][None], dtype=mx.bfloat16)


def top_candidates(logits, k):
    # Balance Glimmer's two top-16 passes at 1,804 logits per shard and 1,792 finalists.
    count = 112 if logits.shape[1] == 202048 else 64
    shards = logits.reshape(logits.shape[0], count, -1)
    local = mx.argpartition(shards, -k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(shards, local, axis=-1).reshape(logits.shape[0], -1)
    winners = mx.argpartition(scores, -k, axis=-1)[:, -k:]
    offsets = mx.arange(shards.shape[1], dtype=local.dtype)[None, :, None] * shards.shape[2]
    return mx.take_along_axis((local + offsets).reshape(scores.shape), winners, axis=-1)


class MLXVerifier:
    def __init__(self, target, tap_ids, projector):
        self.lm = target.language_model
        self.body = self.lm.model
        self.taps = tap_ids
        self.projector = projector
        config = self.body.args
        shape = (config.num_attention_heads, config.num_key_value_heads, config.head_dim)
        self.m5 = mx.device_info().get("device_name") == "Apple M5 Pro" and shape == (32, 2, 128)
        self.reset()

    def reset(self):
        self.cache = [
            BufferedRotatingKVCache(self.body.sliding_window, buffer_size=PREFILL_CHUNK)
            if layer.is_sliding else KVCache()
            for layer in self.body.layers
        ]
        self.sliding = self.cache[self.body.sliding_attention_idx]

    @property
    def pos(self):
        return self.cache[self.body.full_attention_idx].offset

    def _embed(self, ids):
        return self.body.embed_norm(self.body.embed_tokens(mx.array([ids], dtype=mx.int32)))

    def _predict(self, hidden):
        logits = self.lm.lm_head(hidden) * self.lm.output_multiplier
        cap = self.lm.final_logit_softcapping
        return mx.argmax(mx.tanh(logits / cap) * cap, axis=-1)[0]

    def prefill(self, ids, images=(), *, last=True, capture=False):
        pos = self.pos
        hidden = self._embed(ids)
        for offset, image in images:
            start = max(pos, offset)
            end = min(pos + len(ids), offset + image.shape[1])
            if start < end:
                hidden[:, start - pos:end - pos] = image[:, start - offset:end - offset]
        taps = []
        out = self.body(None, inputs_embeds=hidden, cache=self.cache,
                        capture_layer_ids=self.taps if capture else None, hidden_sink=taps)
        result = self._predict(out[:, -1:]) if last else out
        mx.eval(result, *taps)
        return result, taps

    def verify(self, ids, depths, ancestors):
        n = len(ids)
        positions = self.pos + mx.array(depths, dtype=mx.int32)
        if self.m5 and n == 16:
            from m5_tree import branch_paths, tree_attention

            full = sliding = branch_paths(ancestors)
            attention = tree_attention
        else:
            branch = mx.array(ancestors)
            full = mx.concatenate([mx.ones((n, self.pos), dtype=mx.bool_), branch], axis=1)
            first = self.sliding.start_position + self.sliding._planned_drop(n)
            visible = mx.arange(first, self.pos)[None, :] + self.body.sliding_window > positions[:, None]
            sliding = mx.concatenate([visible, branch], axis=1)
            attention = scaled_dot_product_attention

        hidden = self._embed(ids)
        taps = []
        for i, (layer, cache) in enumerate(zip(self.body.layers, self.cache)):
            mask = sliding if layer.is_sliding else full
            hidden = layer(hidden, mask=mask, cache=cache, positions=positions, attention_fn=attention)
            # Start the GPU while Python builds the graph up to the first ANE submission.
            if self.m5 and i == 3:
                mx.async_eval(hidden)
            if i in self.taps:
                taps.append(hidden)
                if i == self.taps[-2]:
                    early = mx.concatenate(taps, axis=0).astype(mx.float16)
                    mx.async_eval(early)
                elif i == self.taps[-1]:
                    last = hidden.astype(mx.float16)
                    mx.async_eval(last)

        # Queue the GPU tail before waiting for either ANE input.
        predictions = self._predict(self.body.norm(hidden))
        mx.async_eval(predictions)
        self.projector.run(early, last)
        return predictions.tolist()

    def commit(self, n, path):
        indices = mx.array(path, dtype=mx.int32)
        keep = len(path)
        for cache in self.cache:
            if path[-1] + 1 != keep:
                end = cache._idx if isinstance(cache, BufferedRotatingKVCache) else cache.offset
                start = end - n
                for buf in (cache.keys, cache.values):
                    buf[:, :, start:start + keep] = mx.take(buf[:, :, start:end], indices, axis=2)
            cache.trim(n - keep)
        return self.projector.select(path)


class TreeGlimmer(GlimmerSession):
    def _load(self, path, target):
        limit = target.language_model.args.max_position_embeddings
        if self.context > limit:
            raise ValueError(f"Glimmer context cannot exceed {limit} tokens")
        self.target = target
        projector = ANEProjector(path)
        verifier = MLXVerifier(target, self.drafter.config.target_layer_ids, projector)
        if os.getenv("GLIMMER_INT8_PREFILL", "1" if verifier.m5 else "0") == "1":
            if not verifier.m5:
                raise ValueError("INT8 prefill requires Glimmer 1.5 on an Apple M5 Pro")
            from m5_prefill import enable_int8_prefill

            enable_int8_prefill(verifier.body)
            print("Enabled grouped INT8 prefill on M5 Pro.", flush=True)
        backend = "M5 Pro" if verifier.m5 else "MLX"
        print(f"Verified both ANE draft projection stages. Using {backend} tree attention.", flush=True)
        return verifier

    def reset(self):
        super().reset()
        self.model.reset()
        self.checkpoint = None

    def _replace_prompt(self, ids, images, session):
        checkpoint = self.checkpoint
        matches = (checkpoint is not None and self.session is not None and self.session[0] == session[0]
                   and can_cache_prefix(ids, images) and ids[:PREFILL_CHUNK] == self.prefix[:PREFILL_CHUNK])
        self.reset()
        if not matches:
            return 0
        self.checkpoint = checkpoint
        states, self.pending = checkpoint
        for layer, state in zip(self.model.cache, states, strict=True):
            layer.offset = PREFILL_CHUNK
            layer.state = state
        return PREFILL_CHUNK

    def _project(self, hidden):
        draft = self.drafter
        context = draft.hidden_norm(draft.fc(hidden))
        return mx.concatenate([x for layer in draft.layers for x in layer.self_attn._project_kv(context)], axis=-1)

    def _append(self, ids, images, check_cancelled):
        from ane_spec import DWIN

        start = perf_counter()
        embeddings = self._embed_images(self.target, images) if images else []
        vision_ms = (perf_counter() - start) * 1000 if images else 0.0
        save = self.cache_prefix and self.model.pos == 0 and can_cache_prefix(ids, images)
        parts = [self.pending] if self.pending is not None and len(ids) < DWIN else []
        jobs, tail = [], []
        # A single worker owns the ANE buffers until all prompt jobs finish.
        with ThreadPoolExecutor(max_workers=1) as pool:
            for offset in range(0, len(ids), PREFILL_CHUNK):
                check_cancelled()
                end = min(offset + PREFILL_CHUNK, len(ids))
                remaining = len(ids) - end
                snapshot = save and offset == 0
                keep = PREFILL_CHUNK if snapshot else max(0, min(end - offset, DWIN - remaining))
                first, taps = self.model.prefill(ids[offset:end], embeddings, last=remaining == 0, capture=keep > 0)
                if snapshot:
                    states = [tuple(mx.contiguous(x) for x in layer.state) for layer in self.model.cache]
                    mx.eval(states)
                if not keep:
                    continue
                rows = [h[:, -keep:] for h in taps]
                if remaining >= MIN_OVERLAP_TOKENS:
                    batch = mx.concatenate(rows, axis=0).astype(mx.float16)
                    jobs.append(pool.submit(self.model.projector.prefill, np.asarray(batch)))
                else:
                    tail.append(mx.concatenate(rows, axis=-1))
            recent = self._project(mx.concatenate(tail, axis=1))
            mx.eval(recent)
            parts.extend(mx.array(job.result(), dtype=mx.bfloat16) for job in jobs)
        if save:
            self.checkpoint = states, parts[0]
        parts.append(recent)
        self.pending = mx.concatenate(parts, axis=1)[:, -DWIN:]
        mx.eval(self.pending)
        return int(first.item()), vision_ms

    def propose(self, ids, projected, cache):
        draft = self.drafter
        chunks = mx.split(projected, 2 * len(draft.layers), axis=-1)
        out = draft._embed_input_tokens(ids)
        for i, layer in enumerate(draft.layers):
            kv = (chunks[2 * i], chunks[2 * i + 1])
            out = layer(out, projected, draft.rope, cache[i], kv)
            if self.model.m5 and i == 0:
                mx.async_eval(out)
        out = draft.norm(out)
        out = out[:, 1:]
        logits = draft._logits(out)[0].astype(mx.float32)
        return out, logits, top_candidates(logits, draft.candidate_selector.top_k)

    def _verify(self, anchor, remaining):
        if self.model.pos + self.drafter.config.block_size > self.context:
            token, taps = self.model.prefill([anchor], capture=True)
            self.pending = self._project(mx.concatenate(taps, axis=-1))
            return [int(token.item())]

        tokens, parents, depths, ancestors = self.tree(anchor, self.pending, self.cache)
        predictions = self.model.verify(tokens, depths, ancestors)
        path = verified_path(tokens, parents, predictions, remaining, self.eos)
        self.pending = self.model.commit(len(tokens), path)
        return [predictions[i] for i in path]
