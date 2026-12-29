import json
import os
import sys
from pathlib import Path

import uvicorn
from fastapi import Body
from muse_inference import cli, glimmer, runtime
from muse_inference._glimmer_chat import SelectedTemplate, SelectedTemplateChat
from muse_inference._vendor.glimmer import serve_batching
from muse_inference._vendor.llm_server.errors import APIError
from muse_inference._vendor.llm_server.hud.metrics import Metrics
from muse_inference.config import Settings, load_settings
from muse_inference.timings import RequestMetrics, TimingHeaders

from responses import install_responses


class GlimmerChat(SelectedTemplateChat):
    async def create(self, req, *, observer=None):
        if req.model == "local":
            req.model = self._model_id
        # Anonymous requests discard the generated token IDs. Keep one slot
        # for full-history clients so Muse can reuse assistant and tool turns.
        if req.session_id is None:
            req.session_id = "local"
        return await super().create(req, observer=observer)

    def _normalize_reasoning(self, req):
        req = super()._normalize_reasoning(req)
        req.chat_template_kwargs.setdefault("reasoning_effort", "medium")
        for key, default in (("temperature", 0.0), ("top_p", 0.95), ("top_k", 64)):
            if getattr(req, key) is None:
                setattr(req, key, default)
        return req

    async def _stream_final_chunks(self, req, stats, *args, **kwargs):
        # Muse only returns timing headers on non-streaming requests.
        async for chunk in super()._stream_final_chunks(req, stats, *args, **kwargs):
            event = json.loads(chunk.removeprefix("data: "))
            if event["choices"][0].get("finish_reason"):
                event["timings"] = {
                    "prompt_n": stats.prefilled_prompt_tokens,
                    "cache_n": stats.reused_prompt_tokens,
                    "prompt_ms": stats.prefill_ms,
                    "predicted_n": stats.completion_tokens,
                    "predicted_ms": stats.decode_ms,
                }
                chunk = f"data: {json.dumps(event)}\n\n"
            yield chunk


class ANEChat(GlimmerChat):
    def _normalize_reasoning(self, req):
        req = super()._normalize_reasoning(req)
        if req.temperature != 0:
            raise APIError(400, "The ANE worker requires temperature 0.", "invalid_request_error", "invalid_value")
        return req


def uses_ane(model):
    return model.name in ("manifest.json", "main.mlirb")


def build_app(model, settings):
    options = glimmer.server_options(model, settings)
    # By default Muse holds Chat headers until the first token. Start SSE
    # keepalives before a long prefill exceeds the client's headers timeout.
    args = serve_batching._parse_args([
        *options, "--api-dialect", "openai", "--evict-idle-sessions",
        "--streaming-preflight-timeout", "1",
    ])
    root = Path(__file__).resolve().parents[2]
    worker = root / "build/muse-m5" / settings.worker
    chat_factory = GlimmerChat
    worker_env = glimmer.worker_environment(settings)
    if uses_ane(model):
        ane = root / "build/glimmer-ane"
        if not model.is_file() or not (ane / ".venv/bin/python").is_file():
            preset = "glimmer-tree" if model.name == "main.mlirb" else "glimmer-ane"
            raise ValueError(f"Run scripts/download.sh {preset} then scripts/glimmer/build-ane.sh {preset}.")
        if settings.concurrency != 1 or not settings.dflash or settings.dflash_n_draft != 15 or settings.kv_storage:
            raise ValueError("The ANE worker requires one session, 15 DFlash drafts and the model's native KV storage.")
        args.worker_bin = str(Path(__file__).with_name("ane_worker.py"))
        chat_factory = ANEChat
        worker_env = {
            **os.environ,
            "PATH": f"{ane}/.venv/bin:{os.environ['PATH']}",
            "PYTHONPATH": str(ane),
            "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "GLIM_MLX": str(root / "models/Avifenesh__Muse-Glimmer-1.5-30B-INT4-MLX"),
            "DRAFT": str(root / "models/Avifenesh__Muse-Glimmer-1.5-30B-INT4-assistant-MLX"),
        }
    elif args.backend == "mlx" and settings.helion_attention and worker.is_file():
        args.worker_bin = str(worker)

    app = serve_batching.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=chat_factory, worker_env=worker_env,
    )
    hud = app.state.telemetry
    app.state.telemetry = RequestMetrics(hud or Metrics(), hud is not None)
    app.add_middleware(TimingHeaders)

    @app.post("/tokenize")
    def tokenize(content: str = Body(embed=True)):
        tokenizer = app.state.serving._template._hf
        return {"tokens": tokenizer.encode(content, add_special_tokens=False)}

    queued = runtime.QueuedRequests(app, settings.concurrency)
    install_responses(app, queued.slots, settings.model_id)
    return queued


if __name__ == "__main__":
    runtime.check_platform()
    options = cli.parser().parse_args(["serve", *sys.argv[1:]])
    settings = load_settings({k: v for k, v in vars(options).items() if k in Settings.model_fields}, options.config)
    model = Path(settings.model).expanduser()
    if not uses_ane(model):
        model = runtime.resolve_model(model)
    with runtime.bind_server(settings.host, settings.port) as listener:
        app = build_app(model, settings)
        server = uvicorn.Server(uvicorn.Config(app, host=settings.host, port=settings.port))
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            sys.exit(130)
        if not server.started:
            sys.exit(1)
