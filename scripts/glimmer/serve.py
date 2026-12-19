import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import get_args

import uvicorn
from fastapi import Body
from muse_inference import cli, glimmer, runtime
from muse_inference._glimmer_chat import SelectedTemplate, SelectedTemplateChat
from muse_inference._vendor.glimmer import serve_batching
from muse_inference._vendor.llm_server.hud.metrics import Metrics
from muse_inference.config import ReasoningEffort, Settings, load_settings
from muse_inference.timings import RequestMetrics, TimingHeaders

from responses import install_responses


class GlimmerChat(SelectedTemplateChat):
    def __init__(self, *args, default_effort, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_effort = default_effort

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
        if self.default_effort:
            req.chat_template_kwargs.setdefault("reasoning_effort", self.default_effort)
        for key, default in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 64)):
            if getattr(req, key) is None:
                setattr(req, key, default)
        return req

    async def _stream_final_chunks(self, req, stats, *args, **kwargs):
        # rc6 only returns timing headers on non-streaming requests. Include the
        # worker's measurements on the finish event, as in llama-server.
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


def build_app(model, settings, default_effort):
    options = glimmer.server_options(model, settings)
    # By default Muse holds Chat headers until the first token. Start SSE
    # keepalives before a long prefill exceeds the client's headers timeout.
    args = serve_batching._parse_args([
        *options, "--api-dialect", "openai", "--evict-idle-sessions",
        "--streaming-preflight-timeout", "1",
    ])
    app = serve_batching.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=partial(GlimmerChat, default_effort=default_effort),
        worker_env=glimmer.worker_environment(settings),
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
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--reasoning-effort", choices=get_args(ReasoningEffort))
    preset, args = parser.parse_known_args()
    options = cli.parser().parse_args(["serve", *args])
    settings = load_settings({k: v for k, v in vars(options).items() if k in Settings.model_fields}, options.config)
    model = runtime.resolve_model(Path(settings.model))
    with runtime.bind_server(settings.host, settings.port) as listener:
        app = build_app(model, settings, preset.reasoning_effort)
        server = uvicorn.Server(uvicorn.Config(app, host=settings.host, port=settings.port))
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            sys.exit(130)
        if not server.started:
            sys.exit(1)
