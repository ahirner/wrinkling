#!/usr/bin/env python
"""Single-session worker for Muse's multiplexed JSONL transport."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread


def read_requests(source, inbox):
    current = None
    try:
        for line in source:
            request = json.loads(line)
            cancelled = Event()
            if request["op"] == "generate":
                current = (request["request_id"], cancelled)
            elif request["op"] == "cancel" and current and request["target_request_id"] == current[0]:
                current[1].set()
            inbox.put((request, cancelled))
    finally:
        if current:
            current[1].set()
        inbox.put(None)


def serve(engine, source, output):
    def send(**message):
        print(json.dumps(message), file=output, flush=True)

    inbox = SimpleQueue()
    Thread(target=read_requests, args=(source, inbox), daemon=True).start()
    send(ready=True, multiplexed=True, max_named_sessions=1, max_inflight_requests=1,
         supports_image=True, supports_video=False)
    while item := inbox.get():
        request, cancelled = item
        request_id = request["request_id"]
        try:
            match request["op"]:
                case "open" | "reset" | "close" as op:
                    engine.reset()
                    event = {"open": "opened", "reset": "reset", "close": "closed"}[op]
                    result = {event: True}
                case "cancel":
                    result = {"cancelled": True}
                case "generate":
                    result = engine.generate(request, cancelled, lambda token: send(request_id=request_id, token=token))
                case _:
                    result = {"error": "Unsupported worker operation"}
        except InterruptedError:
            engine.reset()
            result = {"done": True, "cancelled": True, "finish_reason": "stop"}
        except Exception as exc:
            traceback.print_exc()
            engine.reset()
            result = {"error": str(exc) or type(exc).__name__}
        send(request_id=request_id, **result)


if __name__ == "__main__":
    # Native libraries can write directly to fd 1, which Muse reserves for JSONL.
    output = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pte", type=Path, required=True)
    parser.add_argument("--max_session_tokens", type=int, required=True)
    parser.add_argument("--max_vision_patches", type=int, required=True)
    parser.add_argument("--prefix_cache_entries", type=int, default=1)
    args, _ = parser.parse_known_args()
    if args.pte.name == "main.mlirb":
        from tree_runtime import TreeGlimmer as Glimmer
    else:
        from ane_runtime import Glimmer

    engine = Glimmer(args.pte.parent, args.max_session_tokens, args.max_vision_patches,
                     cache_prefix=args.prefix_cache_entries > 0)
    serve(engine, sys.stdin, output)
