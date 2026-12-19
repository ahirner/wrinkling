import json
import time
from contextlib import aclosing
from uuid import uuid4

from fastapi.responses import JSONResponse, StreamingResponse
from muse_inference._vendor.llm_server.errors import APIError
from muse_inference._vendor.llm_server.protocol import ChatCompletionRequest
from muse_inference._vendor.llm_server.server import _with_heartbeats
from pydantic import ValidationError


def chat_content(content):
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part["type"] in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": part["text"]})
        elif part["type"] == "input_image":
            parts.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
        else:
            raise ValueError(f"Unsupported content type: {part['type']}")
    if all(part["type"] == "text" for part in parts):
        return "".join(part["text"] for part in parts)
    return parts


def chat_messages(body):
    instructions = body.get("instructions") or ""
    if body.get("parallel_tool_calls") is False and body.get("tools"):
        instructions = (instructions + "\nCall at most one tool at a time. Wait for its result before calling another.").strip()
    messages = [{"role": "system", "content": instructions}] if instructions else []
    items = body["input"]
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        match item.get("type", "message"):
            case "message":
                messages.append({"role": item["role"], "content": chat_content(item["content"])})
            case "reasoning":
                # Muse can replay the exact token IDs when the history matches.
                continue
            case "function_call":
                if not messages or messages[-1]["role"] != "assistant":
                    messages.append({"role": "assistant", "content": ""})
                messages[-1].setdefault("tool_calls", []).append({
                    "id": item["call_id"], "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                })
            case "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": chat_content(item["output"])})
            case kind:
                raise ValueError(f"Unsupported input type: {kind}")
    return messages


def chat_request(body, model_id):
    if body.get("store") or body.get("previous_response_id"):
        raise ValueError("Send the full conversation with store: false")
    if (body.get("text") or {}).get("format", {}).get("type", "text") != "text":
        raise ValueError("Glimmer supports text output only")
    model = body.get("model", model_id)
    effort = (body.get("reasoning") or {}).get("effort")
    if model == "local":
        # The shared Codex profile requests high. Let the server choose the
        # agent preset for this alias and keep native efforts on the model ID.
        model = model_id
        if effort in ("high", "persistent"):
            effort = None
    tools = []
    for tool in body.get("tools") or []:
        if tool.get("type") != "function":
            raise ValueError("Use function tools or --search-proxy for web search")
        params = {k: tool[k] for k in ("name", "description", "parameters") if tool.get(k) is not None}
        tools.append({"type": "function", "function": params})
    return ChatCompletionRequest(
        model=model, messages=chat_messages(body), tools=tools or None, tool_choice=body.get("tool_choice"),
        reasoning_effort=effort, temperature=body.get("temperature"), top_p=body.get("top_p"),
        top_k=body.get("top_k"), max_tokens=body.get("max_output_tokens"),
        stream=True, stream_options={"include_usage": True},
    )


def event(event_type, **fields):
    return {"type": f"response.{event_type}", **fields}


class TextItem:
    def __init__(self, reasoning, index):
        self.parts = []
        self.index = index
        item_id = ("rs_" if reasoning else "msg_") + uuid4().hex
        if reasoning:
            self.item = {"id": item_id, "type": "reasoning", "summary": []}
            self.part = {"type": "summary_text", "text": ""}
            self.field, self.part_event, self.text_event = "summary", "reasoning_summary_part", "reasoning_summary_text"
            self.position = {"summary_index": 0}
        else:
            self.item = {"id": item_id, "type": "message", "role": "assistant", "content": []}
            self.part = {"type": "output_text", "text": "", "annotations": []}
            self.field, self.part_event, self.text_event = "content", "content_part", "output_text"
            self.position = {"content_index": 0}
        self.position.update(item_id=item_id, output_index=index)

    def append(self, delta):
        if not self.parts:
            yield event("output_item.added", output_index=self.index, item={**self.item, "status": "in_progress"})
            yield event(f"{self.part_event}.added", **self.position, part=self.part)
        self.parts.append(delta)
        yield event(f"{self.text_event}.delta", **self.position, delta=delta)

    def finish(self, status):
        text = "".join(self.parts)
        part = {**self.part, "text": text}
        item = {**self.item, "status": status, self.field: [part]}
        yield event(f"{self.text_event}.done", **self.position, text=text)
        yield event(f"{self.part_event}.done", **self.position, part=part)
        yield event("output_item.done", output_index=self.index, item=item)


def function_events(call, index):
    # The Glimmer tool parser emits only complete, validated calls.
    item = {"type": "function_call", "name": call["function"]["name"], "id": f"fc_{uuid4().hex}", "call_id": call["id"]}
    pos = {"output_index": index, "item_id": item["id"]}
    args = call["function"]["arguments"]
    yield event("output_item.added", output_index=index, item={**item, "arguments": "", "status": "in_progress"})
    yield event("function_call_arguments.delta", **pos, delta=args)
    yield event("function_call_arguments.done", **pos, name=item["name"], arguments=args)
    yield event("output_item.done", output_index=index, item={**item, "arguments": args, "status": "completed"})


class Output:
    def __init__(self, parallel):
        self.parallel = parallel
        self.items = []
        self.current = None

    def consume(self, choice):
        delta = choice["delta"]
        for field, kind in (("reasoning_content", "reasoning"), ("content", "message")):
            if not delta.get(field):
                continue
            if self.current and self.current.item["type"] != kind:
                yield from self.current.finish("completed")
                self.current = None
            if self.current is None:
                self.current = TextItem(kind == "reasoning", len(self.items))
            yield from self.current.append(delta[field])
        finish = choice.get("finish_reason")
        if self.current and (finish or delta.get("tool_calls")):
            yield from self.current.finish("incomplete" if finish == "length" else "completed")
            self.current = None
        for call in delta.get("tool_calls", []):
            if not self.parallel and any(item["type"] == "function_call" for item in self.items):
                break
            yield from function_events(call, len(self.items))

    def events(self, choice):
        for data in self.consume(choice):
            if data["type"] == "response.output_item.done":
                self.items.append(data["item"])
            yield data


def usage_counts(usage):
    return {
        "input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"], "input_tokens_details": usage.get("prompt_tokens_details", {"cached_tokens": 0}),
        "output_tokens_details": usage.get("completion_tokens_details", {}),
    }


async def chat_chunks(serving, slots, chat):
    async with slots:
        async with aclosing(await serving.create(chat)) as stream:
            async for chunk in stream:
                yield chunk


async def response_events(chunks, model, parallel):
    response = {
        "object": "response", "id": f"resp_{uuid4().hex}", "model": model, "created_at": int(time.time()),
        "parallel_tool_calls": parallel, "store": False, "status": "in_progress", "output": [],
        "usage": None, "error": None, "incomplete_details": None,
    }
    yield event("created", response=response)
    yield event("in_progress", response=response)
    output = Output(parallel)
    finish = usage = None
    async with aclosing(_with_heartbeats(chunks)) as stream:
        async for part in stream:
            if part.startswith(":"):
                # The search bridge consumes SSE comments. Send an actual event during long prefills.
                yield event("in_progress", response=response)
                continue
            if part == "data: [DONE]\n\n":
                break
            chunk = json.loads(part.removeprefix("data: "))
            if error := chunk.get("error"):
                raise APIError(500, error["message"], error["type"], error.get("code"))
            if chunk.get("usage"):
                usage = usage_counts(chunk["usage"])
            if not chunk.get("choices"):
                continue
            choice = chunk["choices"][0]
            finish = choice.get("finish_reason")
            for data in output.events(choice):
                yield data
    if not finish:
        raise APIError(502, "Glimmer stream ended before a finish reason", "server_error")
    status = "incomplete" if finish == "length" else "completed"
    details = {"reason": "max_output_tokens"} if finish == "length" else None
    yield event(status, response={**response, "output": output.items, "usage": usage, "status": status, "incomplete_details": details})


def encode_event(data, seq):
    return f"event: {data['type']}\ndata: {json.dumps({**data, 'sequence_number': seq})}\n\n"


async def sse(events):
    seq = 0
    response = {}
    async with aclosing(events):
        try:
            async for data in events:
                if data["type"] == "response.created":
                    response = data["response"]
                yield encode_event(data, seq)
                seq += 1
        except APIError as error:
            failed = {**response, "status": "failed", **error.body()}
            yield encode_event(event("failed", response=failed), seq)


def install_responses(app, slots, model_id):
    @app.post("/v1/responses")
    async def responses(body: dict):
        try:
            req = chat_request(body, model_id)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            msg = error.errors()[0]["msg"] if isinstance(error, ValidationError) else str(error)
            return JSONResponse({"error": {"message": msg, "type": "invalid_request_error"}}, status_code=400)
        chunks = chat_chunks(app.state.serving, slots, req)
        events = response_events(chunks, model_id, body.get("parallel_tool_calls") is not False)
        if body.get("stream"):
            return StreamingResponse(sse(events), media_type="text/event-stream")
        try:
            async for data in events:
                if data["type"] in ("response.completed", "response.incomplete"):
                    return data["response"]
        except APIError as error:
            return JSONResponse(error.body(), status_code=error.status)
