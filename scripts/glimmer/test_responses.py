import asyncio
import json
import unittest
from contextlib import aclosing
from unittest.mock import MagicMock

from responses import chat_chunks, chat_request, response_events, sse
from serve import GlimmerChat


MODEL = "glimmer_1_5"


def chunk(delta, finish=None):
    choice = {"delta": delta, "finish_reason": finish}
    return "data: " + json.dumps({"choices": [choice]}) + "\n\n"


async def events(*chunks, parallel=False):
    async def source():
        for data in chunks:
            yield data

    stream = sse(response_events(source(), MODEL, parallel))
    return [json.loads(data.split("data: ", 1)[1]) async for data in stream]


class ResponsesTest(unittest.IsolatedAsyncioTestCase):
    def test_explicit_sampling_and_effort_override_server_defaults(self):
        chat = GlimmerChat(None, MagicMock(), MODEL)
        default = chat._normalize_reasoning(chat_request({"input": "Hello"}, MODEL))
        self.assertEqual(default.temperature, 0)
        self.assertEqual(default.chat_template_kwargs["reasoning_effort"], "medium")

        body = {"input": "Hello", "temperature": 0.8, "reasoning": {"effort": "low"}}
        custom = chat._normalize_reasoning(chat_request(body, MODEL))
        self.assertEqual(custom.temperature, 0.8)
        self.assertEqual(custom.chat_template_kwargs["reasoning_effort"], "low")

    async def test_serial_tool_stream_round_trips_as_one_assistant_turn(self):
        calls = [{"id": name, "function": {"name": name, "arguments": "{}"}} for name in ("search", "other")]
        trace = await events(
            chunk({"role": "assistant"}), ": keep-alive\n\n",
            chunk({"reasoning_content": "First"}), chunk({"reasoning_content": " step"}),
            chunk({"content": "Looking up."}), chunk({"tool_calls": calls}), chunk({}, "tool_calls"),
        )
        self.assertEqual([e["sequence_number"] for e in trace], list(range(len(trace))))
        self.assertEqual(trace[2]["type"], "response.in_progress")
        output = trace[-1]["response"]["output"]
        self.assertEqual([item["type"] for item in output], ["reasoning", "message", "function_call"])
        self.assertEqual(output, [e["item"] for e in trace if e["type"] == "response.output_item.done"])
        for e in trace:
            if "item_id" in e:
                self.assertEqual(e["item_id"], output[e["output_index"]]["id"])
        reply = {"type": "function_call_output", "call_id": "search", "output": [{"type": "input_text", "text": "found"}]}
        body = {"input": [*output, reply], "model": "local", "reasoning": {"effort": "high", "summary": "auto"}}
        request = chat_request(body, MODEL)
        self.assertEqual(request.reasoning_effort, "high")
        assistant, tool = request.messages
        self.assertEqual(assistant.content, "Looking up.")
        self.assertEqual(assistant.tool_calls[0].id, tool.tool_call_id)
        self.assertEqual(tool.content, "found")

    async def test_a_token_limit_and_a_broken_stream_have_distinct_terminal_events(self):
        partial = chunk({"content": "partial"})
        capped = await events(partial, chunk({}, "length"))
        broken = await events(partial)
        self.assertEqual(capped[-1]["type"], "response.incomplete")
        self.assertEqual(capped[-1]["response"]["incomplete_details"]["reason"], "max_output_tokens")
        self.assertEqual(broken[-1]["type"], "response.failed")

    async def test_disconnect_releases_the_single_worker_slot(self):
        closed = asyncio.Event()

        class Worker:
            async def create(self, _):
                async def stream():
                    try:
                        yield chunk({"content": "partial"})
                        await asyncio.Event().wait()
                    finally:
                        closed.set()
                return stream()

        slots = asyncio.Semaphore(1)
        async with aclosing(sse(response_events(chat_chunks(Worker(), slots, None), MODEL, True))) as stream:
            async for data in stream:
                if "response.output_text.delta" in data:
                    break
        self.assertTrue(closed.is_set())
        self.assertFalse(slots.locked())


if __name__ == "__main__":
    unittest.main()
