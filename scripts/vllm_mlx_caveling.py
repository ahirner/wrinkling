"""Run vllm-mlx with an adapter for Inkling's native tool-call block."""

import json
import re
import uuid

from vllm_mlx.tool_parsers.abstract_tool_parser import ExtractedToolCallInformation
from vllm_mlx.tool_parsers.kimi_tool_parser import KimiToolParser
from vllm_mlx.reasoning import DeltaMessage, ReasoningParser, register_parser

_INVOKE_TOOL = "<|content_invoke_tool_json|>"
_END_MESSAGE = "<|end_message|>"
_BLOCK = re.compile(
    r"<\|content_(thinking|text|invoke_tool_json)\|>(.*?)(<\|end_message\|>|<\|content_model_end_sampling\|>|\Z)",
    re.DOTALL,
)
_extract_kimi = KimiToolParser.extract_tool_calls
_stream_kimi = KimiToolParser.extract_tool_calls_streaming


class InklingReasoningParser(ReasoningParser):
    def extract_reasoning(self, model_output):
        blocks = list(_BLOCK.finditer(model_output))
        if not blocks:
            return None, None

        reasoning = []
        content = []
        for block in blocks:
            kind, body, ending = block.groups()
            if kind == "thinking":
                reasoning.append(body)
            elif kind == "text":
                content.append(body)
            else:
                content.append(_INVOKE_TOOL + body + (ending if ending == _END_MESSAGE else ""))

        return "".join(reasoning) or None, "".join(content)

    def extract_reasoning_streaming(self, previous_text, current_text, delta_text):
        reasoning, content = self.extract_reasoning(current_text)
        if reasoning is None and content is None:
            return None

        previous_reasoning, previous_content = self.extract_reasoning(previous_text)
        previous_reasoning = previous_reasoning or ""
        previous_content = previous_content or ""
        reasoning = reasoning or ""
        content = content or ""
        reasoning_delta = reasoning[len(previous_reasoning):] if reasoning.startswith(previous_reasoning) else reasoning
        content_delta = content[len(previous_content):] if content.startswith(previous_content) else content
        return DeltaMessage(
            reasoning=reasoning_delta or None,
            content=content_delta or None,
        )


register_parser("inkling", InklingReasoningParser)


def _extract_inkling(self, model_output, request=None):
    marker = model_output.find(_INVOKE_TOOL)
    if marker < 0:
        return _extract_kimi(self, model_output, request)

    body_start = marker + len(_INVOKE_TOOL)
    body_end = model_output.find(_END_MESSAGE, body_start)
    if body_end < 0:
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    try:
        call = json.loads(model_output[body_start:body_end])
        name = call["name"]
        arguments = call.get("args", call.get("arguments", {}))
        if not isinstance(name, str) or not name:
            raise ValueError("tool name must be a non-empty string")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    return ExtractedToolCallInformation(
        tools_called=True,
        tool_calls=[{
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        }],
        content=model_output[:marker] or None,
    )


def _stream_inkling(self, previous_text, current_text, delta_text, *args, **kwargs):
    marker = current_text.find(_INVOKE_TOOL)
    if marker < 0:
        return _stream_kimi(self, previous_text, current_text, delta_text, *args, **kwargs)

    body_end = current_text.find(_END_MESSAGE, marker + len(_INVOKE_TOOL))
    if body_end < 0:
        return None

    result = _extract_inkling(self, current_text, kwargs.get("request"))
    if not result.tools_called:
        return {"content": delta_text}

    newly_visible = current_text[len(previous_text):marker] if marker >= len(previous_text) else ""
    parsed = self._new_streaming_tool_calls(result.tool_calls) or {}
    if newly_visible:
        parsed["content"] = newly_visible
    return parsed


KimiToolParser.extract_tool_calls = _extract_inkling
KimiToolParser.extract_tool_calls_streaming = _stream_inkling
KimiToolParser.STREAMING_MARKERS = (_INVOKE_TOOL,)

from vllm_mlx.cli import main

if __name__ == "__main__":
    main()
