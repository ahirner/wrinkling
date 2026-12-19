from litellm.integrations.custom_logger import CustomLogger


def glimmer_effort(model, reasoning):
    effort = (reasoning or {}).get("effort")
    # The shared Codex profile requests high for "local". Give that alias
    # Glimmer's agent preset. The model ID keeps explicit native efforts.
    if model == "local" and effort in ("high", "persistent"):
        return "medium"
    return effort or "medium"


def single_tool_requested(data):
    body = data["proxy_server_request"]["body"]
    return "input" in body and body.get("parallel_tool_calls") is False


def limit_tool_calls(response):
    response.parallel_tool_calls = False
    first = next((item for item in response.output if item.type == "function_call"), None)
    response.output = [item for item in response.output if item.type != "function_call" or item is first]


class GlimmerChat(CustomLogger):
    async def async_pre_call_hook(self, data, **kwargs):
        if "input" in data:
            data["reasoning"] = {"effort": glimmer_effort(data.get("model"), data.get("reasoning"))}
            if data.get("parallel_tool_calls") is False:
                del data["parallel_tool_calls"]
                instructions = data.get("instructions") or ""
                data["instructions"] = (instructions + "\nCall at most one tool at a time. Wait for its result before calling another.").strip()
        return data

    async def async_post_call_success_hook(self, data, response, **kwargs):
        if single_tool_requested(data):
            limit_tool_calls(response)
        return response

    async def async_post_call_streaming_iterator_hook(self, response, request_data, **kwargs):
        serial = single_tool_requested(request_data)
        first_call = None
        skipped = set()
        async for event in response:
            if serial:
                index = getattr(event, "output_index", None)
                if event.type == "response.output_item.added" and event.item.type == "function_call":
                    if first_call is None:
                        first_call = index
                    else:
                        skipped.add(index)
                if index in skipped:
                    continue
                if index is not None and skipped:
                    event.output_index -= sum(i < index for i in skipped)
                if getattr(event, "response", None) is not None:
                    limit_tool_calls(event.response)
            yield event


normalize = GlimmerChat()
