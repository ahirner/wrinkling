"""Renders a recorded chat with Inkling's chat template and tokenizes it for teacher-forced replay.

Reads {"messages", "tools", "effort"} as JSON on stdin and writes {"tokens", "sampled"} to <out.json>, where
sampled[i] = 1 marks tokens the model generated (each assistant run, from its <|message_model|> through
<|content_model_end_sampling|>). Template and tokenizer come from engines/inkling-metal4 and match llama.cpp's
for text-only chats.
    python -I scripts/replay-tokens.py <model.gguf> <out.json> < chat.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engines/inkling-metal4/scripts"))
from gguf_tokenizer import GGUFBpeTokenizer  # noqa: E402
from metal4_server import TOK_MSG_MODEL, TOK_MSG_SYSTEM, TOK_MSG_TOOL, TOK_MSG_USER, format_inkling_prompt  # noqa: E402


def sampled_mask(tokens: list[int]) -> list[int]:
    mask, in_model = [], False
    for t in tokens:
        if t in (TOK_MSG_USER, TOK_MSG_SYSTEM, TOK_MSG_TOOL):
            in_model = False
        elif t == TOK_MSG_MODEL:
            in_model = True
        mask.append(1 if in_model else 0)
    return mask


def main():
    model, out = sys.argv[1], sys.argv[2]
    chat = json.load(sys.stdin)
    text = format_inkling_prompt(chat["messages"], effort=chat["effort"], tools=chat["tools"])
    tokens = GGUFBpeTokenizer(model).encode(text)
    Path(out).write_text(json.dumps({"tokens": tokens, "sampled": sampled_mask(tokens)}))


if __name__ == "__main__":
    main()
