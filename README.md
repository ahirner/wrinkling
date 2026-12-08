# wrinkling: Inkling-2-Mini on llama.cpp (Metal), tuned for time-to-answer

> **Status: work in progress.** The final config and how-to-use go here once the bench has picked a winner.

## How to use

_TBD: the winning `configs/<name>.args`, the serve command, harness usage, and bench commands._

## Goal

Run the best Inkling-2-Mini variant locally on a MacBook Pro M5 Pro with 48 GB, using llama.cpp, with vision and a speculative drafter. Priorities, in order:

1. Hard limits: context > 100K tokens and Metal memory < 28 GB.
2. Throughput, measured as wall-clock **time to finished answer** on the bench.
3. Bench score: 12 ChartQA-human, 12 Aider-polyglot JS, and 12 BIRD mini-dev (SQLite) tasks, run through a minimal code-mode harness.

Candidates:

- [ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
- [caveman-so/caveling-2-mini-GSQ-RCO-GGUF](https://huggingface.co/caveman-so/caveling-2-mini-GSQ-RCO-GGUF)
- [caveman-so/caveling-2-mini-GGUF](https://huggingface.co/caveman-so/caveling-2-mini-GGUF)

## Layout

| Path | Purpose |
|---|---|
| `scripts/download.sh` | Model downloads into `models/` (gitignored), via `.venv/bin/hf` |
| `scripts/serve.sh <name>` | Starts `llama-server` with `configs/<name>.args` |
| `harness/` | Code-mode agent with one `js` tool, run in the [`run`](https://www.npmjs.com/package/run) QuickJS sandbox |
| `bench/` | Task prep, runner, graders, probes |
| `results/` | Committed CSV summaries |

## Learnings

### 2026-12-08: research before any runs

- **Model files.**
  - Both variants ship llama.cpp GGUFs with an mmproj (vision) and a DSpark drafter.
  - The mmproj and the drafter (`mtp.safetensors`) are byte-identical between Inkling-2-Mini and Caveling-2-Mini. Caveling only fine-tuned the 168 attention projections.
  - Caveling reports about 40% fewer reasoning tokens at the same accuracy (xhigh), which matters for time-to-answer.
- **Caveling builds.** `caveling-2-mini-GSQ-RCO-GGUF` reuses DASLab's per-tensor RCO bit allocation for the experts and upgrades attention to Q8_0/BF16. `caveling-2-mini-GGUF` NVFP4 keeps the native NVFP4 experts and BF16 attention.
- **rflx-infer is not available.** Reflexivity's repo `research-reflexivity/inference-systems` only contains the paper PDF.
  - Their blog claims llama.cpp disables speculative decoding on Inkling 2. That is outdated: mainline has `--spec-type draft-dspark` with recurrent-state checkpoint rollback since about b12720.
  - Drafter load failures come from a format change, padded vs unpadded `markov_w1` (llama.cpp #33091). The fix is to try a different drafter GGUF, since the weights are identical.
- **Metal flash-attention gap.** llama.cpp b13065 (the nix build on PATH) lacks Metal flash-attention for Inkling's *indexed* attention bias, which is PR #32808 and not merged. Other users report at 64K context:
  - f16 KV: attention runs unfused, about 12 tok/s decode with a 9.9 GB compute buffer.
  - q8_0 KV: flash-attention falls back to the CPU, about 3 tok/s.
  - With the PR: about 45 tok/s and 0.6 GB.
- **llama.cpp pitfalls with Inkling 2.**
  - `tool_choice: "required"` loops until max_tokens (#33667). Use `"auto"`.
  - `--reasoning-budget` re-arms on every thinking block (#32836). Don't use it.
  - Recommended sampling is temp 1.0, top-p 1.0, top-k 0, min-p 0. These differ from llama.cpp's defaults, so set them explicitly.
  - Reasoning effort goes in the request as `reasoning_effort`: `none|minimal|low|medium|high|xhigh|max`, or a number from 0 to 0.99. The default is `high`.
