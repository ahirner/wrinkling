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

### 2026-12-08: stock b13065 vs the PR #32808 patch (Metal)

Setup: DASLab IQ3_S, `llama-bench -fa 1 -ngl 99 -p 512 -n 128`, `-ub 512`. Model facts from the GGUF:
- 24 layers; layers 5, 11, 17 and 23 are global and the rest use a 1024-token sliding window. With the middle 12 layers looped 3×, that is 8 global-attention visits per token.
- 24 query heads and 8 KV heads, head dim 128.
- Vocab 201,024 (padded) vs 200,058 unpadded.

| build | KV | pp512 | tg128 | pp512 @ 32K | tg128 @ 32K | pp512 @ 64K | tg128 @ 64K | graph splits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| stock | f16 | 435 | 21.1 | 55.8 | 3.95 | n/a | n/a | 98 |
| patched | f16 | 509 | 35.3 | 401 | 29.2 | 312 | 26.5 | 2 |
| patched | q8_0 | 594 | 34.2 | 391 | 30.1 | 321 | 27.8 | 2 |

- **Stock runs the global flash-attention on the CPU even with f16 KV.** It doesn't fall back to unfused Metal attention as reported elsewhere. This shows as 98 graph splits with a small Metal compute buffer (788 MiB) plus a ~300 MiB CPU one.
  - The cost is large even at depth 0: decode is 21 tok/s vs 35 tok/s patched.
  - At 32K, decode is 7.6× slower and prefill 7× slower.
  - Filling 64K on stock would take about 30 min, so it wasn't measured.
- **The patch (hand-rebased onto b13065, see `../nix-dots/patches/`) keeps everything on Metal.** The graph has 2 splits and the Metal compute buffer stays at 788 MiB, the same as stock. `scripts/validate-patch.sh` checks it against stock logits (`llama-perplexity --kl-divergence`, 2 chunks of fresh code and prose):

  | path | mean KLD | 99.9% KLD | same top token |
  |---|---:|---:|---:|
  | batched (c 8192, f16 KV) | 0.0037 | 0.20 | 98.5% |
  | batched (c 8192, q8_0 KV) | 0.0055 | 0.26 | 98.2% |
  | single-token vec kernel (c 2048, `-ub 1`) | 0.0016 | 0.07 | 99.5% |

  - `test-backend-ops -b MTL0 -o FLASH_ATTN_EXT`: 5,696 cases OK and 0 failing.
- **q8_0 KV costs nothing in speed** (it's slightly faster at depth) and halves KV memory. It's the default from here on.
- **Pick the KLD reference text carefully.** The first corpus, Exercism instructions, gave PPL 1.10: it's memorized and too easy to show differences. The reference now leads with this repo's own code (PPL 1.64 at c 8192).
- **Installed.** `darwin-rebuild switch` put the patched build on PATH: `llama-server --version` → `5bc3f57+pr32808`, the same store path that was validated. The bench therefore uses plain `llama-server`.

### 2026-12-08: first end-to-end run (candidate A, 128K ctx, q8_0 KV, DSpark n-max 3)

- **Vision preflight:** one ChartQA image question at effort `low` was answered correctly in 5 s. Images are capped at 1,024 tokens by default (the model supports 4,096, via `--image-max-tokens`).
- **Smoke (`list-ops`, effort `high`): pass in 118 s.** That breaks down as 8 turns, 4,377 generated tokens at about 40 tok/s, and 61% draft acceptance. Most of the time was one 100 s turn that reasoned and then wrote the whole file. The other turns took 1–4 s each.
- **Prompt cache reuse works across agent turns.** Turn 2 onwards prefills only the new tokens, e.g. `prompt 8 (cached 924)`. This relies on round-tripping `reasoning_content`, which `--reasoning-preserve` (on by default) keeps in the template.
- **Metal memory at 128K ctx, from llama.cpp's exit breakdown: 15.9 GB.** That's 10.0 GB model, 2.3 GB context (q8_0 KV for 8 global visits plus 1K SWA plus ShortConv state), 1.1 GB compute, and 2.5 GB for the drafter and mmproj. The 28 GB limit leaves room for a larger context.
- **Drafter files.** DASLab's `dspark-Inkling-2-Mini-Q8_0.gguf` loads as-is; the #33091 format issue didn't occur with this file. The fallback drafters weren't needed.

### 2026-12-08: the DSpark drafter barely pays off on this MoE (candidate A, M5 Pro)

Small batches are expensive for the target model, since each extra token routes to different experts and so reads more expert weights. `llama-bench`, q8_0 KV:

| tokens per batch | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| tok/s | 37.4 | 53.6 | 64.1 | 71.0 | 74.2 | 84.6 |
| cost vs 1 token | 1.0× | 1.4× | 1.75× | 2.1× | 2.5× | 3.5× |

Verifying 3 drafted tokens therefore costs 2.1× a normal decode step, and drafting adds roughly 17–24 ms per step on top. With n-max 3 the drafter only breaks even at about 60% acceptance.

| config | probe decode, effort high (depth 0 / 8K) | smoke gen tok/s (2 runs) | acceptance |
|---|---:|---:|---:|
| no drafter | 37.3 / 35.9 | 34.8, 36.2 | n/a |
| greedy, n-max 3 (default) | 30.9 / 27.0 | 34.8, 37.4 | 0.58–0.63 |
| probabilistic, n-max 4 | 24.1 / 23.8 | n/a | 0.22–0.49 |
| probabilistic, n-max 6 | 22.8 / 21.5 | n/a | 0.17–0.45 |
| probabilistic, n-max 2 | 27.3 / 28.4 | 24.9, 23.6 | 0.74–0.76 |

- **Reasoning text (prose) accepts poorly**, at 0.2–0.45 with temperature 1. Code and tool-call JSON accept at 0.6–0.9.
- **Probabilistic draft sampling accepts more but runs much slower.** The rejection sampling over the 201K vocabulary dominates.
- **`--spec-type none` does not disable a loaded `-md` drafter.** It kept drafting. Leave out `-md` instead (`configs/a-nodraft.args`).
- **Smoke TTFA is dominated by how much the model writes.** Across 6 passing runs it ranged 99–235 s for 3.3K–8.2K generated tokens. Single smoke runs therefore can't rank decode speedups under about 30%; use the decode probe for speed knobs.
- **`--spec-draft-p-min` > 0 switches DSpark drafting off entirely.** With 0.5, 0.75 or 0.9, and with backend or CPU draft sampling alike, no drafts are made. The drafter still costs about 5–7% (34–35.5 vs 37.3 tok/s), so p-min can't make it adaptive.
- **CPU draft sampling (`--no-spec-draft-backend-sampling`)** is marginally faster than backend sampling: 32.9 vs 30.9 tok/s at n-max 3. Greedy n-max 2 gives 32.7. Every variant stays below no drafter on reasoning text.
- **Decision.** Drafting is roughly neutral on code and tool calls and costs 10–17% on reasoning text. The full bench decides, by running the best model with and without the drafter.

### 2026-12-08: candidates B and C (decode probe, effort high, 128K ctx, q8_0 KV)

| candidate | tok/s @0 / @8K, no drafter | with DSpark n-max 3 | Metal used (no drafter / with drafter) |
|---|---:|---:|---:|
| A DASLab IQ3_S | 37.3 / 35.9 | 30.9 / 27.0 | 14.1 / 15.9 GB |
| B Caveling GSQ-RCO IQ3_S | 36.1 / 34.8 | 30.4 / 30.2 | 14.3 / 16.1 GB |
| C Caveling NVFP4 | 30.5 / 29.6 | 29.6 / 27.5 | 21.0 / 22.8 GB |

- **A and B decode at the same speed**, which is expected with the same expert quantization. B's attention in Q8_0/BF16 costs only 0.2 GB.
- **C decodes about 18% slower** because its weights are 18 GB. It would need about 18% fewer generated tokens to match B on time-to-answer.
- **The drafter's Metal cost is about 1.8 GB**, mostly its context.
- **Full bench finalists:** B without drafter, A without drafter, B with drafter (to measure the drafter on the real mix), and C without drafter.
