# wrinkling: Inkling-2-Mini on llama.cpp (Metal), tuned for time-to-answer

**Pick:** [Caveling-2-Mini GSQ-RCO IQ3_S](https://huggingface.co/caveman-so/caveling-2-mini-GSQ-RCO-GGUF) with the BF16 mmproj (vision) and the DSpark Q8_0 drafter. It runs at 128K context with q8_0 KV on llama.cpp b13065 plus PR #32808 (`configs/best.args`).

- **Bench:** 32/36 tasks in 47.3 min, the fastest and best-scoring of the finalists.
- **Memory:** 16.1 GB of Metal at 128K. A fill to 126.6K tokens with a needle in the middle worked: the needle was found, the whole process peaked at 21.4 GB, and Metal stayed at 16.1 GB.
- **Speed:** decode averaged 31.6 tok/s over the bench; without drafting it's about 36 tok/s at short context and 28 tok/s at 64K.

## How to use

Prerequisites:
- A llama.cpp with the Metal flash-attention patch for Inkling's indexed attention bias, [PR #32808](https://github.com/ggml-org/llama.cpp/pull/32808).
  - Here that's the nix build from `../nix-dots`: `patches/llama-cpp-pr32808-metal-indexed-bias-fa.patch`, rebased onto b13065.
  - `llama-server --version` must show `5bc3f57+pr32808`, or any build that contains the PR.
  - Without it, global attention runs on the CPU and is 7× slower at 32K.
- Node ≥ 24 (Node 26 runs the `.ts` files directly).
- The uv `.venv` with the `hf` CLI.

```sh
scripts/download.sh                 # the ~12.7 GB that configs/best.args needs (into models/, gitignored)
npm install                         # the harness's only dependency: run (QuickJS sandbox)
scripts/serve.sh best               # llama-server on :8080 (PORT=… to change), log in runs/best/server.log
```

The server speaks the OpenAI API at `http://127.0.0.1:8080/v1`. Send `reasoning_effort` (`none` to `max`; the default is `high`) and sampling temp 1.0, top-p 1.0, top-k 0, min-p 0. Use `tool_choice: "auto"`, never `"required"`.

**Code-mode agent** (one `js` tool, which runs in a QuickJS sandbox with `fs` confined to the workspace):

```sh
node harness/agent.ts -w path/to/workspace "Fix the failing parser in src/parse.js"
node harness/agent.ts -w . -i chart.png -e low "What is the largest value in the chart?"
```

The answer goes to stdout and per-turn timings to stderr. The transcript is written to `runs/agent/*.jsonl`.

**Bench** (each command starts and stops its own server on port 8090; writes `runs/<config>/…` and appends to `results/*.csv`):

```sh
node bench/prepare.ts               # once: data for the committed task manifests (~1 GB, BIRD databases)
node bench/graders.ts               # grader self-check on gold answers
npm run smoke -- --config best      # ≤5 min: vision preflight + one Aider JS task (list-ops)
npm run full -- --config best       # 36 tasks: 12 ChartQA-human, 12 BIRD mini-dev, 12 Aider-polyglot JS (~50 min)
npm run probe -- --config best      # decode speed at 0/32K/96K + fit at ctx-4K with a needle
node bench/report.ts full           # results as markdown
```

To override llama-server flags for one run, use `--args="--spec-draft-n-max 2"`, which is appended after the config's flags.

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
| `scripts/validate-patch.sh` | Checks a patched llama.cpp build against stock logits, op tests and speed |
| `configs/` | `best.args` is the pick; `a-*`, `b-*` and `c-*` are the bench candidates |
| `harness/` | Code-mode agent with one `js` tool, run in the [`run`](https://www.npmjs.com/package/run) QuickJS sandbox |
| `bench/` | Task prep, runner, graders, probes |
| `results/` | Committed CSV summaries |

## Results (2026-12-08, M5 Pro 48 GB, effort `high`)

Full bench: 36 tasks in a fixed order. Per-task caps are 3 min for ChartQA, 6 min for BIRD and 10 min for Aider, with at most 25 turns. A timeout counts as the full cap and a fail. All runs use 128K ctx, q8_0 KV, `-ub 512` and `-np 1`.

| config | score | ChartQA | BIRD | Aider | total | median/task | generated | gen tok/s | draft acc | timeouts | Metal |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B Caveling IQ3_S + DSpark** (`best`) | **32/36** | 11/12 | 9/12 | 12/12 | **47.3 min** | 54 s | 75.6K | 31.6 | 0.59 | 0 | 16.1 GB |
| B Caveling IQ3_S, no drafter | 30/36 | 11/12 | 8/12 | 11/12 | 50.7 min | 58 s | 83.9K | 32.8 | n/a | 2 | 14.3 GB |
| A DASLab IQ3_S, no drafter | 31/36 | 11/12 | 9/12 | 11/12 | 75.2 min | 85 s | 132.6K | 32.3 | n/a | 2 | 14.1 GB |

- **C (Caveling NVFP4) was ruled out without a full run.** It decodes 18% slower (30.5 vs 36.1 tok/s), uses 21 GB of Metal, and has the same fine-tune as B, so it can't win on time-to-answer. It passed its smoke test.
- **Caveling's advantage is the length of its answers, not decode speed.** It generated 37% fewer tokens than base Inkling (A) at the same decode speed and an equal score, which gives a 1.5× shorter time-to-answer.
- **The drafter roughly breaks even on the real workload.** Its decode rate was 4% lower (31.6 vs 32.8 tok/s). The 7% shorter total and the +2 score come from run-to-run variation: fewer generated tokens and no timeouts in that run. It's kept because it was requested and doesn't cost time.
- **Where the time goes for `best`:** ChartQA 2.1 min, BIRD 18.9 min, Aider 26.3 min. Every failure is a wrong answer, a cap, or a turn-limit hit. No harness or server errors occurred.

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

### 2026-12-08: final checks

- **Fit for `best` at 128K.** One prompt of 126,608 tokens (filler with a needle in the middle) was prefilled at 275 tok/s on average, which took 7.7 min. The needle was retrieved.
  - Decode at that depth is 15.6 tok/s, against about 36 at short context.
  - Metal memory: 16.1 GB, from the exit breakdown. That's 10.2 GB model, 2.3 GB context, 1.1 GB compute, and 2.5 GB for the drafter and mmproj.
  - Whole process: 21.4 GB peak, which is 11.2 GB dirty plus 10.2 GB of resident mmapped weights.
  - Over the full bench the footprint peaked at 26.0 GB, because the RAM prompt cache (`--cache-ram`, 8 GB by default) fills across tasks. Pass `--cache-ram 2048` if total RAM matters more than switching between conversations.
- **Use streaming for long prompts.** Node's `fetch` aborts a request after 300 s without response headers. A non-streaming request with about 100K new tokens takes longer than that to prefill. With `stream: true`, llama-server sends headers at once and an SSE keepalive every 30 s, so the harness, which always streams, is fine. The probe now streams too.
- **The original spec `optimal-inkling.txt` was removed with a revert commit.** Its goal and priorities are in "Goal" above.

