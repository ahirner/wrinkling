# wrinkling

Local Inkling-2-Mini and [Muse Glimmer 1.5](#muse-glimmer-15) servers, paired with a code-mode agent and a 36-task evaluation suite tuned for time-to-answer on a 48 GB Apple M5 Pro.

**Muse Glimmer 1.5** scored [34/36 on all three medium-effort runs](#glimmer-benchmarks), averaging 37.3 minutes. Run `PORT=7172 scripts/serve.sh glimmer --search-proxy` with the [local Codex profile](#muse-glimmer-15).

**Inkling preset (`best`)** uses Caveling-2-Mini GSQ-RCO `IQ3_S` with the BF16 vision projector (`mmproj`) and DSpark `Q8_0` speculative drafter, configured for 128K context and `q8_0` KV cache on `llama.cpp` b13065 with [PR #32808](https://github.com/ggml-org/llama.cpp/pull/32808).

- **Benchmark:** 32/36 tasks in 47.3 min (median 47.9 s/task, zero timeouts). Caveling wins by generating 37% fewer tokens than candidate A at the same decode speed. The DSpark drafter is roughly neutral: its decode rate is 4% lower, and the wall-clock difference is within run-to-run variance.
- **Context:** 128K configured. A 126.6K-token prompt prefilled in 7.7 min (275.3 tok/s), retrieved a mid-context test phrase, and decoded at 15.6 tok/s at that depth, against 30.4 tok/s at depth 0 with the same drafter.
- **Memory:** 15.7 GiB (16.9 GB, `16,095 MiB`) of Metal at 128K, well under the 28 GB limit. The whole-process estimate peaked at 21.4 GiB (23.0 GB) on the 126.6K fit probe and at 26.0 GiB (27.9 GB) across the full bench, as the default 8 GiB `--cache-ram` prompt cache filled. `--cache-ram 2048` trims host RAM.
- **Throughput:** 31.6 tok/s average decode across the full bench (0.59 draft acceptance). Undrafted, the IQ3_S candidates decode at ~36 tok/s at short context; `llama-bench` (`q8_0` KV) gives 30.1 tok/s at 32K and 27.8 tok/s at 64K. Stock b13065 without PR #32808 manages 3.95 tok/s at 32K (`f16` KV).
- **Alternative engine:** [inkling-metal4](#inkling-metal4-experiments) decodes 2.6× faster at short context and finished the bench sooner on Caveling NVFP4 (38.1 min), but scores 27/36: it decodes greedily only, and 4 tasks per run loop until the 32K-token turn cap.

## Inkling prerequisites

- **`llama.cpp` with Metal indexed-bias flash-attention ([PR #32808](https://github.com/ggml-org/llama.cpp/pull/32808)):** evaluated on b13065 (`5bc3f57`) plus [`patches/llama-cpp-pr32808-metal-indexed-bias-fa.patch`](patches/llama-cpp-pr32808-metal-indexed-bias-fa.patch), the PR hand-rebased onto b13065 (sha256 `e451770b…a23905`, applies with `patch -p1`). `llama-server --version` then reports `5bc3f57+pr32808`; any newer build that includes the PR works too. Stock builds place global attention on the CPU and decode 7.4× slower at 32K.
- **Node.js ≥ 24.2:** runs the `.ts` files directly (type stripping, `import.meta.main`); tested on Node 26.
- **Hugging Face CLI at `.venv/bin/hf`:** a local Python virtual environment with `huggingface_hub` installed, used by the download and benchmark-preparation scripts.

## Setup

```sh
scripts/download.sh   # downloads the ~12.7 GB (11.8 GiB) needed by the best config into models/
npm install           # installs the harness's only dependency: run (QuickJS sandbox)
```

`scripts/download.sh` accepts `best` (default), `core` (all three Inkling candidates), `metal4` (inputs of the [inkling-metal4 experiments](#inkling-metal4-experiments)), `fallback-drafters`, `small`, `glimmer` or `glimmer-llama`. It downloads at pinned repository revisions and checks every file against `scripts/models.sha256`.

## Serving

```sh
scripts/serve.sh best   # serves on :8080 (override via PORT and LLAMA_SERVER), logs to runs/best/server.log
```

Append extra `llama-server` flags after the config name to override defaults for a session. Configs with `--engine inkling-metal4` start that engine's Python server instead (`PYTHON`, default `.venv/bin/python`).

`--search-proxy` also starts [codex-llama.cpp-bridge](https://www.npmjs.com/package/codex-llama.cpp-bridge) 0.0.1 (through `npx`), so Codex can use the server over the Responses API with its web search mapped to an MCP search tool. The bridge reads `BRIDGE_CONFIG` (default `~/.codex/llama-bridge.config.json`, which sets the listen address and the search mapping) with `upstream` pointed at this server's `PORT`, logs to `runs/<name>/bridge.log`, and stops with the server:

```sh
scripts/serve.sh metal4-caveling-q8 --search-proxy
```

For Inkling, the OpenAI-compatible API at `http://127.0.0.1:8080/v1` uses the following settings.

- **Sampling:** set `temperature: 1.0`, `top_p: 1.0`, `top_k: 0`, and `min_p: 0`. These match Inkling-2-Mini's recommended settings and override `llama.cpp` defaults (configured both on the server and per request by the harness).
- **Reasoning effort:** pass `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number in `0`–`0.99`, defaulting to `high`). Control thinking depth exclusively with `reasoning_effort`, because `--reasoning-budget` re-arms on every thinking block ([llama.cpp #32836](https://github.com/ggml-org/llama.cpp/issues/32836)).
- **Tool choice:** pass `tool_choice: "auto"`. Setting `"required"` triggers an infinite generation loop on Inkling 2 ([llama.cpp #33667](https://github.com/ggml-org/llama.cpp/issues/33667)).
- **Streaming:** set `stream: true` on long-context requests. Node's built-in `fetch` aborts requests after 300 s without response headers, which triggers on non-streaming ~100K-token prefills. Streaming causes `llama-server` to return headers immediately and emit SSE keepalives every 30 s.
- **Prompt cache reuse:** round-trip `reasoning_content` on assistant messages. With `--reasoning-preserve` (on by default) the chat template keeps past reasoning, so each turn's prompt extends the previous one byte for byte and reuses its KV cache.
- **Vision token budget:** images are capped at 1,024 tokens by default; the model supports up to 4,096 via `--image-max-tokens`.
- **Host RAM prompt cache:** `--cache-ram` defaults to 8,192 MiB. Pass `--cache-ram 2048` when lowering total host RAM matters more than retaining cached prompts across separate conversations.

## Muse Glimmer 1.5

On Apple silicon with macOS 26.2 or later, use [Muse Inference](https://dev.meta.ai/docs/muse-glimmer/muse-inference) with the [30B Metal INT4 vision export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch). This path needs Nix, uv, and the Hugging Face CLI for the initial download. The search proxy also needs Node.js, npm and Bash 4.3 or later. It uses the same bridge config as `best`.

```sh
scripts/download.sh glimmer                     # once, 17.95 GB
PORT=7172 scripts/serve.sh glimmer --search-proxy
```

At startup, `invalid perl operator: (?!` followed by `Creating PCRE2 regex` is expected. [RE2](https://github.com/google/re2/wiki/Syntax) cannot compile the tokenizer's negative lookahead, so the [tokenizer switches to PCRE2](https://github.com/meta-pytorch/tokenizers/blob/2ebe16289ac11e173f9be2c40587fb819d4b1580/src/regex_lookahead.cpp#L20-L32). Look for `Application startup complete` or check `curl -fsS http://127.0.0.1:7172/health`.

In another terminal, run `codex --profile llama`. The profile in `~/.codex/llama.config.toml` uses `model = "local"`, `model_reasoning_effort = "medium"` and a Responses provider at `http://127.0.0.1:10901/v1`. No `-c` override is needed. Glimmer honors the [requested effort](https://dev.meta.ai/docs/muse-glimmer/settings) and defaults to `medium` when omitted. The server config sets a 131,072-token context.

| Port with this command | Endpoint | Client |
| --- | --- | --- |
| 7172 | `/v1/chat/completions`, `/v1/responses`, `/v1/models` | Direct clients and the repo agent, model `glimmer_1_5` |
| 10901 | `/v1/responses`, `/v1/models` | Codex through the search bridge, listening on the address in `BRIDGE_CONFIG` |

Omit `--search-proxy` for direct access alone. The local Responses subset supports text, inline PNG or JPEG data URLs and function tools with `tool_choice: "auto"` or `"none"`. Send the full conversation with `store: false`. Codex runs the mapped MCP search tool and sends its result back. Search queries can leave the Mac.

Use `stream: true` for long prompts. The input and requested output share the 131,072-token context. Chat Completions sends keepalives during prefill. Responses sends `response.in_progress` and separate reasoning and message events. The bridge can buffer assistant messages while it determines their phase.

The launcher pins [Muse Inference 0.1.0rc6](https://pypi.org/project/muse-inference/0.1.0rc6/) under `build/glimmer` with Nix Python 3.13. It loads `model.pte` and `pos_embed.bin`, uses seven DFlash2 proposals, and retains one session for replaying generated tokens on follow-up turns. A different session can evict an idle one. The server and harness use temperature 1, top-p 0.95 and top-k 64. Chat finish events carry worker timings. Logs are in `runs/glimmer/{server,bridge}.log`. The adapter tests run with `build/glimmer/bin/python -B scripts/glimmer/test_responses.py` after the first launch.

`glimmer-llama` uses [Meta's GGUFs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) and a separate [llama.cpp b13504](https://github.com/ggml-org/llama.cpp/releases/tag/b13504) Nix build. The Inkling build predates [Glimmer 1.5 vision support](https://github.com/ggml-org/llama.cpp/pull/35153). Stop the first server before switching. The optional search bridge goes directly to llama.cpp and forwards the client's effort.

```sh
scripts/download.sh glimmer-llama               # once, 19.23 GB
PORT=7172 scripts/serve.sh glimmer-llama --search-proxy
```

## Code-mode agent

The agent exposes a single `js` tool that runs ES2023 JavaScript in a fresh QuickJS context per call (via [`run`](https://www.npmjs.com/package/run)) with synchronous host APIs. Standalone runs provide `fs` operations confined to the workspace (checked after resolving symlinks), while benchmark tasks add `jest.test` or read-only `db.sql`. The time limit covers tool calls too: a running call, including its host functions, is aborted at the deadline, and a turn cut off mid-stream is recorded with the number of deltas it streamed.

```sh
node harness/agent.ts -w path/to/workspace "Fix the failing parser in src/parse.js"
node harness/agent.ts -w . -i chart.png -e low "What is the largest value in the chart?"
```

The final answer prints to stdout and per-turn timings print to stderr. Full transcripts are written as JSONL under `runs/agent/`. Additional CLI flags: `--url` (defaults to `LLAMA_URL` or `http://127.0.0.1:8080`), `--max-turns` (default `25`), `--timeout-s` (default `1800`), and `--transcript`.

## Benchmark suite

```sh
node bench/prepare.ts               # once: fetches data for committed task manifests (~2.3 GB on disk, mostly BIRD SQLite DBs)
node bench/graders.ts               # verifies graders against gold answers
npm test                            # harness and bench unit tests
npm run smoke -- --config best      # <=5 min: vision preflight + one Aider JS task (list-ops)
npm run full -- --config best       # 36 tasks: 12 ChartQA-human, 12 BIRD mini-dev, 12 Aider-polyglot JS (~50 min)
npm run probe -- --config best      # decode throughput at 0/32K/96K + full-context needle fit probe at ctx-4K
node bench/report.ts full           # renders results/<suite>.csv (full, smoke, or probe) as markdown
node bench/summarize.ts --suite full --regrade   # rebuilds results/full.csv from its run dirs, re-grading each task
scripts/build-llama-score.sh        # once, for replay: builds build/llama-score against the llama.cpp on PATH
node bench/replay.ts --run runs/best/full-<date> --ref <model.gguf> --llama <name>=<model.gguf> --metal4 <name>=<config>
```

- The runner starts the configured engine on port `8090` for `smoke` and `full` or `8091` for `probe`. Both refuse occupied ports. Override with `--port`. Pass `--args="--spec-draft-n-max 2"` to append server flags. Use `--url http://127.0.0.1:8080 --label <name>` for an existing server without memory measurements.
- The agent and benchmark read `/v1/models` once to select sampling and effort. Inkling defaults to `high` and Glimmer to `medium`. Override with `--effort`. The vision preflight and fit needle always use `low`.
- **Outputs:** per-task transcripts and workspaces go to `runs/<config>/<suite>-<date>/`, one summary row to `results/<suite>.csv`. A run is `incomplete` when a task failed to set up, the harness or grader failed, or the server exited early; failed tasks stay in the denominator.
- **Grading:** model-written code under `jest` and model-written SQL run under `sandbox-exec` with no network, writes only in the task workspace, and the Aider reference solutions unreadable. BIRD results compare as row sets, or as sequences for questions that ask for an order (`"ordered": true` in `bench/tasks/bird.json`).
- **Replay:** `bench/replay.ts` re-scores the tokens a recorded run sampled, teacher-forced, under other weights (`llama.cpp`) or engine configs (inkling-metal4, shaped like speculative verification), and reports per task how often each greedy prediction matches the reference model's, plus the log-likelihood loss for `llama.cpp` scorers. About 2 min per task and scorer instead of a 40-min suite run, it separates weight, engine and decoding effects (see [Root causes](#root-causes-of-the-metal4-gap)). Image tasks are skipped.
- **New bench sources** need a manifest (`bench/prepare.ts`), a grader (`bench/graders.ts`), and a task factory plus an entry in `KINDS` (`bench/suite.ts`).

To validate a patched `llama.cpp` build against stock logits, backend op tests, graph placement, and `llama-bench` speed (exits non-zero on a failed step or a mean KLD above 0.01):

```sh
scripts/kld-baseline.sh <llama.cpp-b13065-source> <stock-bin-dir>   # once: KLD corpus (sha256-checked) and stock logits
scripts/validate-patch.sh <patched-bin-dir>
```

## Repository layout

| Path | Role |
| --- | --- |
| `scripts/download.sh` | Downloads the pinned GGUF or ExecuTorch files into `models/` via `.venv/bin/hf` and checks `scripts/models.sha256` |
| `scripts/serve.sh` | Launches the engine in `configs/<name>.args` (default `llama-server`), optionally behind codex-llama.cpp-bridge (`--search-proxy`) |
| `scripts/glimmer/` | Muse Inference server, Responses adapter and pinned Nix builds for Glimmer |
| `scripts/metal4-weights.sh`, `scripts/gguf-retype.ts` | Build inkling-metal4 weights from an Inkling-2-Mini GGUF: NVFP4 experts with per-expert scales and `Q4_0` or `Q8_0` loop controllers, then the engine's `quantize_models.sh` (attention, loop and head types via `ATTN_TYPE`, `LOOP_TYPE`, `OUTPUT_TYPE`) |
| `bench/replay.ts`, `scripts/replay-tokens.py`, `tools/llama-score.cpp` | Teacher-forced replay of recorded runs: chat rendering and tokenization (the engine's template and tokenizer, identical to `llama.cpp`'s for text), `llama.cpp` scorer (`scripts/build-llama-score.sh`) |
| `scripts/kld-baseline.sh` | Rebuilds the KLD corpus and the stock logits that `validate-patch.sh` compares against |
| `scripts/validate-patch.sh` | Validates a PR #32808 build against stock logits, backend op tests, graph placement, and `llama-bench` |
| `patches/` | PR #32808 rebased onto b13065, as built and validated here |
| `configs/` | Server flag files: `best.args` (selected) plus candidate definitions and `metal4-*.args` |
| `engines/inkling-metal4` | Submodule: [ahirner/inkling-metal4](https://github.com/ahirner/inkling-metal4), a fork of [taharafiq/inkling-metal4](https://github.com/taharafiq/inkling-metal4) (fused Metal 4 engine with an OpenAI-compatible server) with these commits (mainline GGUF layout, `/tokenize`, SSE keepalives, current llama.cpp recipe fixes, temperature sampling with coupled drafts, measured-cost draft planning, split-K drafter attention, `Q8_0` attention with fast prefill, teacher-forced replay scoring) |
| `harness/` | Code-mode agent loop (`agent.ts`), streaming client (`llm.ts`), and QuickJS sandbox with workspace-confined host APIs (`sandbox.ts`) |
| `bench/` | Dataset preparation and task manifests (`prepare.ts`, `tasks/`), task definitions (`suite.ts`), graders and OS isolation (`graders.ts`, `isolate.ts`), runner, probes, summaries, and CSV reporter |
| `results/` | Committed CSV summaries (`full.csv`, `smoke.csv`, `probe.csv`) |

## Selection criteria

The target is a MacBook Pro M5 Pro with 48 GB unified memory, Metal inference, vision and a speculative drafter. The selection criteria apply in order.

1. **Hard resource bounds:** >100K usable context and <28 GB Metal memory.
2. **Ranked time-to-answer:** total wall-clock time across the benchmark suite (12 ChartQA-human, 12 BIRD mini-dev (SQLite), and 12 Aider-polyglot JS tasks executed through the code-mode harness), plus 10 min, the longest per-task cap, for every task solved fewer than the top-scoring configuration. A configuration must save more than 10 min per lost task to outrank a better solver. `node bench/report.ts full` sorts runs by it.

## Inkling model inventory

All evaluated variants share the `inkling2_loop` architecture: 26.07B parameters, 128 MoE experts with 8 active per token, and 24 physical blocks with the middle 12 looped 3× for 48 logical layers. Physical layers 5, 11, 17, and 23 use global attention (8 global visits per token after looping), while all remaining layers use a 1,024-token sliding window. Attention uses 24 query heads, 8 KV heads, head dim 128, ShortConv cache length 4, and a 201,024-entry padded vocabulary (200,058 unpadded).

| Candidate | Repository | Quantization | Disk size | Configs |
| --- | --- | --- | ---: | --- |
| **A** DASLab IQ3_S | [ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | Per-tensor GSQ-RCO (`IQ3_S` base) | 11.4 GB (10.6 GiB) | `a-daslab-iq3s`, `a-nodraft` |
| **B** Caveling IQ3_S | [caveman-so/caveling-2-mini-GSQ-RCO-GGUF](https://huggingface.co/caveman-so/caveling-2-mini-GSQ-RCO-GGUF) | DASLab RCO experts, `Q8_0`/`BF16` attention | 11.6 GB (10.8 GiB) | `best`, `b-caveling-iq3s`, `b-nodraft` |
| **C** Caveling NVFP4 | [caveman-so/caveling-2-mini-GGUF](https://huggingface.co/caveman-so/caveling-2-mini-GGUF) | Native NVFP4 experts, `BF16` attention | 18.2 GB (17.0 GiB) | `c-caveling-nvfp4`, `c-nodraft` |

- **Shared auxiliary weights:** Caveling fine-tuned only the 168 attention projections and reports ~40% fewer reasoning tokens at matched accuracy (effort `xhigh`). The source weights of the vision projector and of the DSpark drafter (`mtp.safetensors`) are byte-identical between Inkling-2-Mini and Caveling-2-Mini. The GGUF conversions differ by repository, so `best` pairs DASLab's `mmproj` (642 MB) with Caveling's `Q8_0` drafter (404 MB).
- **No rflx-infer:** Reflexivity's inference engine is not public (`research-reflexivity/inference-systems` holds only the paper), and their blog's claim that `llama.cpp` disables speculative decoding on Inkling 2 is outdated.
- **Native DSpark support:** mainline `llama.cpp` (since about b12720) runs DSpark speculative decoding on Inkling-2-Mini via `--spec-type draft-dspark` with recurrent-state checkpoint rollback. Both DASLab's and Caveling's `Q8_0` drafters load directly on b13065. If another build rejects a drafter over padded vs unpadded `markov_w1` layout ([llama.cpp #33091](https://github.com/ggml-org/llama.cpp/issues/33091)), substitute an alternate drafter GGUF via `scripts/download.sh fallback-drafters`.

The historical Inkling tables below use their original best score of 32. The report recalculates the penalty using the highest score among the displayed runs.

## Glimmer benchmarks

After [preparing the suite](#benchmark-suite), stop any other model server to keep the GPU free. These commands start a managed server for each run. Substitute `glimmer-llama` for the GGUF comparison.

```sh
npm run smoke -- --config glimmer
npm run full -- --config glimmer
npm run probe -- --config glimmer --note Glimmer
node bench/report.ts full
node bench/report.ts probe --note Glimmer
```

The [full suite](results/full.csv) uses the same tasks, order, grading and time limits as Inkling (3 min for ChartQA, 6 for BIRD and 10 for Aider). Both Glimmer engines use a single 131,072-token slot, vision, seven DFlash2 proposals and [Meta's sampling settings](https://dev.meta.ai/docs/muse-glimmer/settings). The harness sends the measured effort directly to Chat Completions. Use `--effort low` or `--effort high` to change it.

| Config | Effort | Score | Ranked min | ChartQA | BIRD | Aider | Min | Median s/task | Generated | Gen tok/s | Timeouts | Process GiB (est.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `glimmer` | low | 34/36 | 20.8 | 11/12 | 11/12 | 12/12 | 20.8 | 32.2 | 22.7K | 25.4 | 0 | 21.19 |
| `glimmer` | low | 33/36 | 31.9 | 11/12 | 10/12 | 12/12 | 21.9 | 33.1 | 23.0K | 25.2 | 0 | 21.20 |
| `glimmer` | medium | 34/36 | 36.0 | 11/12 | 11/12 | 12/12 | 36.0 | 58.0 | 37.6K | 23.1 | 0 | 21.20 |
| `glimmer` | medium | 34/36 | 37.0 | 11/12 | 11/12 | 12/12 | 37.0 | 53.6 | 38.6K | 23.1 | 0 | 21.25 |
| `glimmer-llama` | low | 33/36 | 37.1 | 11/12 | 10/12 | 12/12 | 27.1 | 39.6 | 22.6K | 21.5 | 0 | 22.62 |
| `glimmer` | medium | 34/36 | 38.8 | 11/12 | 11/12 | 12/12 | 38.8 | 56.6 | 39.5K | 23.3 | 0 | 21.21 |
| `glimmer` | low | 32/36 | 40.0 | 11/12 | 9/12 | 12/12 | 20.0 | 30.8 | 21.5K | 25.6 | 0 | 21.19 |
| `glimmer-llama` | medium | 34/36 | 47.7 | 11/12 | 11/12 | 12/12 | 47.7 | 69.3 | 40.9K | 19.6 | 0 | 22.95 |
| `glimmer` | high | 34/36 | 62.2 | 11/12 | 11/12 | 12/12 | 62.2 | 91.2 | 68.4K | 21.7 | 0 | 21.17 |

**Use medium for consistent results.** Muse passed the same 34 tasks three times, averaging 37.3 minutes. High matched that score in 62.2 minutes. The GGUF run at medium took 47.7 minutes, accepted 45.3% of proposed tokens and used 21,527 MiB of Metal memory.

**Low wins on ranked time.** It averaged 33/36 in 20.9 minutes on Muse, or 30.9 minutes with the miss penalty. SQL was the only source of variation. One run left a newline in `bird-52` and two returned extra columns in `bird-474`. All nine Glimmer runs passed every coding task and solved `bird-329`, which requires splitting a list of purchases.

At medium effort, Muse generated about half as many tokens as Inkling `best` (38.6K on average vs 75.6K). It gained two SQL answers by returning the card text on one line (`bird-52`) and finding all 102 banned cards in the requested format (`bird-61`). Both models missed the following tasks under the original grading rules.

- In [`chartqa-23`](bench/tasks/chartqa.json), the smallest green and blue bars are 58 and 24. Glimmer answered 2.42, consistent with 58 ÷ 24. The dataset expects 1.216666667.
- In [`bird-0`](bench/tasks/bird.json), Glimmer used the stored percentage. It differed from the reference ratio of two counts by 3.3 × 10⁻¹⁶, enough to fail exact comparison.

The [decode probe](results/probe.csv) averages code, SQL and prose throughput. The Muse numbers include both passes at each depth. The first run completed all nine decode samples, then hit Node's five-minute wait for HTTP headers on the fit prompt. The launcher now starts Chat streaming after at most one second of waiting for the worker. The second pass retrieved the phrase with a cold cache.

| Config | Decode effort | 0K tok/s | 32K tok/s | 96K tok/s | Fit tokens | Prefill tok/s | Needle | Process est. | Metal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `glimmer` | medium | 20.6 | 15.4 | 16.5 | 126,732 | 250.8 | pass | 23.52 GiB | — |
| `glimmer-llama` | medium | 16.4 | 14.4 | 11.2 | 126,732 | 147.5 | pass | 20.70 GiB | 21,526 MiB |

Both fit requests used low effort with zero cached tokens. Prefilling 126,732 tokens took 8.4 minutes on Muse and 14.3 on llama.cpp. At 0K, 32K and 96K, llama.cpp accepted 34%, 34% and 36% of draft tokens respectively.

Seven DFlash2 proposals gave the highest average short-context throughput on Muse. Each setting below ran the same three prompts twice at medium effort, with 512 generated tokens per sample. To repeat a setting, use `npm run probe -- --config glimmer --mode decode --depths 0,0 --effort medium --args="--dflash-n-draft 3"`. Use `--args="--no-dflash"` to disable drafting.

| Proposals | Off | 3 | 7 | 11 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean tok/s | 9.8 | 16.0 | **20.6** | 16.0 | 18.8 |

The same prompt used for the fit probe also went through the search bridge at medium effort. Glimmer retrieved the phrase from 126,732 tokens in 9 min 5 s. The longest gap between streaming events was 15.0 s. The next turn reused 126,927 of 126,947 tokens, streamed its first reasoning text after 0.96 s and finished in 43.8 s. The worker footprint estimate reached 23.50 GiB. Muse reports neither a Metal allocation breakdown nor draft acceptance for this export. Its process estimate covers the inference worker and excludes the Python front end and search bridge.

## Benchmark results

Measured on an Apple M5 Pro (48 GB) using `llama.cpp` b13065 + PR #32808 at 128K context, `q8_0` KV cache, `-ub 512`, `-np 1`, and `reasoning_effort: "high"`. The full suite runs 36 tasks in fixed order with per-task caps of 3 min (ChartQA), 6 min (BIRD), and 10 min (Aider), up to 25 turns per task. Timeouts score 0 and count as the full cap. Each configuration ran once. The runs predate the current harness, whose Aider prompt names `jest.test()` instead of `test()`; re-grading them with the current graders (isolated `jest`, ordered BIRD comparison) changed no verdict.

| Config | Score | Ranked | ChartQA | BIRD | Aider | Total time | Median/task | Generated | Gen tok/s | Draft acc | Timeouts | Metal |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B Caveling IQ3_S + DSpark** (`best`) | **32/36** | **47.3 min** | 11/12 | 9/12 | 12/12 | **47.3 min** | 47.9 s | 75.6K | 31.6 | 0.59 | 0 | 15.7 GiB (`16,095 MiB`) |
| B Caveling IQ3_S, undrafted | 30/36 | 70.7 min | 11/12 | 8/12 | 11/12 | 50.7 min | 55.5 s | 83.9K | 32.8 | — | 2 | 14.0 GiB (`14,314 MiB`) |
| A DASLab IQ3_S, undrafted | 31/36 | 85.2 min | 11/12 | 9/12 | 11/12 | 75.2 min | 82.1 s | 132.6K | 32.3 | — | 2 | 13.8 GiB (`14,113 MiB`) |

- **Caveling cuts time-to-answer by generating less.** Undrafted B generated 37% fewer tokens than undrafted A (83.9K vs 132.6K) at matching decode speed (32.8 vs 32.3 tok/s) and comparable accuracy, cutting total time-to-answer by 1.5× (50.7 vs 75.2 min). The drafted run (`best`) generated 75.6K tokens in 47.3 min (1.6× faster than A).
- **Candidate C (NVFP4) trails B on throughput and memory headroom.** It passed smoke (101.2 s) and shares B's fine-tune, yet decodes at 15.5% lower throughput (30.5 vs 36.1 tok/s, or 18% longer per token) and consumes 20.5 GiB of Metal undrafted (22.3 GiB with DSpark), so a full run was skipped.
- **DSpark breaks roughly even on real agent trajectories.** Aggregate decode rate on `best` was 4% lower than undrafted B (31.6 vs 32.8 tok/s) at 0.59 overall acceptance (mean accepted length 2.77 tokens/step, per-position acceptance 0.74, 0.57, 0.45). From one run each, the 7% shorter total runtime and +2 score of `best` over undrafted B cannot be told apart from run-to-run variance: that run happened to generate 10% fewer tokens and hit no timeouts. DSpark remains enabled in `best` because it meets the drafter requirement at neutral wall-clock cost while staying well under the 28 GB Metal limit.
- **Task breakdown on `best`:** ChartQA 2.1 min (11/12), BIRD 18.9 min (9/12), and Aider 26.3 min (12/12). All three full runs completed all 36 tasks without harness or server errors; every failure is a wrong answer, a per-task time cap, or the 25-turn limit. Multi-turn KV cache reuse on `best` covered 91% of prompt tokens (1.08M cached vs 102K newly prefilled).

## inkling-metal4 experiments

[inkling-metal4](https://github.com/taharafiq/inkling-metal4) v17.0 (`engines/inkling-metal4`) is a fused Metal 4 engine for Inkling-2-Mini with DSpark tree drafting and its own OpenAI-compatible server. Its recipe keeps the native NVFP4 experts and quantizes the dense projections, loop controllers and output head to `Q4_0` (14.94 GB). Two targets went through it: Unsloth's `UD-Q8_K_XL` (the engine's recommendation) and Caveling NVFP4 (the fine-tune in `best`, `BF16` attention). Both use Unsloth's DSpark drafter (`Q4_0`, Markov head `BF16`, 271 MB) and the F16 `mmproj`, at 128K context with `f16` KV. `metal4-caveling-q8` raises Caveling's attention projections and loop controllers to `Q8_0` (15.27 GB; see [Attention precision](#root-causes-of-the-metal4-gap)).

```sh
git submodule update --init
scripts/download.sh core && scripts/download.sh metal4
(cd engines/inkling-metal4 && make)   # Apple clang + Metal 4 SDK; in a nix shell: env -u SDKROOT -u NIX_CFLAGS_COMPILE -u NIX_LDFLAGS DEVELOPER_DIR=/Library/Developer/CommandLineTools make CXX=/usr/bin/clang++
scripts/metal4-weights.sh models/metal4/unsloth models/unsloth__Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q8_K_XL.gguf
scripts/metal4-weights.sh models/metal4/caveling models/caveman-so__caveling-2-mini-GGUF/Caveling-2-Mini-NVFP4.gguf
ATTN_TYPE=q8_0 LOOP_TYPE=q8_0 scripts/metal4-weights.sh models/metal4/caveling-attnq8-loopq8 models/caveman-so__caveling-2-mini-GGUF/Caveling-2-Mini-NVFP4.gguf
npm run full -- --config metal4-caveling-calibrated
```

Full suite, same tasks and caps as above:

| Config | Score | Ranked | ChartQA | BIRD | Aider | Total time | Median/task | Generated | Gen tok/s | Draft acc | Turn-cap loops | Process memory |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `metal4-caveling-calibrated` | **32/36** | **26.9 min** | 11/12 | 9/12 | 12/12 | 26.9 min | 26.2 s | 80.6K | 61.5 | 0.69 | 0 | – |
| `metal4-caveling-calibrated` | **32/36** | 29.8 min | 11/12 | 9/12 | 12/12 | 29.8 min | 19.2 s | 90.8K | 59.2 | 0.67 | 0 | – |
| `metal4-caveling-calibrated` | 31/36 | 29.9 min | 11/12 | 8/12 | 12/12 | **19.9 min** | 20.6 s | 64.1K | **64.6** | 0.70 | 0 | – |
| `metal4-caveling-exact` | **32/36** | 30.6 min | 11/12 | 9/12 | 12/12 | 30.6 min | 23.8 s | 81.8K | 51.1 | 0.49 | 0 | – |
| `metal4-caveling-calibrated` | 31/36 | 31.1 min | 11/12 | 8/12 | 12/12 | 21.1 min | 21.6 s | 64.1K | 61.9 | 0.68 | 0 | – |
| `metal4-caveling-ngram` | 31/36 | 36.9 min | 11/12 | 8/12 | 12/12 | 26.9 min | 26.7 s | 67.5K | 51.0 | 0.50 | 0 | – |
| `metal4-caveling-calibrated` | 31/36 | 42.3 min | 11/12 | 9/12 | 11/12 | 32.3 min | 25.0 s | 95.5K | 58.7 | 0.71 | 0 | – |
| `best` (`llama.cpp`) | **32/36** | 47.3 min | 11/12 | 9/12 | 12/12 | 47.3 min | 47.9 s | 75.6K | 31.6 | 0.59 | 0 | 26.0 GiB (estimate) |
| `metal4-caveling-calibrated` (before split-K drafter attention) | 30/36 | 48.7 min | 11/12 | 7/12 | 12/12 | 28.7 min | 26.3 s | 85.5K | 62.3 | 0.70 | 0 | – |
| `metal4-caveling-calibrated` | 28/36 | 70.7 min | 11/12 | 6/12 | 11/12 | 30.7 min | 22.0 s | 84.2K | 60.4 | 0.69 | 0 | – |
| `metal4-caveling` | 27/36 | 88.1 min | 11/12 | 7/12 | 9/12 | 38.1 min | 21.6 s | 178.6K | 86.7 | 0.74 | 4 (25.2 min) | 20.1 GiB |
| `metal4-unsloth` | 25/36 | 128.9 min | 11/12 | 6/12 | 8/12 | 58.9 min | 44.1 s | 252.2K | 78.3 | 0.62 | 4 (28.7 min) | 20.1 GiB |

`metal4-caveling` and `metal4-unsloth` decode greedily with lossy verification; the other metal4 configs sample at the requested temperature with exact verification (see [Root causes](#root-causes-of-the-metal4-gap)) and differ only in draft planning, so their outputs follow the same distribution. Gen tok/s of the greedy runs counts their loops, which drafts accept easily.

Decode probe (tok/s, mean of `code`, `sql` and `prose`; effort `high`; greedy, before the fixes below) and the 126.6K fit probe:

| Config | @0 | @32K | @96K | Fit prefill | Fit decode | Needle |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `metal4-caveling` | 70.7 | 48.8 | 24.2 | 456.2 tok/s (4.6 min) | 19.2 | found |
| `metal4-unsloth` | 67.7 | 40.9 | 23.1 | 428.8 tok/s (4.9 min) | 9.4 | found |
| `best` | 27.5 | 23.9 | 18.9 | 275.3 tok/s (7.7 min) | 15.6 | found |

- **Greedy decoding costs more than the speed gains.** The engine took the argmax and ignored `temperature`/`top_p` (until the fixes below), while Inkling recommends temperature 1.0. In each run 4 tasks fell into a reasoning loop that repeats a check until the 32K-token turn cap (e.g. "Now, let me also double check the … test … Done above. ✓"), and all 4 failed. On Caveling those loops took 25.2 of 38.1 min and 76% of the generated tokens; the other 32 tasks finished in 12.9 min. `best` solved all 5 tasks that looped in either run.
- **Caveling keeps its shorter reasoning under 4-bit attention.** It generated 29% fewer tokens than Unsloth's weights and halved the median task time (21.6 vs 44.1 s), so `Q4_0` attention did not erase the fine-tune's benefit.
- **The speedup shrinks with depth.** Against `best`, decode is 2.6× faster at depth 0, 2.0× at 32K and 1.3× at 96K. At 32K and beyond, prefill is about 1.6–1.9× faster.
- **Memory stays under the limit:** 20.1 GiB (21.6 GB) peak process footprint over the full bench. All of it is Metal buffers: the no-copy weight mappings count as dirty GPU memory, and the KV is `f16` for the whole 128K context.
- **Prompt cache reuse needs exact extensions.** The engine reuses its KV only when a prompt extends the previous sequence, as each agent turn does (87–92% of prompt tokens cached), so the decode probe's shared filler is prefilled again for every prompt.
- **Sampling with exact verification matches `best`'s score at 1.5 to 2.4× its speed.** Nine runs of the sampled configs solved 28 to 32 tasks (30.9 on average) in 19.9 to 32.3 min. `best`'s weights solved 32 and 30 tasks in 47.3 and 50.7 min (`b-nodraft` runs them without drafting, which leaves outputs unchanged). The six `metal4-caveling-calibrated` runs with split-K drafter attention averaged 30.8 tasks in 26.8 min: two took less than half of `best`'s time at 31/36, two solved 32/36 in 26.9 and 29.8 min, and one fell to 28/36. Run-to-run variance in generated tokens dominates total time; aider-transpose alone took 3.5 to 10 min, and without it the six runs took 16.2 to 22.3 min.
- **One task separates the metal4 weights and engine from `best`.** bird-329 asks for counts of items listed comma-separated inside expense descriptions, and failing runs group whole descriptions after a few turns instead of inspecting them. Over repeated runs of that task, `best` solved 11 of 11, `llama.cpp` with the metal4 weights 6 of 8, and the engine 5 of 14. Part of the gap is the `Q4_0` recipe: `best` keeps attention at `Q8_0`/`BF16`, which `metal4-caveling-q8` now runs too (see [Attention precision](#root-causes-of-the-metal4-gap)). Whether the engine adds to it is open. A first check of its prompt-cache path found one divergence from a fresh prefill larger than a near-tie (0.83 logits at the first reasoning word of a turn).
- **Selection.** By ranked time-to-answer, `metal4-caveling-calibrated` leads in 5 of its 7 runs. `best` (`configs/best.args`) stays unchanged while the bird-329 gap is open.

### Root causes of the metal4 gap

`metal4-caveling` runs the same fine-tune as `best` but solved 5 tasks fewer. Replaying `best`'s recorded BIRD runs (bird-188, bird-194 and bird-329: 11.6K model-sampled tokens over 3 to 9 turns) against Caveling NVFP4 in `llama.cpp` as the reference separates the causes:

```sh
node bench/replay.ts --run runs/b-caveling-iq3s/full-2026-12-08T14-49-55 --tasks bird-188,bird-194,bird-329 \
  --ref models/caveman-so__caveling-2-mini-GGUF/Caveling-2-Mini-NVFP4.gguf \
  --llama best=models/caveman-so__caveling-2-mini-GSQ-RCO-GGUF/Caveling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --llama metal4-weights=models/metal4/caveling/inkling-surg-q4_0-outq4_0.gguf \
  --metal4 exact=metal4-caveling-exact --metal4 "dk6=metal4-caveling,--moe-draft-k 6" --metal4 dk2=metal4-caveling
```

| Scorer | Top-1 agreement | Δnll (nats/token) |
| --- | ---: | ---: |
| `best` weights (`IQ3_S`) in `llama.cpp` | 97.11% | −0.012 |
| inkling-metal4 weights in `llama.cpp` | 96.41% | +0.008 |
| inkling-metal4, exact expert routing (`--moe-v12-mode 0`) | 96.53% | |
| inkling-metal4, SafeHighK routing with `--moe-draft-k 6` | 95.97% | |
| inkling-metal4, SafeHighK routing with `--moe-draft-k 4` | 95.22% | |
| inkling-metal4, SafeHighK routing with `--moe-draft-k 2` (as benched) | 91.98% | |

`best` sampled these tokens, which favors its own likelihood. The engine renders chats and tokenizes like `llama.cpp`, and with exact routing it agrees with `llama.cpp` running its weights, so neither the template nor the engine's arithmetic is at fault. The `Q4_0` recipe costs 0.7 points against `IQ3_S`. The same holds at depth: on `best`'s aider-transpose and aider-forth runs (17.7K sampled tokens, contexts up to about 20K tokens) the agreement is 96.82% for `best`, 96.19% for the metal4 weights in `llama.cpp` and 96.22% for the engine.

- **Lossy verification.** Upstream's `--moe-v12-mode 1 --moe-draft-k 2` gives only the first row of a speculative verification batch its exact top-8 experts. Draft rows get their top 2 plus whatever experts other rows already loaded, and their predictions decide which drafts are accepted. One in 12 greedy predictions changes (91.98% agreement), and agent turns compound the drift. Prefill is exact, which is why ChartQA (median 279 generated tokens over 3 turns) kept its score while BIRD and Aider (1.6K and 2.7K tokens over 8 to 9 turns) lost 5 tasks.
- **Greedy decoding** looped on 4 tasks (see above).
- **Fix: `metal4-caveling-exact`**, with exact routing plus temperature sampling in the engine. The LM-head kernels pick the Gumbel-max token: the softcapped logit divided by the temperature, plus noise hashed from a per-request seed, the token's position and the vocabulary index. A position's sample is fixed before verification, so exact-match acceptance stays lossless. The DSpark drafter adds the same noise, so it drafts the target's sample instead of its argmax. The uniforms use 23 bits: with 24, the largest rounds to 1.0 in `float`, and the resulting infinite noise produced junk tokens at about 1%. It scored 32/36, equal to `best`, in 30.6 min.
- **Draft planning under exact routing (`metal4-caveling-calibrated`).** Each verification row loads its own experts: one row takes about 20 ms, mostly streaming expert weights, and each further row adds 5 to 11 ms, up to about 80 ms for eight. Upstream's fixed cost model, calibrated for greedy SafeHighK decoding, drafts too much under these costs, and n-gram matches bypassed it entirely: at 25K tokens of context, 8-row n-gram batches were accepted 0.3 of the time, slower than no drafting. `--tau -2` plans from measured acceptance per drafter margin and per n-gram match length, and from measured costs of the drafter and of each batch size, and verifies an n-gram proposal only when its expected tokens per ms beat the DSpark steps'. N-gram acceptance is learned from every proposal against the tokens actually emitted, so proposals that lose still update it. On recorded agent turns at T=1, decode went from 85, 81 and 67 tok/s to 89, 84 and 71 tok/s at 0.7K, 1.7K and 3.6K tokens of context, held at 63 tok/s at 9.4K, and went from 33 to 49 tok/s at 25K; the full runs' generation rate went from 51 to 59–62 tok/s. N-gram drafts alone (`metal4-caveling-ngram`) gained nothing: a simulation over the recorded Aider runs bounds them at 58 tok/s even with perfect draft lengths, against 47 without drafts.
- **Drafter attention.** The DSpark drafter's attention gave each head and row one threadgroup that walked the whole context one key at a time, half of the drafter's 9.3 ms per step at 25K tokens. Splitting the keys into chunks, with 8 lanes per key, brings the drafter to 7.2 ms, of which about 4.5 ms do not depend on depth, mostly weight streaming.
- **Attention precision (`metal4-caveling-q8`).** The recipe quantizes Caveling's `BF16` attention projections (q, k, v, gate, output, relative position, sink and conv projections) and its `F32` loop controllers to `Q4_0`; `best` keeps attention at `Q8_0`/`BF16` and the controllers at `F32`. Raising them one group at a time to `Q8_0`, scored on 29.3K tokens `best` sampled in bird-188, bird-194, bird-329, aider-transpose and aider-forth:

  | Weights | Top-1 agreement (`llama.cpp`) | Δnll | Top-1 agreement (engine) |
  | --- | ---: | ---: | ---: |
  | metal4 recipe, all `Q4_0` | 96.28% | +0.011 | 96.34% |
  | + attention `Q8_0` | 98.10% | +0.001 | |
  | + loop controllers `Q8_0` (`metal4-caveling-q8`) | 98.33% | +0.001 | 98.28% |
  | + output head `Q8_0` (`metal4-caveling-q8-head`) | 98.44% | −0.000 | 98.45% |
  | `best` (`IQ3_S`) | 96.94% | −0.010 | |

  Attention accounts for most of the gap to the reference; the loop controllers add 14 MB for another 0.2 points. The engine's prefill needed `Q4_0` attention, so `Q8_0` matrices now go through the same Metal 4 matrix tile with a `Q8_0` block decoder, and the `Q8_0` head kernels sample like the `Q4_0` ones. On `Q4_0` weights the engine's greedy output after a recorded 2.4K-token prefill is unchanged token for token. At 9.4K tokens of context, verifying 2 rows takes 34.6 instead of 31.6 ms and 4 rows 64.7 instead of 54.8 ms; prefill is 10 to 25% slower. The `Q8_0` head would add another 7% per verification for 0.1 points, so `metal4-caveling-q8` keeps it at `Q4_0`.

  ```sh
  node bench/replay.ts --run runs/b-caveling-iq3s/full-2026-12-08T14-49-55 --tasks bird-188,bird-194,bird-329,aider-transpose,aider-forth \
    --ref models/caveman-so__caveling-2-mini-GGUF/Caveling-2-Mini-NVFP4.gguf \
    --llama q8=models/metal4/caveling-attnq8-loopq8/inkling-surg-q8_0-outq4_0.gguf --metal4 engine-q8=metal4-caveling-q8
  ```

The recipe needed adapting to current inputs and `llama.cpp` (local submodule commits, plus `scripts/metal4-weights.sh`). Output sizes still match upstream's 14.94 GB and 271 MB:

- **Mainline GGUF layout:** Unsloth's root files and Caveling now use mainline's `inkling2_loop` layout. Its tensors are byte-identical to the `inkling2` layout the engine read; only the loop tensors are named and grouped differently, so the engine now reads both layouts.
- **Experts of layers 20–23** ship as `BF16` (Unsloth) or `Q8_0` (Caveling), but the engine runs only NVFP4 or `BF16` experts, and only NVFP4 on its fast path. `scripts/gguf-retype.ts` converts them to NVFP4 with per-expert global scales, the format of the native layers (relative RMSE 0.095 on layer 20, against 0.105 for ggml's NVFP4 without global scales and 0.087 for `Q4_0`).
- **Loop controllers:** `llama-quantize` (b12611+) keeps Inkling's loop tensors unquantized, so `gguf-retype.ts` quantizes them to `Q4_0` as the recipe intends, or to `Q8_0` with `LOOP_TYPE=q8_0` (Caveling stores them as `F32`, which the engine cannot run).
- **Output-head pattern:** the recipe's `output\.weight` override also matched `blk.N.attn_output.weight`, and `llama-quantize` applies the first matching override, so attention outputs always took the head's type. Harmless while both were `Q4_0`; the pattern is now anchored.
- **Drafter:** the engine reads Unsloth's original DSpark format, now `dspark-Inkling-2-Mini-Q8_0_Old.gguf`; the root and Caveling drafters use mainline's newer format.
- **Server:** an SSE keepalive during long prefills, and `/tokenize` for the probe.

## Measurement insights

### Metal flash-attention patch

Measured on candidate A (`DASLab IQ3_S`) with `llama-bench -fa 1 -ngl 99 -p 512 -n 128` (`-ub 512`):

| Build | KV | pp512 | tg128 | pp512 @ 32K | tg128 @ 32K | pp512 @ 64K | tg128 @ 64K | Graph splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock b13065 | `f16` | 435 | 21.1 | 55.8 | 3.95 | — | — | 98 |
| Patched (+PR #32808) | `f16` | 509 | 35.3 | 401 | 29.2 | 312 | 26.5 | 2 |
| Patched (+PR #32808) | `q8_0` | 594 | 34.2 | 391 | 30.1 | 321 | 27.8 | 2 |

- **Stock b13065 places global flash-attention on the CPU even with `f16` KV.** That creates 98 graph splits with a 788 MiB Metal compute buffer plus a 70–521 MiB CPU compute buffer scaling with depth. Even at depth 0, decode drops from 35.3 to 21.1 tok/s. At 32K, patched `q8_0` runs 7.6× faster on decode and 7.0× faster on prefill (`f16` patched runs 7.4× and 7.2× faster). Stock 64K fills (~30 min) were omitted.
- **PR #32808 keeps global attention on Metal.** Graph splits drop to 2 and the Metal compute buffer remains 788 MiB.
- **`q8_0` KV quantization halves memory with a slight depth speedup.** It outperforms `f16` at long context (30.1 vs 29.2 tok/s at 32K and 27.8 vs 26.5 tok/s at 64K).

Numerical validation via `scripts/validate-patch.sh` passes all 5,694 `FLASH_ATTN_EXT` cases plus 360 `fa_vec` slice cases in `test-backend-ops -b MTL0`, and matches stock logits on 2 chunks of unmemorized repository code and prose (`llama-perplexity --kl-divergence`):

| Path | Mean KLD | 99.9% KLD | Same top token |
| --- | ---: | ---: | ---: |
| Batched (`-c 8192`, `f16` KV) | 0.0037 | 0.20 | 98.5% |
| Batched (`-c 8192`, `q8_0` KV) | 0.0055 | 0.26 | 98.2% |
| Single-token vec kernel (`-c 2048`, `-ub 1`, `f16` KV) | 0.0016 | 0.07 | 99.5% |

Use unmemorized code and prose for KLD validation (this repository's source gives PPL 1.64 at `-c 8192`). Memorized public corpora such as Exercism instructions yield PPL 1.10 and mask numerical divergence. `scripts/kld-baseline.sh` rebuilds the exact corpus used here (this repository at `fc5b2cc`, the start of `convert_hf_to_gguf.py` at b13065, and the Exercism instructions) and the stock logits.

### Speculative decoding analysis

Small verification batches are expensive on this 128-expert MoE because each additional token routes to distinct experts, increasing weight reads (`llama-bench` on candidate A, `q8_0` KV):

| Tokens per batch | 1 | 2 | 3 | 4 | 5 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Throughput (tok/s) | 37.4 | 53.6 | 64.1 | 71.0 | 74.2 | 84.6 |
| Step cost vs 1 token | 1.0× | 1.4× | 1.75× | 2.1× | 2.5× | 3.5× |

Verifying 3 drafted tokens evaluates a 4-token batch (2.1× the cost of a single-token decode step), and drafting plus state rollback and sampling adds ~17–24 ms per step on top (~10–13 ms in draft generation alone). At `n-max 3`, DSpark therefore breaks even only near ~60% acceptance.

DSpark parameter sweep on candidate A (128K context, `q8_0` KV, effort `high`). The decode probe averages `code`, `sql`, and `prose` prompts at depths 0 and 8K:

| Configuration | Probe tok/s (@0 / @8K) | Probe acc (range) | Smoke tok/s (2 runs) | Smoke acc |
| --- | ---: | ---: | ---: | ---: |
| Undrafted | 37.3 / 35.9 | — | 34.8, 36.2 | — |
| Greedy, `n-max 3` (default) | 30.9 / 27.0 | 0.23–0.53 | 34.8, 37.4 | 0.58–0.63 |
| Greedy, `n-max 2` | 32.7 / 31.7 | 0.29–0.58 | — | — |
| Greedy, `n-max 3`, CPU draft sampling | 32.9 / 31.8 | 0.24–0.53 | — | — |
| Probabilistic, `n-max 2` | 27.3 / 28.4 | 0.36–0.73 | 24.9, 23.6 | 0.74–0.76 |
| Probabilistic, `n-max 3` | 25.7 / 26.9 | 0.31–0.63 | — | — |
| Probabilistic, `n-max 4` | 24.1 / 23.8 | 0.22–0.49 | — | — |
| Probabilistic, `n-max 6` | 22.8 / 21.5 | 0.17–0.45 | — | — |

- **Acceptance depends strongly on output structure.** Free-form reasoning prose at `temperature: 1.0` accepts at 0.22–0.32 (overall probe range 0.22–0.53), whereas code edits and tool-call JSON reach 0.6–0.9+, raising end-to-end agent acceptance to ~0.59.
- **Probabilistic draft sampling is slower despite higher acceptance.** Rejection sampling over the 201K vocabulary dominates step time, cutting smoke decode throughput from 34.8–37.4 to 23.6–24.9 tok/s at `n-max 2`.
- **CPU draft sampling (`--no-spec-draft-backend-sampling`)** gains ~2–5 tok/s over backend sampling on reasoning probes (32.9 / 31.8 vs 30.9 / 27.0 tok/s), matching greedy `n-max 2` (32.7 / 31.7 tok/s), while every drafted variant still trails undrafted decode on prose-heavy prompts.
- **Keep `--spec-draft-p-min` at `0`.** Because DSpark omits a confidence head, setting any positive threshold (tested at 0.5, 0.75, and 0.9 with backend and CPU sampling) causes `llama-server` to reject speculative-context initialization while still reducing depth-0 decode speed by 5–7% (34.1–35.7 vs 37.3 tok/s) relative to omitting `-md`.
- **Omit `-md` and `--spec-type` to run undrafted.** Appending `--spec-type none` while `-md` remains set keeps `draft-dspark` active. Use the undrafted configs to measure clean single-model speed.
- **Use the decode probe to rank speed knobs.** Across six passing smoke runs on candidate A, wall-clock time varied from 99 s to 235 s (3.3K–8.2K generated tokens) purely from reasoning length, masking decode-speed differences below ~30%.

### Candidate comparison

Decode probe across all three candidates (effort `high`, 128K context, `q8_0` KV):

| Candidate | Undrafted tok/s (@0 / @8K) | DSpark `n-max 3` tok/s (@0 / @8K) | Metal (undrafted / drafted) |
| --- | ---: | ---: | ---: |
| **A** DASLab IQ3_S | 37.3 / 35.9 | 30.9 / 27.0 | 13.8 / 15.5 GiB (`14,109` / `15,891 MiB`) |
| **B** Caveling GSQ-RCO IQ3_S | 36.1 / 34.8 | 30.4 / 30.2 | 14.0 / 15.7 GiB (`14,309` / `16,091 MiB`) |
| **C** Caveling NVFP4 | 30.5 / 29.6 | 29.6 / 27.5 | 20.5 / 22.3 GiB (`21,015` / `22,797 MiB`) |

- **A and B share decode speed** because they use the same per-tensor RCO expert quantization. Upgrading B's attention tensors to `Q8_0`/`BF16` adds only 0.2 GiB (`200 MiB`).
- **C pays a bandwidth and memory penalty.** Its 16.5 GiB (`16,907 MiB`) Metal weight footprint reduces undrafted decode throughput by 15.5% (18% longer per token) and adds 6.5 GiB of Metal usage over B.
- **Auxiliary Metal footprint is fixed across candidates:** the `mmproj` vision projector uses 0.7 GiB (`712 MiB`) and the DSpark drafter adds 1.7 GiB (`1,765–1,782 MiB`), predominantly for its KV cache and compute buffers.

### Long-context memory profile

Fit probe for `best` at 128K context:

- **Long-context retrieval:** a single 126,608-token prompt (filler with a mid-context needle) prefilled at 275.3 tok/s (7.7 min), retrieved the needle accurately, and decoded at 15.6 tok/s. With the same drafter, the decode probe gives 30.4 tok/s at depth 0 and 30.2 tok/s at 8K.
- **Metal memory breakdown (`15.7 GiB` / `16,091 MiB`):** 10.0 GiB (`10,201 MiB`) target weights, 2.3 GiB (`2,321 MiB`) context (`q8_0` KV across 8 global visits, 1K SWA, and ShortConv state), 1.1 GiB (`1,090 MiB`) compute, and 2.4 GiB (`2,477 MiB`) drafter plus `mmproj`. This stays well below the 28 GB limit and leaves headroom for larger context windows.
- **Process memory (estimate):** the peak dirty footprint plus the resident mmapped weights at exit, which need not peak together. It came to 21.4 GiB (23.0 GB) for the single-prompt fit probe (11.2 GiB dirty plus 10.2 GiB mapped). Across the 36-task full benchmark it reached 26.0 GiB (27.9 GB, with 16.5 GiB peak dirty) as the default 8,192 MiB `--cache-ram` prompt cache accumulated across tasks.
