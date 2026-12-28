# Benchmark guide

The [full suite](../bench/tasks/) measures how long a local agent takes to solve 36 tasks. The results below come from a 48 GB Apple M5 Pro. Each task allows up to 25 turns. A timeout counts as a miss and costs the full time limit. Timing covers agent turns, including tool calls, from the first request through the final answer.

| Task set | Tasks | Limit per task | Grading |
| --- | ---: | ---: | --- |
| [ChartQA human questions](../bench/tasks/chartqa.json) | 12 | 3 min | Normalized text or a numeric answer within 5% of the reference |
| [BIRD mini-dev](../bench/tasks/bird.json) | 12 | 6 min | SQLite result rows as a set, or in sequence when order matters |
| [Aider Polyglot](../bench/tasks/aider.json) | 12 | 10 min | JavaScript exercises graded by Jest |

The [graders](../bench/graders.ts) run SQL queries and JavaScript tests under the macOS sandbox. SQL access is read-only. The JavaScript workspace excludes the reference solution.

## Results

[Full runs](../results/full.csv) use 131,072 tokens of context and one request at a time. Scores show the observed range. Times, generated tokens and decode rates are arithmetic means across runs.

**Ranked time** adds 10 minutes per task below the highest score in the comparison. With a top score of 34, a 32/36 run incurs a 20-minute penalty. The [report](../bench/report.ts) ranks individual runs and recalculates the top score after filtering.

### Glimmer

The [`best` preset](../configs/glimmer.args) uses medium effort and greedy decoding (temperature 0). Its DFlash2 drafter proposes 15 tokens per step. Glimmer caches keys and values (KV) in four bits (Q4) for full attention and in BF16 for windowed attention.

The full-suite and long-context results compare Muse Inference RC6 with its packaged worker and a local build that enables M5 attention kernels. They predate the RC7 worker and its additional GPU optimizations.

| Worker | Draft tokens | KV | Temp | Effort | Runs | Solved / 36 | Min | Ranked min | Generated | Tok/s |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [M5](../README.md#m5-worker) | 15 | Q4 | 0 | medium | 3 | 34 | 24.1 | 24.1 | 37.0K | 37.1 |
| Packaged | 15 | Q4 | 0 | medium | 1 | 34 | 24.0 | 24.0 | 38.4K | 39.7 |
| M5 | 15 | BF16 | 0 | medium | 1 | 33 | 26.3 | 36.3 | 38.0K | 34.7 |
| M5 | 7 | BF16 | 0 | medium | 1 | 34 | 33.0 | 33.0 | 39.7K | 27.9 |
| Packaged | 7 | BF16 | 1 | low | 3 | 32–34 | 20.9 | 30.9 | 22.4K | 25.4 |
| Packaged | 7 | BF16 | 1 | medium | 3 | 34 | 37.3 | 37.3 | 38.6K | 23.2 |
| Packaged | 7 | BF16 | 1 | high | 1 | 34 | 62.2 | 62.2 | 68.4K | 21.7 |

Both workers solved the same 34 tasks at the preset defaults. The three M5 runs took 20.4–27.1 minutes as system load varied. The packaged run took 24.0 minutes. The clearest speed difference appears in [long-context generation](#long-context).

At temperature 1, low effort saved time but the SQL scores varied. Medium and high scored 34/36.

### Inkling

| Preset | Effort | Runs | Solved / 36 | Min | Ranked min | Generated | Tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `metal4-caveling-exact` | high | 1 | 32 | 30.6 | 50.6 | 81.8K | 51.1 |
| `metal4-caveling-ngram` | high | 1 | 31 | 26.9 | 56.9 | 67.5K | 51.0 |
| `metal4-caveling-calibrated` | high | 7 | 28–32 | 27.1 | 59.9 | 80.7K | 61.2 |
| `b-caveling-iq3s` | high | 1 | 32 | 47.3 | 67.3 | 75.6K | 31.6 |
| `b-nodraft` | high | 1 | 30 | 50.7 | 90.7 | 83.9K | 32.8 |
| `a-nodraft` | high | 1 | 31 | 75.2 | 105.2 | 132.6K | 32.3 |
| `metal4-caveling` | high | 1 | 27 | 38.1 | 108.1 | 178.6K | 86.7 |
| `metal4-unsloth` | high | 1 | 25 | 58.9 | 148.9 | 252.2K | 78.3 |

`metal4-caveling-calibrated` reached 32/36 in 26.9 minutes. Its seven runs ranged from 19.9 to 32.3 minutes. The two fastest decoders in the table used greedy decoding and each repeated output until the token limit on four tasks. The [engine guide](inkling.md) covers the trade-offs between sampling, draft verification and weight precision.

### Grading edge cases

Glimmer missed two tasks at the preset defaults.

- On `chartqa-23`, Glimmer divided the smallest green bar (58) by the smallest blue bar (24) and returned about 2.42. The dataset expects 1.216666667.
- On `bird-0`, the stored percentage differed from the ratio of two counts by 3.3 × 10⁻¹⁶. Exact row comparison treated them as different answers.

## Long context

On the M5 Pro, the local worker generated tokens about 7% faster at short context and 40% faster at 32K and 96K than packaged Muse. Both used the same Glimmer weights, temperature 0, 15 drafts and Q4 KV. Cold prefill throughput rose 4.5%.

| Configuration | Decode tok/s at 0K | 32K | 96K | Fit tokens | Prefill tok/s | Prefill time | Process estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer (M5, 15 drafts, Q4, greedy) | 31.2 | 29.5 | 19.6 | 126,732 | 295.2 | 7.2 min | 19.93 GiB |
| Glimmer (packaged, 15 drafts, Q4, greedy) | 29.2 | 21.1 | 14.0 | 126,732 | 282.4 | 7.5 min | 19.94 GiB |
| Glimmer (packaged, 7 drafts, BF16, temperature 1) | 20.6 | 15.4 | 16.5 | 126,732 | 250.8 | 8.4 min | 23.52 GiB |
| `b-caveling-iq3s` | 27.5 | 23.9 | 18.9 | 126,608 | 275.3 | 7.7 min | 21.42 GiB |

The [worker comparison](../results/probe.csv) contains ten measurements per worker. Each decode rate averages three prompts (code, SQL and prose) at medium effort, with 512 generated tokens per prompt. A separate cold run at low effort measured prompt processing and memory. Both workers retrieved a phrase from the middle of the prompt.

The [memory estimate](../bench/server.ts) adds the peak dirty footprint to resident mapped model files at measurement time. The two can peak at different times. For Glimmer the benchmark measures the worker alone. For Inkling it measures the server, including its prompt cache. Only llama.cpp reports Metal allocations separately.

Through the Responses bridge at medium effort, the M5 worker returned the phrase in 7 min 13 s. The follow-up reused 126,888 of 126,907 input tokens and started streaming text after 0.72 s.

Filter both reports by the shared benchmark note to compare these workers.

```sh
node bench/report.ts probe --note "greedy DFlash 15 Q4 KV"
node bench/report.ts full --note "greedy DFlash 15 Q4 KV"
```

## Glimmer attention

The [ExecuTorch MLX backend](https://github.com/pytorch/executorch/pull/27077) selects attention kernels based on the GPU, verification size, cache format and context length. A 15-token draft gives Glimmer 16 rows to verify. On the M5 Pro, that shape activated Helion kernels for both the BF16 windowed layers and the Q4 full-attention layers.

The Q4 kernels read compressed keys and values directly. The standard MLX attention path expands them to BF16 first. The amount of data to expand grows with context length.

After [building the M5 worker](../README.md#m5-worker), compare the two builds by running the same probe twice. The second command selects packaged Muse and disables Helion attention.

```sh
npm run probe -- --config best --mode decode --note worker-comparison
npm run probe -- --config best --mode decode --args="--no-helion-attention" --note worker-comparison
node bench/report.ts probe --note worker-comparison
```

Use `--mode fit` in a separate run for a cold cache. To compare seven proposals and an uncompressed cache, pass `--args="--dflash-n-draft 7 --kv-storage fp32"`. This export stores the uncompressed cache in BF16. Use `--args="--no-dflash"` to disable drafting.

## Sampling

The agent and benchmark read `/v1/models` to select [request defaults](../harness/llm.ts). Glimmer uses greedy decoding unless a client sends a positive temperature. Sampling defaults to `top_p=0.95` and `top_k=64`. Inkling uses temperature 1, `top_p=1`, `top_k=0` and `min_p=0`.

Reasoning effort is independent of temperature. Pass `--effort` to change it for a benchmark run. The smoke vision question and the fit probe always use low effort.

## Run options

Follow the [setup instructions](../README.md#run-the-benchmark) first. Managed smoke and full runs use port `8090`. Probes use `8091`. Select a free port with `--port`. The [smoke suite](../results/smoke.csv) checks vision separately before grading the `list-ops` JavaScript exercise.

```sh
npm run full -- --config glimmer --effort low --only bird --note sql-only
npm run full -- --config b-caveling-iq3s --only bird --note sql-only
node bench/report.ts full --note sql-only
npm run smoke -- --url http://127.0.0.1:8080 --label external
node bench/report.ts smoke
```

Use `--url` for an existing server on smoke or full runs. Only managed runs collect process memory. Use `--only` for a task set or `--tasks bird-329` for a single task. Partial runs also append to [the suite CSV](../results/). Tag them with `--note` and filter the report to compare identical task sets.

Transcripts and workspaces live under `runs/<name>/<suite>-<date>/`. To regrade a suite, `node bench/summarize.ts --suite full --regrade` needs the saved directories for every row in that CSV. It rewrites task results, summaries and the CSV. Omit `--regrade` to recompute summaries from saved verdicts.
