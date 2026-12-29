# Benchmark guide

The [full suite](../bench/tasks/) measures how long a local agent takes to solve 36 tasks. The results below come from a 48 GB Apple M5 Pro. Each task allows up to 25 turns. A timeout counts as a miss and costs the full time limit. Timing covers agent turns, including tool calls, from the first request through the final answer.

| Task set | Tasks | Limit per task | Grading |
| --- | ---: | ---: | --- |
| [ChartQA human questions](../bench/tasks/chartqa.json) | 12 | 3 min | Normalized text or a numeric answer within 5% of the reference |
| [BIRD mini-dev](../bench/tasks/bird.json) | 12 | 6 min | SQLite result rows as a set, or in sequence when order matters |
| [Aider Polyglot](../bench/tasks/aider.json) | 12 | 10 min | JavaScript exercises graded by Jest |

The [graders](../bench/graders.ts) run SQL queries and JavaScript tests under the macOS sandbox. SQL access is read-only. The JavaScript workspace excludes the reference solution.

## Results

[Full runs](../results/full.csv) use 131,072 tokens of context and one request at a time. Total time includes prompt processing, generation and tool calls. Prefill counts only uncached input tokens. Decode counts generated tokens. Each rate divides the token count by the time spent in that phase across the full run.

### Glimmer

The [`best` preset](../configs/glimmer-tree.args) uses MLX to verify 15 DFlash2 proposals on the GPU. The Neural Engine prepares draft keys and values in parallel. The comparison uses medium effort, greedy decoding and three runs per worker.

| Worker | Solved | Median time | Time range | Median prefill (tok/s) | Median decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX tree, grouped INT8 prefill | 34/36 | 18m 39s | 17m 14s–19m 31s | 365.8 | 49.7 |
| ExecuTorch, Helion attention, Q4 cache (Muse RC6) | 34/36 | 24m 40s | 20m 22s–27m 07s | 322.7 | 35.8 |

All three tree runs finished ahead of the fastest ExecuTorch run. Comparing the fastest runs, the tree worker took 15.4% less time and decoded 54.2 tokens/s versus 43.2. The 12 coding tasks took 7m 02s versus 9m 17s. Background load varied across runs.

Filter the [full results](../results/full.csv) by benchmark note to identify the runs for each worker.

```sh
node bench/report.ts full --note "512-token checkpoint"
node bench/report.ts full --note "Helion greedy DFlash 15 Q4 KV"
```

Both workers solved the same 11 chart questions, 11 SQL tasks and 12 JavaScript exercises. The two misses were consistent.

- On `chartqa-23`, Glimmer divided the smallest green bar (58) by the smallest blue bar (24) and returned about 2.42. The dataset expects 1.216666667.
- On `bird-0`, the stored percentage differed from the ratio of two counts by 3.3 × 10⁻¹⁶. Exact row comparison treated them as different answers.

### Inkling

Times, generated tokens and decode rates are arithmetic means across runs. **Ranked time** adds 10 minutes per task below the highest score in the comparison. With a top score of 34, a 32/36 run incurs a 20-minute penalty. The [report](../bench/report.ts) recalculates the top score after filtering.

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

## Long context

The [cold fit probe](../results/probe.csv) places a phrase in the middle of a long prompt and asks the model to retrieve it. All three configurations retrieved the phrase at low effort. The prompt leaves room for the reply within the 131,072-token context.

| Worker | Input tokens | Prefill (tok/s) | Prefill time | Process estimate |
| --- | ---: | ---: | ---: | ---: |
| Glimmer, MLX tree, grouped INT8 prefill | 126,732 | 281.5 | 7.5 min | 19.49 GiB |
| Glimmer, ExecuTorch, Helion attention, Q4 cache (Muse RC6) | 126,732 | 295.2 | 7.2 min | 19.93 GiB |
| Inkling, `b-caveling-iq3s` | 126,608 | 275.3 | 7.7 min | 21.42 GiB |

The [memory estimate](../bench/server.ts) adds the peak dirty footprint to resident mapped files at measurement time. The two can peak at different times. For Glimmer the benchmark measures the worker alone. For Inkling it measures the server, including its prompt cache.

Use `--mode fit` for a cold cache. The decode probe measures generation on code, SQL and prose prompts at 0K, 32K and 96K tokens. Run each preset separately after [setup](../README.md#start-a-server).

```sh
npm run probe -- --config best --mode fit --note context
npm run probe -- --config best --mode decode --note context
node bench/report.ts probe --note context
```

To compare ExecuTorch workers, use `--config glimmer` after [building the local worker](../README.md#glimmer-inference). Add `--args="--no-helion-attention"` to select the packaged worker and disable Helion attention.

## Sampling

The agent and benchmark read `/v1/models` to select [request defaults](../harness/llm.ts). Glimmer uses medium effort and greedy decoding. The ANE presets require temperature 0. The `glimmer` preset also supports sampling with `top_p=0.95` and `top_k=64`. Inkling uses high effort, temperature 1, `top_p=1`, `top_k=0` and `min_p=0`.

Pass `--effort` to change reasoning effort independently of temperature. The smoke vision question and the fit probe always use low effort.

## Run options

Follow the [setup instructions](../README.md#run-the-benchmark) first. Managed smoke and full runs use port `8090`. Probes use `8091`. Select a free port with `--port`. The [smoke suite](../results/smoke.csv) checks vision separately before grading the `list-ops` JavaScript exercise.

```sh
npm run full -- --config best --effort low --only bird --note sql-only
npm run full -- --config b-caveling-iq3s --only bird --note sql-only
node bench/report.ts full --note sql-only
npm run smoke -- --url http://127.0.0.1:8080 --label external
node bench/report.ts smoke
```

Use `--url` for an existing server on smoke or full runs. Only managed runs collect process memory. Use `--only` for a task set or `--tasks bird-329` for a single task. Partial runs also append to [the suite CSV](../results/). Tag them with `--note` and filter the report to compare identical task sets.

Transcripts and workspaces live under `runs/<name>/<suite>-<date>/`. To regrade a suite, `node bench/summarize.ts --suite full --regrade` needs the saved directories for every row in that CSV. It rewrites task results, summaries and the CSV. Omit `--regrade` to recompute summaries from saved verdicts.
