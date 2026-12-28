# Benchmark guide

The [full suite](../bench/tasks/) measures how long a local agent takes to solve 36 tasks. The results below come from a 48 GB Apple M5 Pro. Each task allows up to 25 turns. A timeout counts as a miss and costs the full time limit. Timing covers agent turns, including tool calls, from the first request through the final answer.

| Task set | Tasks | Limit per task | Grading |
| --- | ---: | ---: | --- |
| [ChartQA human questions](../bench/tasks/chartqa.json) | 12 | 3 min | Normalized text or a numeric answer within 5% of the reference |
| [BIRD mini-dev](../bench/tasks/bird.json) | 12 | 6 min | SQLite result rows as a set, or in sequence when order matters |
| [Aider Polyglot](../bench/tasks/aider.json) | 12 | 10 min | JavaScript exercises graded by Jest |

The [graders](../bench/graders.ts) run SQL queries and JavaScript tests under the macOS sandbox. SQL access is read-only. The JavaScript workspace excludes the reference solution.

## Results

[Full runs](../results/full.csv) use 131,072 tokens of context and one request at a time. The table groups runs by preset, settings and effort. Scores show the observed range. Times, generated tokens and decode rates are arithmetic means across runs.

The `best` runs use greedy decoding and the [M5 worker](../README.md#m5-attention-kernels) unless marked as packaged. The December 19 `glimmer` runs used packaged Muse Inference at temperature 1. Both names now load [the same preset](../configs/glimmer.args).

**Ranked time** adds 10 minutes per task below the highest score in the comparison. With a top score of 34, a 32/36 run incurs a 20-minute penalty. The [report](../bench/report.ts) ranks individual runs and recalculates the top score after filtering.

| Preset | Effort | Runs | Solved / 36 | Min | Ranked min | Generated | Tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `best` (packaged, 15 drafts, Q4 cache) | medium | 1 | 34 | 24.0 | 24.0 | 38.4K | 39.7 |
| `best` (M5, 15 drafts, Q4 cache) | medium | 3 | 34 | 24.1 | 24.1 | 37.0K | 37.1 |
| `glimmer` | low | 3 | 32–34 | 20.9 | 30.9 | 22.4K | 25.4 |
| `best` (M5, 7 drafts, BF16 cache) | medium | 1 | 34 | 33.0 | 33.0 | 39.7K | 27.9 |
| `best` (M5, 15 drafts, BF16 cache) | medium | 1 | 33 | 26.3 | 36.3 | 38.0K | 34.7 |
| `glimmer` | medium | 3 | 34 | 37.3 | 37.3 | 38.6K | 23.2 |
| `metal4-caveling-exact` | high | 1 | 32 | 30.6 | 50.6 | 81.8K | 51.1 |
| `metal4-caveling-ngram` | high | 1 | 31 | 26.9 | 56.9 | 67.5K | 51.0 |
| `metal4-caveling-calibrated` | high | 7 | 28–32 | 27.1 | 59.9 | 80.7K | 61.2 |
| `glimmer` | high | 1 | 34 | 62.2 | 62.2 | 68.4K | 21.7 |
| `b-caveling-iq3s` | high | 1 | 32 | 47.3 | 67.3 | 75.6K | 31.6 |
| `b-nodraft` | high | 1 | 30 | 50.7 | 90.7 | 83.9K | 32.8 |
| `a-nodraft` | high | 1 | 31 | 75.2 | 105.2 | 132.6K | 32.3 |
| `metal4-caveling` | high | 1 | 27 | 38.1 | 108.1 | 178.6K | 86.7 |
| `metal4-unsloth` | high | 1 | 25 | 58.9 | 148.9 | 252.2K | 78.3 |

**Glimmer** solved the same 34 tasks on both workers with 15 drafts and a Q4 cache. System load varied across the three M5 runs, which took 20.4–27.1 minutes. In consecutive runs under lighter load, packaged Muse decoded 39.7 tok/s and the M5 worker decoded 43.2 tok/s. The M5 worker also generated about 1,500 fewer tokens in that pair. The comparison with December 19 includes changes to sampling, draft size and cache precision.

With 15 drafts and a BF16 cache, Glimmer lost one SQL point for leaving a line break in a result that required a single line.

**Inkling on Metal 4** reached 32/36 in 26.9 minutes with `metal4-caveling-calibrated`. Its seven runs ranged from 19.9 to 32.3 minutes. The two fastest decoders in the table used greedy decoding and each repeated output until the token limit on four tasks. The [engine guide](inkling.md) covers the trade-offs between sampling, draft verification and weight precision.

### Grading edge cases

Both main presets missed two questions worth inspecting when interpreting the scores.

- On `chartqa-23`, Glimmer divided the smallest green bar (58) by the smallest blue bar (24) and returned about 2.42. The dataset expects 1.216666667.
- On `bird-0`, the stored percentage differed from the ratio of two counts by 3.3 × 10⁻¹⁶. Exact row comparison treated them as different answers.

## Long context

The [decode probe](../results/probe.csv) averages code, SQL and prose prompts at each depth, with up to 512 generated tokens per prompt. The fit probe inserts a phrase halfway through a prompt about 4,096 tokens shorter than the context window. Each preset retrieved the phrase at low effort from a cold cache.

| Preset | Decode tok/s at 0K | 32K | 96K | Fit tokens | Prefill tok/s | Fit time to prefill | Process estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `best` (M5 worker) | 31.2 | 29.5 | 19.6 | 126,732 | 295.2 | 7.2 min | 19.93 GiB |
| `best` (packaged) | 29.2 | 21.1 | 14.0 | 126,732 | 282.4 | 7.5 min | 19.94 GiB |
| `glimmer` (December 19) | 20.6 | 15.4 | 16.5 | 126,732 | 250.8 | 8.4 min | 23.52 GiB |
| `b-caveling-iq3s` | 27.5 | 23.9 | 18.9 | 126,608 | 275.3 | 7.7 min | 21.42 GiB |

With the same `best` settings, the M5 worker decoded about 7% faster than packaged Muse at 0K and 40% faster at both 32K and 96K.

The December 8 probe and smoke rows labeled `best` measured `b-caveling-iq3s`. Use the model-specific names when comparing runs across revisions.

The [memory estimate](../bench/server.ts) adds the peak dirty footprint to resident mapped model files at measurement time. The two can peak at different times. For Glimmer the benchmark measures the inference worker alone. For Inkling it measures the server process, including its prompt cache. Only llama.cpp reports Metal allocations separately.

Through the Responses bridge at medium effort, the M5 worker returned the phrase in 7 min 13 s. The follow-up reused 126,888 of 126,907 input tokens and started streaming text after 0.72 s.

## Sampling

The agent and benchmark read `/v1/models` to select [request defaults](../harness/llm.ts). Glimmer defaults to greedy decoding at temperature 0. For sampling, it uses `top_p=0.95` and `top_k=64`. Inkling uses temperature 1, `top_p=1`, `top_k=0` and `min_p=0`. Pass `--effort` to change reasoning effort. The smoke vision question and the fit probe always use low effort.

Glimmer’s DFlash2 drafter proposes several tokens per step. The M5 worker selects attention kernels based on the number of rows it verifies, cache format and context length. A 15-token draft gives it 16 rows to verify. Q4 compresses the full-attention layers’ keys and values. The windowed layers keep BF16.

To compare with seven proposals and an uncompressed cache, use Muse’s `fp32` storage option. This export keeps the uncompressed cache in BF16. Use `--args="--no-dflash"` for the undrafted baseline.

```sh
npm run probe -- --config best --mode decode --depths 0,32768 --args="--dflash-n-draft 7 --kv-storage fp32"
```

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
