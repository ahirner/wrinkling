# Benchmark guide

The [full suite](../bench/tasks/) measures how long a local agent takes to solve 36 tasks. The results below come from a 48 GB Apple M5 Pro. Each task allows up to 25 turns. A timeout counts as a miss and costs the full time limit. Timing covers agent turns, including tool calls, from the first request through the final answer.

| Task set | Tasks | Limit per task | Grading |
| --- | ---: | ---: | --- |
| [ChartQA human questions](../bench/tasks/chartqa.json) | 12 | 3 min | Normalized text or a numeric answer within 5% of the reference |
| [BIRD mini-dev](../bench/tasks/bird.json) | 12 | 6 min | SQLite result rows as a set, or in sequence when order matters |
| [Aider Polyglot](../bench/tasks/aider.json) | 12 | 10 min | JavaScript exercises graded by Jest |

The [graders](../bench/graders.ts) run SQL queries and JavaScript tests under the macOS sandbox. SQL access is read-only. The JavaScript workspace excludes the reference solution.

## Results

[Full runs](../results/full.csv) use 131,072 tokens of context and one request at a time. The table groups runs by preset and effort. Scores show the observed range. Times, generated tokens and decode rates are arithmetic means across runs.

**Ranked time** adds 10 minutes per task below the highest score in the comparison. With a top score of 34, a 32/36 run incurs a 20-minute penalty. The [report](../bench/report.ts) ranks individual runs and recalculates the top score after filtering.

| Preset | Effort | Runs | Solved / 36 | Min | Ranked min | Generated | Tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `glimmer` | low | 3 | 32–34 | 20.9 | 30.9 | 22.4K | 25.4 |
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

**Glimmer at medium effort** solved the same 34 tasks three times. High matched that score in 62.2 minutes. Low had the shortest average ranked time, with scores varying only on SQL. At medium effort, Glimmer generated about half as many tokens as Inkling on `b-caveling-iq3s`. That explains how it finished sooner despite a lower decode rate.

**Inkling on Metal 4** reached 32/36 in 26.9 minutes with `metal4-caveling-calibrated`. Its seven runs ranged from 19.9 to 32.3 minutes. The two fastest decoders in the table used greedy decoding and each repeated output until the token limit on four tasks. The [engine guide](inkling.md) covers the trade-offs between sampling, draft verification and weight precision.

### Grading edge cases

Both main presets missed two questions worth inspecting when interpreting the scores.

- On `chartqa-23`, Glimmer divided the smallest green bar (58) by the smallest blue bar (24) and returned 2.42. The dataset expects 1.216666667.
- On `bird-0`, the stored percentage differed from the ratio of two counts by 3.3 × 10⁻¹⁶. Exact row comparison treated them as different answers.

## Long context

The [decode probe](../results/probe.csv) averages code, SQL and prose prompts at each depth. The fit probe inserts a phrase halfway through a prompt about 4,096 tokens shorter than the context window. Both presets retrieved the phrase at low effort from a cold cache.

| Preset | Decode tok/s at 0K | 32K | 96K | Fit tokens | Prefill tok/s | Fit time to prefill | Process estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `glimmer` | 20.6 | 15.4 | 16.5 | 126,732 | 250.8 | 8.4 min | 23.52 GiB |
| `b-caveling-iq3s` | 27.5 | 23.9 | 18.9 | 126,608 | 275.3 | 7.7 min | 21.42 GiB |

The December 8 probe and smoke rows labeled `best` measured `b-caveling-iq3s`. Use the model-specific names when comparing runs across revisions.

The [memory estimate](../bench/server.ts) adds the peak dirty footprint to resident mapped model files at measurement time. The two can peak at different times. For Glimmer the benchmark measures the inference worker alone. For Inkling it measures the server process, including its prompt cache. Across full runs the estimates reached 21.25 GiB for Glimmer and 26.02 GiB for Inkling. Only llama.cpp reports Metal allocations separately.

Glimmer streams progress during long prefills. On the same retrieval prompt through the Responses bridge at medium effort, Glimmer returned the phrase in 9 min 5 s. The next turn reused 126,927 of 126,947 tokens and streamed its first reasoning text after 0.96 s.

## Sampling

The agent and benchmark read `/v1/models` to select [request defaults](../harness/llm.ts). Glimmer defaults to greedy decoding at temperature 0. The Glimmer runs above used temperature 1, `top_p=0.95` and `top_k=64`. Inkling uses temperature 1, `top_p=1`, `top_k=0` and `min_p=0`. Pass `--effort` to change reasoning effort. The smoke vision question and the fit probe always use low effort.

Glimmer’s embedded DFlash2 drafter reached its highest short-context rate with seven proposals. Each setting used two passes over the three decode prompts at medium effort, with 512 generated tokens per sample.

| Proposals | Off | 3 | 7 | 11 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean tok/s | 9.8 | 16.0 | 20.6 | 16.0 | 18.8 |

To repeat a setting, append an engine flag with `--args`. Use `--args="--no-dflash"` for the undrafted baseline.

```sh
npm run probe -- --config glimmer --mode decode --depths 0,0 --args="--dflash-n-draft 3"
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
