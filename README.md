# wrinkling

Run Muse Glimmer 1.5 or Inkling-2-Mini on Apple silicon through an OpenAI-compatible API. Both models support images, tool calls and 131,072 tokens of context.

The `best` preset runs Glimmer on the GPU and Apple Neural Engine (ANE). On a 48 GB M5 Pro, it solved 34 of 36 tasks in each of [three benchmark runs](docs/benchmarks.md#glimmer). Median runtime was 18 min 39 s at 49.7 generated tokens/s.

## Start a server

From the repository root, use `uv` to install the Hugging Face CLI once. The downloader checks the model files against [pinned hashes](scripts/models.sha256).

```sh
uv venv .venv
uv pip install --python .venv/bin/python huggingface_hub
```

For `best`, use macOS 27, the Xcode 27 command line tools and Git 2.49 or later. Download the MLX model and its DFlash2 assistant, then build the ANE projection once.

```sh
scripts/download.sh best
scripts/glimmer/build-ane.sh best
scripts/serve.sh best
```

For subsequent launches, run `scripts/serve.sh best`. Set `PORT` to change the default port of 8080. Extra arguments after the preset go to the engine. Logs go to `runs/<preset>/server.log`.

### Presets

| Preset | Model | Inference | Download |
| --- | --- | --- | ---: |
| [`best`](configs/best.args) (`glimmer-tree`) | Muse Glimmer 1.5 30B | MLX verifies draft tokens on the GPU while the ANE prepares keys and values for the next draft | 19.3 GB |
| [`glimmer`](configs/glimmer.args) | Muse Glimmer 1.5 30B | ExecuTorch runs the Metal INT4 vision export | 17.95 GB |
| [`glimmer-ane`](configs/glimmer-ane.args) | Muse Glimmer 1.5 30B | The GPU processes the first 28 prompt layers. The ANE processes the remaining 24 and verifies drafts | 33 GB |
| [`b-caveling-iq3s`](configs/b-caveling-iq3s.args) | Inkling-2-Mini (Caveling) | llama.cpp runs IQ3_S weights and a DSpark drafter | 12.68 GB |

All Glimmer presets use Muse Inference for the API. The launcher manages its Python 3.13 environment through `uv`. The two ANE presets share the MLX weights and a separate Python 3.12 worker. The ExecuTorch export is a separate download.

To run the full Core AI model, use `glimmer-ane` in all three commands. The build extends the model to 131,072 tokens. If memory pressure interrupts the build, rerun it to resume.

For `glimmer` or `b-caveling-iq3s`, use only the download and serve commands. ExecuTorch requires macOS 26.2 or later. Inkling requires [llama-server](docs/inkling.md#server-build) on `PATH` or at the path in `LLAMA_SERVER`.

### Glimmer inference

The `best` worker checks a tree of 15 proposed tokens per step. It reuses conversation history across turns. Prompts of at least 640 tokens in the same session can also reuse a matching 512-token text prefix. Set `--prefix-cache-entries 0` to disable that checkpoint.

When MLX detects GPU neural accelerators, `best` uses a Metal kernel for tree attention. It also quantizes activations to INT8 for prompt chunks of at least 128 tokens. This can change the output. Use `GLIMMER_INT8_PREFILL=0 scripts/serve.sh best` for standard MLX prefill.

For the optional ExecuTorch build, run `scripts/glimmer/build-m5.sh` with the Apple command line tools, Git 2.49+, CMake 3.26+ and `uv`. Then run `scripts/serve.sh glimmer`. The launcher selects the local worker when available. Use `--no-helion-attention` to select the packaged worker and disable Helion attention.

During Glimmer startup, `invalid perl operator: (?!` followed by `Creating PCRE2 regex` means the tokenizer selected PCRE2 for a pattern RE2 cannot parse.

## Connect a client

Check readiness and get the model ID in a second terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

Point your client at `http://127.0.0.1:8080/v1` and use the returned ID. For `/v1/chat/completions`, set `stream: true` for long prompts and `tool_choice: "auto"` when offering tools. Set `reasoning_effort` per request.

- **Glimmer** defaults to medium effort and greedy decoding. The ANE workers require `temperature: 0`. Use `glimmer` for sampling. The `/v1/responses` endpoint accepts text, inline PNG or JPEG images and function tools. Send the full conversation with `store: false`. The server retains one session for reuse across turns.
- **Inkling** reuses the prompt cache across turns when you preserve `reasoning_content` on assistant messages. The server’s `--cache-ram` flag sets the host prompt cache size in MiB.

### Codex

Codex can use the Responses API directly. To route web search to an MCP tool, set `BRIDGE_CONFIG` to a bridge JSON file or place it at `runs/bridge.config.json`. Configure the listen address and MCP search tool in that file. The launcher supplies the upstream URL.

```sh
scripts/serve.sh best --search-proxy
```

This starts `codex-llama.cpp-bridge` through npm and requires Node.js 22+ and Bash 4.3+. Point Codex at the bridge’s listen address. Search queries go to the configured provider.

## Run the agent

The [code-mode agent](harness/) runs JavaScript in a fresh QuickJS context for each tool call. It can read and write files under the workspace you select with `-w`. Install the agent and benchmark dependencies with Node.js 24.2 or later.

```sh
npm ci
node harness/agent.ts -w configs "Read best.args and b-caveling-iq3s.args. What context size do both presets use?"
```

Use `-i` to attach an image, `-e` to choose effort and `--url` to select a server origin without the `/v1` suffix. The agent writes its answer to stdout, timings to stderr and transcripts to `runs/agent/`.

## Run the benchmark

After `npm ci`, prepare the [task data](bench/tasks/) once (about 2.3 GB). Each managed run starts and stops its own server. Stop other model servers first to free the GPU.

```sh
npm run prepare-bench
preset=best
note="local-$preset"
npm run smoke -- --config "$preset" --note "$note"
npm run full -- --config "$preset" --note "$note"
npm run probe -- --config "$preset" --note "$note"
node bench/report.ts full --note "$note"
node bench/report.ts probe --note "$note"
```

The smoke test checks vision and one JavaScript exercise. The full suite grades chart reading, SQL and JavaScript. The probe measures decode speed and retrieval near the context limit. See the [benchmark guide](docs/benchmarks.md) for scoring and run options, or the [Inkling experiments](docs/inkling.md) for alternative weights and the Metal 4 engine.
