# wrinkling

Run Muse Glimmer 1.5 or Inkling-2-Mini on Apple silicon and compare them on the same 36 tasks. Both presets support images, tool calls and 131,072 tokens of context through an OpenAI-compatible API.

| Model | Preset | Engine | Download | Agent effort | Runs | Score | Mean time |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B | [`best`](configs/best.args) or [`glimmer`](configs/glimmer.args) | Muse Inference ([M5 worker](#m5-attention-kernels)) | 17.95 GB | Medium | 3 | 34/36 | 24.1 min |
| Inkling-2-Mini (Caveling) | [`b-caveling-iq3s`](configs/b-caveling-iq3s.args) | llama.cpp | 12.68 GB | High | 1 | 32/36 | 47.3 min |

On a 48 GB M5 Pro, both presets solved 11 of 12 chart questions and all 12 coding tasks. Glimmer solved 11 SQL tasks and Inkling solved 9. [Compare effort levels, throughput and memory](docs/benchmarks.md).

## Start a server

- **Glimmer** runs the Metal INT4 vision export on macOS 26.2 or later. The launcher uses [uv](https://docs.astral.sh/uv/) to install [Muse Inference](https://dev.meta.ai/docs/muse-glimmer/muse-inference) in its own Python 3.13 environment.
- **Inkling** runs the Caveling IQ3_S weights on `llama-server` with Metal support for indexed attention bias. Put the executable on `PATH` or set `LLAMA_SERVER` to its path. See the [build instructions](docs/inkling.md#server-build) for the benchmark version.

Both downloads use the Hugging Face CLI at `.venv/bin/hf`. For a fresh checkout, install it once with uv.

```sh
uv venv .venv
uv pip install --python .venv/bin/python huggingface_hub
```

Run Glimmer from the repository root. For Inkling, set `preset=b-caveling-iq3s`.

```sh
preset=best
scripts/download.sh "$preset"
scripts/serve.sh "$preset"
```

The downloader checks the files in `models/` against [their SHA-256 hashes](scripts/models.sha256). If you already have Glimmer’s weights, just run `scripts/serve.sh best`.

Set `PORT` to change the listening port. Extra arguments after the preset go to the engine. Logs go to `runs/<preset>/server.log`.

During Glimmer startup, the tokenizer can print `invalid perl operator: (?!` followed by `Creating PCRE2 regex`. This is the expected fallback for a pattern that RE2 cannot parse.

### M5 attention kernels

On an M5, M5 Pro or M5 Ultra, build the Glimmer worker once to enable [Helion attention](https://github.com/pytorch/executorch/pull/27077). The build uses Apple’s command line tools, Git 2.49+, CMake 3.26+ and uv. It reuses your model files.

```sh
scripts/glimmer/build-m5.sh
scripts/serve.sh best
```

Both Glimmer presets use 15 DFlash2 proposals and a four-bit cache for full attention. They use the worker in `build/muse-m5/` when present and the packaged worker otherwise. Look for `26 built-in cache kernel chains` at startup. To try the packaged worker after building, use `scripts/serve.sh best --no-helion-attention`.

## Connect a client

Check readiness and get the model ID in a second terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

Point your client at `http://127.0.0.1:8080/v1` and use the returned ID. For `/v1/chat/completions`, set `stream: true` for long prompts and `tool_choice: "auto"` when offering tools. Use `reasoning_effort` to change effort per request.

- **Glimmer** defaults to medium effort and greedy decoding (`temperature: 0`). Send `temperature: 1` for sampling. The `/v1/responses` endpoint accepts text, inline PNG or JPEG images and function tools. Send the full conversation with `store: false`. The server retains one session for reuse across turns.
- **Inkling** reuses the prompt cache across turns when you preserve `reasoning_content` on assistant messages. The server’s `--cache-ram` flag sets the host prompt cache size in MiB.

### Codex

Codex can use the Responses API. For web search through an MCP tool, append `--search-proxy` to the server command. This starts `codex-llama.cpp-bridge` through npm and requires Node.js and Bash 4.3 or later.

Set `BRIDGE_CONFIG` to your bridge JSON path or place the file at `runs/bridge.config.json`. The launcher supplies the upstream URL. Point Codex at the bridge’s listen address. Search queries go to the configured provider.

## Run the agent

The [code-mode agent](harness/) runs JavaScript in a fresh QuickJS context for each tool call. It can read and write files under the workspace you select with `-w`. Install the agent and benchmark dependencies with Node.js 24.2 or later.

```sh
npm ci
node harness/agent.ts -w configs "Read glimmer.args and b-caveling-iq3s.args. What context size do both presets use?"
```

Use `-i` to attach an image, `-e` to choose effort and `--url` to select a server origin without the `/v1` suffix. The agent writes its answer to stdout, timings to stderr and transcripts to `runs/agent/`.

## Run the benchmark

After `npm ci`, prepare the [task data](bench/tasks/) once (about 2.3 GB). Each managed run starts and stops its own server. Stop other model servers first to free the GPU.

```sh
npm run prepare-bench
preset=best  # or b-caveling-iq3s
npm run smoke -- --config "$preset"
npm run full -- --config "$preset"
npm run probe -- --config "$preset"
node bench/report.ts full
node bench/report.ts probe
```

The smoke test checks vision and one JavaScript exercise. The full suite grades chart reading, SQL and JavaScript. The probe measures decode speed and retrieval near the context limit. See the [benchmark guide](docs/benchmarks.md) for scoring and run options, or the [Inkling experiments](docs/inkling.md) for alternative weights and the Metal 4 engine.
