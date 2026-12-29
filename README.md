# wrinkling

Run Muse Glimmer 1.5 or Inkling-2-Mini on Apple silicon through an OpenAI-compatible API. Both models support images, tool calls and 131,072 tokens of context. The `best` preset serves Glimmer.

| Model | Preset | Engine | Download | Agent effort | Runs | Score | Mean time |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B | [`best`](configs/best.args) or [`glimmer`](configs/glimmer.args) | Muse Inference ([M5 worker](#m5-worker)) | 17.95 GB | Medium | 3 | 34/36 | 24.1 min |
| Inkling-2-Mini (Caveling) | [`b-caveling-iq3s`](configs/b-caveling-iq3s.args) | llama.cpp | 12.68 GB | High | 1 | 32/36 | 47.3 min |

On a 48 GB M5 Pro, both models solved 11 of 12 chart questions and all 12 coding tasks. Glimmer solved 11 SQL tasks and Inkling solved 9. The Glimmer scores use Muse Inference RC6. [Compare effort levels, throughput and memory](docs/benchmarks.md).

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

The downloader checks the files in `models/` against [their SHA-256 hashes](scripts/models.sha256). The `best` and `glimmer` names share [one configuration](configs/glimmer.args). If you have Glimmer’s weights, run `scripts/serve.sh best` directly.

Set `PORT` to change the listening port. Extra arguments after the preset go to the engine. Logs go to `runs/<preset>/server.log`.

During Glimmer startup, the tokenizer can print `invalid perl operator: (?!` followed by `Creating PCRE2 regex`. This is the expected fallback for a pattern that RE2 cannot parse.

### M5 worker

Muse Inference runs Glimmer’s Metal INT4 vision model through [ExecuTorch’s MLX backend](https://docs.pytorch.org/executorch/stable/backends/mlx/mlx-overview.html). On an M5 Mac, build the local worker to use [Helion attention](https://github.com/pytorch/executorch/pull/27077), [fused GPU operations](https://github.com/meta-models/muse-inference/pull/146) and [buffer reuse](https://github.com/pytorch/executorch/pull/27202) with the same model file.

On M5 Pro, the [DFlash2 verification kernel](scripts/glimmer/m5_projection.metal) adapts [ExecuTorch’s 16-row INT8 approach](https://github.com/pytorch/executorch/pull/27211) to Glimmer’s packed INT4 weights. It preserves the exported model’s 256-value groups.

The build needs Apple’s command line tools, Git 2.49+, CMake 3.26+ and uv. It compiles MLX from source and uses the precompiled Metal shaders from the matching MLX wheel.

```sh
scripts/glimmer/build-m5.sh
scripts/serve.sh best
```

The launcher uses the local worker in `build/muse-m5/` when available. Look for `26 built-in cache kernel chains` at startup. To run packaged Muse with Helion attention disabled, use `scripts/serve.sh best --no-helion-attention`.

### Experimental Neural Engine presets

On macOS 27, Glimmer can split work between the GPU and Apple Neural Engine (ANE). Both presets use MLX for vision and DFlash2 drafting. They support one session, greedy decoding and 131,072 tokens shared by the prompt, images and reply.

| Preset | GPU | ANE | Download |
| --- | --- | --- | ---: |
| [`glimmer-tree`](configs/glimmer-tree.args) | Processes the prompt and verifies a tree of 15 draft tokens | Prepares draft keys and values during prompt processing and verification | 19.3 GB |
| [`glimmer-ane`](configs/glimmer-ane.args) | Processes the first 28 layers of a fresh prompt | Processes the remaining 24 prompt layers and verifies drafts through all 52 layers and the output head | 33 GB |

Install the Xcode 27 command line tools, Git 2.49+ and uv. The build checks that Core AI places each compiled model on the ANE.

```sh
preset=glimmer-tree
scripts/download.sh "$preset"
scripts/glimmer/build-ane.sh "$preset"
scripts/serve.sh "$preset"
```

Both presets share the same MLX weights. `glimmer-tree` builds a 580 MB FP16 projection from the assistant weights. For long prompts, the ANE prepares draft history while the GPU processes the next chunk. The GPU handles the newest rows. During decoding, the ANE starts after GPU layer 38 and takes its final input after layer 50.

On M5 Pro, the verifier reads each branch in token order so moving a token to a different slot leaves its attention result unchanged. If you already built `glimmer-tree`, rerun `scripts/glimmer/build-ane.sh glimmer-tree` to update MLX-VLM. The existing weights and projection still work.

`glimmer-tree` reuses the conversation history on follow-ups. When two prompts in the same session share their first 512 text tokens and each contains at least 640 tokens, the worker can reuse that prefix from a 36 MiB checkpoint. Set `--prefix-cache-entries 0` to disable the checkpoint.

For faster prompt processing on M5 Pro, run `GLIMMER_INT8_PREFILL=1 scripts/serve.sh glimmer-tree`. On chunks of at least 128 tokens, the GPU quantizes activations in groups of 256 and reads the existing MLX weights. This can change generated tokens. Vision encoding and draft verification keep their usual precision.

`glimmer-ane` also downloads [Luoke’s Core AI model](https://github.com/luokelabs/glimmer1.5-30b-ane) and builds a local copy for the larger context window. If memory pressure interrupts that build, rerun `scripts/glimmer/build-ane.sh glimmer-ane` to resume.

## Connect a client

Check readiness and get the model ID in a second terminal.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

Point your client at `http://127.0.0.1:8080/v1` and use the returned ID. For `/v1/chat/completions`, set `stream: true` for long prompts and `tool_choice: "auto"` when offering tools. Use `reasoning_effort` to change effort per request.

- **Glimmer** defaults to medium effort and greedy decoding (`temperature: 0`). The `best` and `glimmer` presets also accept `temperature: 1` for sampling. The `/v1/responses` endpoint accepts text, inline PNG or JPEG images and function tools. Send the full conversation with `store: false`. The server retains one session for reuse across turns.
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
note="local-$preset"
npm run smoke -- --config "$preset" --note "$note"
npm run full -- --config "$preset" --note "$note"
npm run probe -- --config "$preset" --note "$note"
node bench/report.ts full --note "$note"
node bench/report.ts probe --note "$note"
```

The smoke test checks vision and one JavaScript exercise. The full suite grades chart reading, SQL and JavaScript. The probe measures decode speed and retrieval near the context limit. See the [benchmark guide](docs/benchmarks.md) for scoring and run options, or the [Inkling experiments](docs/inkling.md) for alternative weights and the Metal 4 engine.
