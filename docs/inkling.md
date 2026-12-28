# Inkling experiments

The [main guide](../README.md) covers serving and the [benchmark guide](benchmarks.md) compares task scores. The experiments below isolate the effects of engine, quantization and drafting on Inkling-2-Mini. Run commands from the repository root.

## Server build

The `b-caveling-iq3s` preset uses Caveling GSQ-RCO `IQ3_S` weights, a BF16 vision projector, a `Q8_0` DSpark drafter and a `q8_0` KV cache. The benchmark build uses [llama.cpp b13065](https://github.com/ggml-org/llama.cpp/tree/b13065) plus the [indexed-bias Metal patch](../patches/llama-cpp-pr32808-metal-indexed-bias-fa.patch) from [PR #32808](https://github.com/ggml-org/llama.cpp/pull/32808).

To reproduce the build, use CMake and Apple’s command line tools. A server that already supports indexed attention bias on Metal can run the preset directly.

```sh
git clone --depth 1 --branch b13065 https://github.com/ggml-org/llama.cpp.git build/llama.cpp
patch -d build/llama.cpp -p1 < patches/llama-cpp-pr32808-metal-indexed-bias-fa.patch
cmake -S build/llama.cpp -B build/llama -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_OPENSSL=OFF
cmake --build build/llama --target llama-server --parallel 6
export LLAMA_SERVER="$PWD/build/llama/bin/llama-server"
```

On DASLab `IQ3_S` at 32K context, stock b13065 placed global attention on the CPU. The patch kept it on Metal and reduced graph splits from 98 to 2. With `f16` KV, decode rose from 3.95 to 29.2 tok/s. With `q8_0` KV, the patched build reached 30.1 tok/s at 32K and 27.8 at 64K.

For numerical comparisons, [`scripts/kld-baseline.sh`](../scripts/kld-baseline.sh) takes the b13065 source directory and a stock binary directory. It uses the `core` download and prepared Aider exercises to build a fixed corpus and record stock logits. [`scripts/validate-patch.sh`](../scripts/validate-patch.sh) takes the patched binary directory. Build `llama-perplexity` for both versions, plus `llama-bench` and `test-backend-ops` for the patched version. The default mean KL divergence limit is 0.01.

## Weight selection

`scripts/download.sh core` fetches all three targets and their auxiliary weights. The [probe results](../results/probe.csv) below average code, SQL and prose at short context with high effort. Memory covers Metal allocations at 128K context.

| Weights | DSpark preset | Undrafted preset | Tok/s with DSpark | Tok/s undrafted | Metal with DSpark |
| --- | --- | --- | ---: | ---: | ---: |
| DASLab IQ3_S | `a-daslab-iq3s` | `a-nodraft` | 30.9 | 37.3 | 15.5 GiB |
| Caveling IQ3_S | `b-caveling-iq3s` | `b-nodraft` | 30.4 | 36.1 | 15.7 GiB |
| Caveling NVFP4 | `c-caveling-nvfp4` | `c-nodraft` | 29.6 | 30.5 | 22.3 GiB |

Caveling IQ3_S generated 37% fewer tokens than DASLab without drafting on the full suite. Decode rates were close at 32.8 and 32.3 tok/s. With DSpark, Caveling accepted 59% of proposed tokens and decoded at 31.6 tok/s. One full run per setting leaves the effect on total time uncertain.

Use the undrafted presets for a baseline. With a drafter still loaded, b13065 can keep DSpark active even after `--spec-type none`. Keep `--spec-draft-p-min` at zero because this drafter lacks a confidence head. The `fallback-drafters` download supplies alternative drafter layouts. The `small` download supplies smaller Caveling quantizations.

## Metal 4

The [Metal 4 submodule](../engines/inkling-metal4) runs a separate server. Its weight conversion needs `llama-quantize` on `PATH`, Node.js and the `core` and `metal4` downloads. Build the engine with Apple clang and the Metal 4 SDK.

```sh
git submodule update --init engines/inkling-metal4
make -C engines/inkling-metal4
scripts/download.sh core
scripts/download.sh metal4
target=models/caveman-so__caveling-2-mini-GGUF/Caveling-2-Mini-NVFP4.gguf
scripts/metal4-weights.sh models/metal4/caveling "$target"
scripts/serve.sh metal4-caveling-calibrated
```

The converter repacks the final four expert layers as NVFP4 and quantizes the loop controllers. The default recipe uses `Q4_0` for attention, controllers and the output head. Set `PYTHON` to select a server interpreter other than `.venv/bin/python`.

- `metal4-caveling-exact` routes each verification row to its eight experts. On three recorded SQL tasks, exact routing agreed with the reference model’s top prediction 96.53% of the time. Restricting draft rows to two experts plus those loaded by other rows gave 91.98%.
- `metal4-caveling-calibrated` uses measured verification costs and acceptance rates to choose between DSpark and n-gram proposals. `metal4-caveling-ngram` uses n-grams alone.
- `metal4-caveling-q8` raises the precision of attention projections and loop controllers. `metal4-caveling-q8-head` also raises output head precision. Build the corresponding weights with the same `target` as above.

```sh
ATTN_TYPE=q8_0 LOOP_TYPE=q8_0 scripts/metal4-weights.sh models/metal4/caveling-attnq8-loopq8 "$target"
ATTN_TYPE=q8_0 LOOP_TYPE=q8_0 OUTPUT_TYPE=q8_0 scripts/metal4-weights.sh models/metal4/caveling-attnq8-loopq8-outq8 "$target"
```

For `metal4-unsloth`, run `scripts/metal4-weights.sh models/metal4/unsloth models/unsloth__Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q8_K_XL.gguf`.

## Token replay

[Replay](../bench/replay.ts) feeds each scorer the same recorded conversation and compares its top prediction at every model-generated token. The reference is Caveling NVFP4 in llama.cpp. Image tasks are skipped. The llama.cpp scorers also report mean log-likelihood loss relative to the reference.

Set `RUN` to a saved Inkling full-run directory. Building the scorer requires a llama.cpp installation with headers and libraries under the same prefix as `llama-server`. The Metal 4 submodule supplies the text tokenizer and chat template.

```sh
scripts/build-llama-score.sh
node bench/replay.ts --run "$RUN" --tasks bird-188,bird-194,bird-329,aider-transpose,aider-forth \
  --ref models/caveman-so__caveling-2-mini-GGUF/Caveling-2-Mini-NVFP4.gguf \
  --llama iq3=models/caveman-so__caveling-2-mini-GSQ-RCO-GGUF/Caveling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --metal4 exact=metal4-caveling-exact --metal4 q8=metal4-caveling-q8
```

Across 29.3K tokens generated by `b-caveling-iq3s` on those five tasks, the Metal 4 engine’s top prediction agreed with the reference 96.34% of the time for the default recipe, 98.28% for the Q8 attention and loop variant, and 98.45% with the Q8 output head. At 9.4K context, raising attention and controller precision increased four-row verification time from 54.8 to 64.7 ms.
