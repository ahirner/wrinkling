#!/usr/bin/env bash
# Builds inkling-metal4 weights for one Inkling-2-Mini GGUF (either layout): first gguf-retype.ts brings
# all experts to NVFP4 with per-expert scales and the loop controllers to Q4_0 (current llama-quantize
# leaves both alone), then the engine's own recipe quantizes the rest and the drafter.
# Usage: scripts/metal4-weights.sh <out-dir> <target.gguf>
# Env: ATTN_TYPE, LOOP_TYPE, OUTPUT_TYPE (q4_0 or q8_0, default q4_0) for attention, loop controllers and output head
#   writes <out-dir>/inkling-surg-<attn type>-out<output type>.gguf (default inkling-surg-q4_0-outq4_0.gguf) and <out-dir>/dspark-surg-q4.gguf
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?usage: metal4-weights.sh <out-dir> <target.gguf>}
target=${2:?usage: metal4-weights.sh <out-dir> <target.gguf>}
dspark=models/unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0_Old.gguf  # scripts/download.sh metal4

mkdir -p "$out"
node scripts/gguf-retype.ts "$target" "$out/prepass.gguf" \
  --to 'nvfp4=blk\.\d+\.ffn_(gate_up|down)_exps\.weight' \
  --to "${LOOP_TYPE:-q4_0}=blk\.\d+\.loop_\w+_(down|gain|forget)\.weight"
OUT_DIR="$out" engines/inkling-metal4/scripts/quantize_models.sh "$out/prepass.gguf" "$dspark"
rm "$out/prepass.gguf"
