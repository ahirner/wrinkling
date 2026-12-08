#!/usr/bin/env bash
# Builds the stock-build inputs of scripts/validate-patch.sh in runs/baseline/: the KLD text corpus and
# the stock logits at -c 8192 and -c 2048 (candidate A, 2 chunks each).
# The corpus is text the model has not memorized: this repository's sources at fc5b2cc, the first 30,000
# bytes of llama.cpp's convert_hf_to_gguf.py at b13065, and the Aider JS exercise instructions
# (bench/data, from node bench/prepare.ts --only aider). Its sha256 is checked before use.
# Usage: scripts/kld-baseline.sh <llama.cpp-b13065-source-dir> <stock-llama.cpp-bin-dir>
set -euo pipefail
cd "$(dirname "$0")/.."
usage="usage: kld-baseline.sh <llama.cpp-b13065-source-dir> <stock-llama.cpp-bin-dir>"
SRC=${1:?$usage}
BIN=${2:?$usage}
out=runs/baseline
M=models/ISTA-DASLab__Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
CORPUS_COMMIT=fc5b2cc
CORPUS_FILES=(harness/agent.ts harness/sandbox.ts bench/run.ts bench/graders.ts bench/probe.ts bench/prepare.ts README.md)
CORPUS_SHA256=4ce8abb1ccb205b86daaef9316bc9acdd19d8541acf00095749a893876bba4af

[[ -f $SRC/convert_hf_to_gguf.py ]] || { echo "no convert_hf_to_gguf.py in $SRC" >&2; exit 2; }
[[ -x $BIN/llama-perplexity ]] || { echo "no llama-perplexity in $BIN" >&2; exit 2; }
[[ -f $M ]] || { echo "missing $M (scripts/download.sh core)" >&2; exit 2; }
[[ -d bench/data/aider-js/practice ]] || { echo "missing Aider exercises (node bench/prepare.ts --only aider)" >&2; exit 2; }

mkdir -p "$out"
{
  for f in "${CORPUS_FILES[@]}"; do git show "$CORPUS_COMMIT:$f"; done
  head -c 30000 "$SRC/convert_hf_to_gguf.py"
  for d in bench/data/aider-js/practice/*/; do cat "$d/.docs/instructions.md"; echo; done
} >"$out/kld-text.txt"
echo "$CORPUS_SHA256  $out/kld-text.txt" | shasum -a 256 -c -

for c in 8192 2048; do
  echo "== stock logits -c $c ($(date +%T))"
  "$BIN/llama-perplexity" -m "$M" -f "$out/kld-text.txt" -c "$c" --chunks 2 -fa on -ngl 99 \
    --kl-divergence-base "$out/kld-base-c$c.bin" >"$out/kld-base-c$c.log" 2>&1
  grep -E 'Final estimate' "$out/kld-base-c$c.log"
done
