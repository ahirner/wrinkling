#!/usr/bin/env bash
# Download model files into models/<org>__<repo>/ using the project's hf CLI.
# Usage: scripts/download.sh [best|core|fallback-drafters|small]   (default: best, the files configs/best.args needs, ~12.7 GB)
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf
dl() { # repo, include patterns...
  local repo=$1; shift
  local dir="models/${repo//\//__}"
  local args=()
  for p in "$@"; do args+=(--include "$p"); done
  echo ">> $repo: $*"
  "$HF" download "$repo" "${args[@]}" --local-dir "$dir"
}
case "${1:-best}" in
  best)
    dl ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF "mmproj-*BF16.gguf"
    dl caveman-so/caveling-2-mini-GSQ-RCO-GGUF "*IQ3_S.gguf" "dspark-*Q8_0.gguf"
    ;;
  core) # all three bench candidates
    dl ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF "*IQ3_S.gguf" "mmproj-*BF16.gguf" "dspark-*Q8_0.gguf"
    dl caveman-so/caveling-2-mini-GSQ-RCO-GGUF "*IQ3_S.gguf" "dspark-*Q8_0.gguf"
    dl caveman-so/caveling-2-mini-GGUF "*NVFP4.gguf"
    ;;
  fallback-drafters)
    dl ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF "dspark-*BF16.gguf"
    dl unsloth/Inkling-2-Mini-GGUF "Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file"
    f=models/unsloth__Inkling-2-Mini-GGUF/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file
    [[ -f $f ]] && mv "$f" "${f%_file}"
    ;;
  small)
    dl caveman-so/caveling-2-mini-GSQ-RCO-GGUF "*IQ3_XXS.gguf" "*Q2_K_XL.gguf"
    ;;
  *) echo "unknown set: $1" >&2; exit 1 ;;
esac
