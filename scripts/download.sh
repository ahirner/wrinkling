#!/usr/bin/env bash
# Downloads model files at pinned revisions into models/<org>__<repo>/ with the project's hf CLI and
# checks them against scripts/models.sha256.
# Usage: scripts/download.sh [best|glimmer|glimmer-tree|glimmer-ane|b-caveling-iq3s|core|metal4|fallback-drafters|small]
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf
DASLAB="ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF f0da1097633dd7c2f5733e4077cff861be122245"
CAVELING_RCO="caveman-so/caveling-2-mini-GSQ-RCO-GGUF d1621548225e7fd32680500ac15d0c9b153a2658"
CAVELING="caveman-so/caveling-2-mini-GGUF 8486ba807cf223bd3fd4db19f2507da71d41bb6f"
UNSLOTH="unsloth/Inkling-2-Mini-GGUF 8078d149286eec7193795413b9e0643da6d11fa1"
GLIMMER="meta-models/Muse-Glimmer-1.5-30B-ExecuTorch e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9"

files=()
dl() { # "repo revision", files...
  local repo rev
  read -r repo rev <<<"$1"
  shift
  local dir="models/${repo//\//__}"
  echo ">> $repo@${rev:0:7}: $*"
  if (( $# )); then
    "$HF" download "$repo" "$@" --revision "$rev" --local-dir "$dir"
    for f in "$@"; do files+=("$dir/$f"); done
  else
    "$HF" download "$repo" --revision "$rev" --local-dir "$dir" --max-workers 2
    while read -r f; do files+=("$f"); done < <(awk -v d="$dir/" 'index($2, d) == 1 {print $2}' scripts/models.sha256)
  fi
}

preset=${1:-best}
case $preset in
  glimmer)
    dl "$GLIMMER" metal-int4-text-vision/model.pte metal-int4-text-vision/pos_embed.bin
    ;;
  best|glimmer-tree|glimmer-ane)
    if [[ $preset == glimmer-ane ]]; then
      dl "luokelabs/Muse-Glimmer-1.5-30B-CoreAI-ANE b28b9811a26a09326ab0c327ef765feda71894b5"
    fi
    dl "Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX 8eda84afe2a68aeae0ae86eb9de95b2ad214fae2"
    dl "Avifenesh/Muse-Glimmer-1.5-30B-INT4-assistant-MLX e465e84f6547b61474479044ff1663f606a4d18b"
    ;;
  b-caveling-iq3s)
    dl "$DASLAB" mmproj-Inkling-2-Mini-BF16.gguf
    dl "$CAVELING_RCO" Caveling-2-Mini-GSQ-RCO-IQ3_S.gguf dspark-Caveling-2-Mini-Q8_0.gguf
    ;;
  core) # all three bench candidates
    dl "$DASLAB" Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf mmproj-Inkling-2-Mini-BF16.gguf dspark-Inkling-2-Mini-Q8_0.gguf
    dl "$CAVELING_RCO" Caveling-2-Mini-GSQ-RCO-IQ3_S.gguf dspark-Caveling-2-Mini-Q8_0.gguf
    dl "$CAVELING" Caveling-2-Mini-NVFP4.gguf
    ;;
  metal4) # inkling-metal4's inputs (~24 GB): its drafter format is Unsloth's older one (_Old); Caveling NVFP4 comes with core
    dl "$UNSLOTH" Inkling-2-Mini-UD-Q8_K_XL.gguf dspark-Inkling-2-Mini-Q8_0_Old.gguf mmproj-F16.gguf
    ;;
  fallback-drafters)
    dl "$DASLAB" dspark-Inkling-2-Mini-BF16.gguf
    dl "$UNSLOTH" dspark-Inkling-2-Mini-Q8_0.gguf
    ;;
  small)
    dl "$CAVELING_RCO" Caveling-2-Mini-GSQ-RCO-IQ3_XXS.gguf Caveling-2-Mini-GSQ-RCO-Q2_K_XL.gguf
    ;;
  *) echo "unknown set: $1" >&2; exit 1 ;;
esac

echo ">> sha256"
for f in "${files[@]}"; do
  line=$(awk -v f="$f" '$2 == f' scripts/models.sha256)
  [[ -n $line ]] || { echo "no pinned sha256 for $f" >&2; exit 1; }
  echo "$line"
done | shasum -a 256 -c -
