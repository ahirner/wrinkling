#!/usr/bin/env bash
# Validates a patched llama.cpp build (Metal FA with indexed bias, PR #32808) against the stock baseline:
# backend op tests, KL divergence vs the stock logits (batched and single-token paths), op placement, speed.
# Needs runs/baseline/kld-base-c{8192,2048}.bin from the stock build (see README "Metal flash-attention patch").
# Usage: scripts/validate-patch.sh <patched-bin-dir> [out-dir]
set -uo pipefail
cd "$(dirname "$0")/.."
P=${1:?usage: validate-patch.sh <patched-bin-dir> [out-dir]}
out=${2:-runs/validate}
mkdir -p "$out"
M=models/ISTA-DASLab__Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
T=runs/baseline/kld-text.txt
step() { echo "== $1 ($(date +%T))"; }

step "test-backend-ops FLASH_ATTN_EXT"
"$P/test-backend-ops" -b MTL0 -o FLASH_ATTN_EXT >"$out/test-backend-ops.log" 2>&1; echo "exit=$?" >>"$out/test-backend-ops.log"
tail -3 "$out/test-backend-ops.log"

kld() { # name, extra args...
  local name=$1; shift
  step "KLD $name"
  "$P/llama-perplexity" -m "$M" -f "$T" --chunks 2 -fa on -ngl 99 --kl-divergence "$@" >"$out/kld-$name.log" 2>&1
  echo "exit=$?" >>"$out/kld-$name.log"
  grep -E 'Mean +KLD|Same top p|99.9% +KLD|Maximum KLD' "$out/kld-$name.log"
}
kld c8192-f16 -c 8192 --kl-divergence-base runs/baseline/kld-base-c8192.bin
kld c8192-q8 -c 8192 --kl-divergence-base runs/baseline/kld-base-c8192.bin -ctk q8_0 -ctv q8_0
kld c2048-ub1-f16 -c 2048 -b 2048 -ub 1 --kl-divergence-base runs/baseline/kld-base-c2048.bin

step "op placement (GGML_SCHED_DEBUG=2)"
GGML_SCHED_DEBUG=2 "$P/llama-bench" -m "$M" -fa 1 -ngl 99 -p 512 -n 0 -r 1 -ctk q8_0 -ctv q8_0 -v >"$out/sched.log" 2>&1
grep -oE 'splits = [0-9]+' "$out/sched.log" | sort | uniq -c
grep -E 'FLASH_ATTN_EXT|flash_attn' "$out/sched.log" | grep -oE '\[ *(CPU|MTL0) *\]|backend [A-Za-z0-9]+' | sort | uniq -c | head

for kv in q8_0 f16; do
  step "llama-bench KV $kv"
  "$P/llama-bench" -m "$M" -fa 1 -ngl 99 -p 512 -n 128 -d 0,32768,65536 -r 2 -ctk $kv -ctv $kv -v >"$out/bench-$kv.log" 2>&1
  grep -E '^\| inkling' "$out/bench-$kv.log"
  grep -E 'sched_reserve: +(MTL0|CPU) compute buffer size' "$out/bench-$kv.log" | sort | uniq -c
done
step done
