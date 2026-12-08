#!/usr/bin/env bash
# Validates a patched llama.cpp build (Metal FA with indexed bias, PR #32808) against the stock baseline:
# backend op tests, KL divergence vs the stock logits (batched and single-token paths), op placement, speed.
# Needs runs/baseline/kld-text.txt and kld-base-c{8192,2048}.bin from the stock build (scripts/kld-baseline.sh).
# Exits non-zero if a step fails or a mean KLD exceeds MAX_MEAN_KLD (default 0.01; the patch measured 0.0016-0.0055).
# Usage: scripts/validate-patch.sh <patched-bin-dir> [out-dir]
set -uo pipefail
cd "$(dirname "$0")/.."
P=${1:?usage: validate-patch.sh <patched-bin-dir> [out-dir]}
out=${2:-runs/validate}
MAX_MEAN_KLD=${MAX_MEAN_KLD:-0.01}
M=models/ISTA-DASLab__Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
T=runs/baseline/kld-text.txt

for f in "$M" "$T" runs/baseline/kld-base-c8192.bin runs/baseline/kld-base-c2048.bin; do
  [[ -f $f ]] || { echo "missing $f (see scripts/kld-baseline.sh)" >&2; exit 2; }
done
for b in test-backend-ops llama-perplexity llama-bench; do
  [[ -x $P/$b ]] || { echo "missing $P/$b" >&2; exit 2; }
done
mkdir -p "$out"

failed=()
# step <name> <log> <command...>: runs the command with its output in <log> and records a failure.
step() {
  local name=$1 log=$2
  shift 2
  echo "== $name ($(date +%T))"
  "$@" >"$log" 2>&1
  local code=$?
  if ((code != 0)); then
    echo "FAILED: $name (exit $code, see $log)"
    failed+=("$name")
    return 1
  fi
}

step "test-backend-ops FLASH_ATTN_EXT" "$out/test-backend-ops.log" "$P/test-backend-ops" -b MTL0 -o FLASH_ATTN_EXT
tail -3 "$out/test-backend-ops.log"

kld() { # name, extra args...
  local name=$1 log=$out/kld-$1.log
  shift
  step "KLD $name" "$log" "$P/llama-perplexity" -m "$M" -f "$T" --chunks 2 -fa on -ngl 99 --kl-divergence "$@" || return
  grep -E 'Mean +KLD|Same top p|99.9% +KLD|Maximum KLD' "$log"
  local mean
  mean=$(awk '/Mean +KLD/ { print $3; exit }' "$log")
  if [[ -z $mean ]] || awk -v m="$mean" -v max="$MAX_MEAN_KLD" 'BEGIN { exit !(m > max) }'; then
    echo "FAILED: KLD $name mean ${mean:-missing} > $MAX_MEAN_KLD"
    failed+=("KLD $name bound")
  fi
}
kld c8192-f16 -c 8192 --kl-divergence-base runs/baseline/kld-base-c8192.bin
kld c8192-q8 -c 8192 --kl-divergence-base runs/baseline/kld-base-c8192.bin -ctk q8_0 -ctv q8_0
kld c2048-ub1-f16 -c 2048 -b 2048 -ub 1 --kl-divergence-base runs/baseline/kld-base-c2048.bin

if step "op placement (GGML_SCHED_DEBUG=2)" "$out/sched.log" env GGML_SCHED_DEBUG=2 "$P/llama-bench" -m "$M" -fa 1 -ngl 99 -p 512 -n 0 -r 1 -ctk q8_0 -ctv q8_0 -v; then
  grep -oE 'splits = [0-9]+' "$out/sched.log" | sort | uniq -c
  grep -E 'FLASH_ATTN_EXT|flash_attn' "$out/sched.log" | grep -oE '\[ *(CPU|MTL0) *\]|backend [A-Za-z0-9]+' | sort | uniq -c | head
fi

for kv in q8_0 f16; do
  step "llama-bench KV $kv" "$out/bench-$kv.log" "$P/llama-bench" -m "$M" -fa 1 -ngl 99 -p 512 -n 128 -d 0,32768,65536 -r 2 -ctk $kv -ctv $kv -v || continue
  grep -E '^\| inkling' "$out/bench-$kv.log"
  grep -E 'sched_reserve: +(MTL0|CPU) compute buffer size' "$out/bench-$kv.log" | sort | uniq -c
done

if ((${#failed[@]})); then
  echo "== ${#failed[@]} failed: ${failed[*]}"
  exit 1
fi
echo "== all steps passed"
