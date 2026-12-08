#!/usr/bin/env bash
# Start llama-server with the args in configs/<name>.args (one flag or "flag value" per line, # comments ok).
# Usage: scripts/serve.sh <name> [extra llama-server args...]
# Env: LLAMA_SERVER (binary, default: llama-server on PATH), PORT (default 8080)
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: serve.sh <config-name> [extra args]}; shift
cfg=configs/$name.args
[[ -f $cfg ]] || { echo "no such config: $cfg" >&2; exit 1; }
args=()
while IFS= read -r line; do
  line=${line%%#*}; line=$(echo "$line" | xargs)   # strip comments + trim
  [[ -z $line ]] && continue
  read -r -a parts <<<"$line"; args+=("${parts[@]}")
done <"$cfg"
mkdir -p "runs/$name"
exec "${LLAMA_SERVER:-llama-server}" "${args[@]}" --port "${PORT:-8080}" "$@" 2>&1 | tee "runs/$name/server.log"
