#!/usr/bin/env bash
# Start the server for configs/<name>.args (one flag or "flag value" per line, # comments ok).
# `--engine inkling-metal4` or `--engine vllm-mlx` in the config selects that server.
# Usage: scripts/serve.sh <name> [extra server args...]
# Env: LLAMA_SERVER, PYTHON (default .venv/bin/python), PORT (default 8080)
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: serve.sh <config-name> [extra args]}; shift
cfg=configs/$name.args
[[ -f $cfg ]] || { echo "no such config: $cfg" >&2; exit 1; }
args=()
engine=llama.cpp
while IFS= read -r line; do
  line=${line%%#*}; line=$(echo "$line" | xargs)   # strip comments + trim
  [[ -z $line ]] && continue
  read -r -a parts <<<"$line"
  if [[ ${parts[0]} == --engine ]]; then engine=${parts[1]}; continue; fi
  args+=("${parts[@]}")
done <"$cfg"
case $engine in
  llama.cpp) cmd=("${LLAMA_SERVER:-llama-server}") ;;
  inkling-metal4) cmd=("${PYTHON:-.venv/bin/python}" engines/inkling-metal4/scripts/metal4_server.py) ;;
  vllm-mlx) cmd=("${PYTHON:-.venv/bin/python}" scripts/vllm_mlx_caveling.py serve) ;;
  *) echo "unknown engine: $engine" >&2; exit 1 ;;
esac
mkdir -p "runs/$name"
exec "${cmd[@]}" "${args[@]}" --port "${PORT:-8080}" "$@" 2>&1 | tee "runs/$name/server.log"
