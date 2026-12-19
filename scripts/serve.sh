#!/usr/bin/env bash
# Start the server for configs/<name>.args (one flag or "flag value" per line, # comments ok).
# `--engine` in the config selects the server (default llama.cpp).
# Usage: scripts/serve.sh <name> [--search-proxy] [extra server args...]
#   --search-proxy also runs codex-llama.cpp-bridge in front of the server, so Codex can use it over the Responses API
#   with its web search mapped to an MCP search tool. The bridge reads BRIDGE_CONFIG with `upstream` pointed at this server.
# Env: LLAMA_SERVER (binary, default: llama-server on PATH), PYTHON (default .venv/bin/python), PORT (default 8080),
#   BRIDGE_CONFIG (default ~/.codex/llama-bridge.config.json)
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: serve.sh <config-name> [--search-proxy] [extra args]}; shift
search_proxy=false
extra=()
for a in "$@"; do
  if [[ $a == --search-proxy ]]; then search_proxy=true; else extra+=("$a"); fi
done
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
  llama.cpp-b13504) cmd=(scripts/glimmer/llama.sh) ;;
  inkling-metal4) cmd=("${PYTHON:-.venv/bin/python}" engines/inkling-metal4/scripts/metal4_server.py) ;;
  muse-inference) cmd=(scripts/glimmer/muse.sh) ;;
  *) echo "unknown engine: $engine" >&2; exit 1 ;;
esac
logs="runs/$name"
mkdir -p "$logs"
port=${PORT:-8080}
cmd+=("${args[@]}" --port "$port" ${extra[@]+"${extra[@]}"})
if ! $search_proxy; then
  exec "${cmd[@]}" > >(tee "$logs/server.log") 2>&1
fi

base=${BRIDGE_CONFIG:-$HOME/.codex/llama-bridge.config.json}
[[ -f $base ]] || { echo "no bridge config: $base (set BRIDGE_CONFIG)" >&2; exit 1; }
bridge_cfg=$logs/bridge.config.json
upstream=$port
if [[ $engine == muse-inference ]]; then upstream=$((port + 1)); fi
node -e 'const [base, upstream] = process.argv.slice(1);
  console.log(JSON.stringify({ ...JSON.parse(require("fs").readFileSync(base, "utf8")), upstream }, null, 2));' \
  "$base" "http://127.0.0.1:$upstream/v1" >"$bridge_cfg"

# Monitor all three processes. Give each a process group so npx and the
# native worker stop with the server, including on an early startup failure.
set -m
children=()
stop_services() {
  trap - INT TERM
  for child in "${children[@]}"; do
    kill -TERM -- "-$child" 2>/dev/null || true
  done
  wait
}
trap stop_services EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ $engine == muse-inference ]]; then
  scripts/glimmer/responses.sh "$port" "$upstream" >"$logs/adapter.log" 2>&1 &
  children+=("$!")
  echo "Glimmer Responses :$upstream -> Chat :$port, log $logs/adapter.log"
fi
npx --yes codex-llama.cpp-bridge@0.0.1 "$bridge_cfg" >"$logs/bridge.log" 2>&1 &
children+=("$!")
echo "codex-llama.cpp-bridge -> :$upstream, config $bridge_cfg, log $logs/bridge.log"
"${cmd[@]}" > >(tee "$logs/server.log") 2>&1 &
children+=("$!")
wait -n
