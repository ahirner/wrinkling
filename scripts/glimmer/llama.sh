#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -n ${LLAMA_SERVER:-} ]]; then exec "$LLAMA_SERVER" "$@"; fi
source scripts/glimmer/runtime.sh
glimmer_build llama llama
exec build/glimmer-llama/bin/llama-server "$@"
