#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
venv=build/muse-inference
if [[ ! -x $venv/bin/python ]]; then
  uv venv --python 3.13 "$venv"
fi
uv pip install --python "$venv/bin/python" --only-binary :all: muse-inference==0.1.0rc6
exec "$venv/bin/python" -B scripts/glimmer/serve.py "$@"
