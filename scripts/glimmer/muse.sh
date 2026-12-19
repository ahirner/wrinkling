#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
nix build --out-link build/glimmer-python --file scripts/glimmer/pkgs.nix python313
venv=build/glimmer
if [[ ! -x $venv/bin/python ]]; then
  uv venv --python build/glimmer-python/bin/python3 "$venv"
fi
uv pip install --python "$venv/bin/python" --only-binary :all: muse-inference==0.1.0rc6
exec "$venv/bin/python" scripts/glimmer/serve.py "$@"
