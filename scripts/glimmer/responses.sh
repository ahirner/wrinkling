#!/usr/bin/env bash
# Translate Responses into Chat for the local Muse Inference server.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/glimmer/runtime.sh
glimmer_build adapter adapter
exec env -i HOME="$HOME" PATH="$PATH" NO_PROXY=127.0.0.1,localhost \
  LITELLM_MODE=PRODUCTION LITELLM_LOCAL_MODEL_COST_MAP=True DISABLE_ADMIN_UI=True \
  GLIMMER_API_BASE="http://127.0.0.1:$1/v1" PYTHONDONTWRITEBYTECODE=1 \
  build/glimmer-adapter/bin/litellm --host 127.0.0.1 --port "$2" --telemetry False \
  --config scripts/glimmer/adapter.yaml
