#!/usr/bin/env bash
# Builds build/llama-score (tools/llama-score.cpp) against the llama.cpp install that provides llama-server.
# Env: LLAMA_SERVER (default: llama-server on PATH), CXX (default: clang++)
set -euo pipefail
cd "$(dirname "$0")/.."
server=$(command -v "${LLAMA_SERVER:-llama-server}")
prefix=$(dirname "$(dirname "$(readlink -f "$server")")")
[[ -f $prefix/include/llama.h ]] || { echo "no llama.h under $prefix/include" >&2; exit 1; }
mkdir -p build
"${CXX:-clang++}" -std=c++17 -O2 -Wno-deprecated-declarations -I"$prefix/include" tools/llama-score.cpp \
  -L"$prefix/lib" -lllama -lggml -lggml-base -Wl,-rpath,"$prefix/lib" -o build/llama-score
echo "built build/llama-score against $prefix"
