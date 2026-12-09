#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT_DIR/llama.cpp}"
BUILD_DIR="$LLAMA_DIR/build"

g++ -O3 -fopenmp -std=c++17 \
    -I"$LLAMA_DIR/ggml/include" \
    "$ROOT_DIR/tools/gguf-surgical-quant.cpp" \
    -L"$BUILD_DIR/bin" \
    -Wl,-rpath,"$BUILD_DIR/bin" \
    -lggml -lggml-base -lggml-cpu \
    -o "$ROOT_DIR/tools/gguf-surgical-quant"

echo "Built $ROOT_DIR/tools/gguf-surgical-quant"
