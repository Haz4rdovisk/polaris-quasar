#!/usr/bin/env bash
set -euo pipefail

# Polaris Quasar — Reproducible Build Script
# Clones ggml-org/llama.cpp at the verified base commit, applies patches/polaris-quasar.patch,
# compiles llama-server / llama-perplexity / llama-quantize with Vulkan, and builds gguf-surgical-quant.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT_DIR/llama.cpp}"
BASE_COMMIT="0a59041a37667478c8dd35f5b37ed264455372ef"
PATCH_FILE="$ROOT_DIR/patches/polaris-quasar.patch"
JOBS="${JOBS:-$(nproc)}"

if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    echo "==> Cloning ggml-org/llama.cpp..."
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

echo "==> Checking out verified base commit $BASE_COMMIT..."
git -C "$LLAMA_DIR" fetch origin "$BASE_COMMIT" --depth=1 2>/dev/null || true
git -C "$LLAMA_DIR" checkout --force "$BASE_COMMIT"
git -C "$LLAMA_DIR" clean -fd

echo "==> Applying polaris-quasar.patch..."
git -C "$LLAMA_DIR" apply "$PATCH_FILE"

echo "==> Configuring CMake (Vulkan + Ninja)..."
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF

echo "==> Building llama-server, llama-perplexity, llama-quantize (-j$JOBS)..."
ninja -C "$LLAMA_DIR/build" -j "$JOBS" llama-server llama-perplexity llama-quantize

echo "==> Building tools/gguf-surgical-quant..."
LLAMA_DIR="$LLAMA_DIR" "$ROOT_DIR/tools/build-surgical-quant.sh"

echo ""
echo "Build complete!"
echo "  Binaries: $LLAMA_DIR/build/bin/{llama-server,llama-perplexity,llama-quantize}"
echo "  Tool:     $ROOT_DIR/tools/gguf-surgical-quant"
