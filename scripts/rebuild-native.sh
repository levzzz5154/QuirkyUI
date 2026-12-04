#!/usr/bin/env bash
set -euo pipefail

# Rebuilds native/libquirky_native.so against your local PyTorch / LibTorch & CUDA toolchain.
# Useful when you want to reuse an existing ComfyUI/Conda/venv PyTorch install instead of
# downloading a separate LibTorch via setup-runtime.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
NATIVE_SRC="$APP_DIR/native"
BUILD_DIR="$APP_DIR/native/build"

if [[ ! -f "$NATIVE_SRC/CMakeLists.txt" ]]; then
    echo "Error: native sources not found at $NATIVE_SRC" >&2
    exit 1
fi

if [[ -z "${QUIRKY_TORCH_DIR:-}" ]] && command -v python3 >/dev/null 2>&1; then
    PY_TORCH="$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))' 2>/dev/null || true)"
    if [[ -n "$PY_TORCH" && -f "$PY_TORCH/lib/libtorch.so" ]]; then
        export QUIRKY_TORCH_DIR="$PY_TORCH"
        echo "Detected local PyTorch at: $QUIRKY_TORCH_DIR"
    fi
fi

rm -rf "$BUILD_DIR"
cmake -S "$NATIVE_SRC" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$BUILD_DIR" -j"$(nproc)"
cp -f "$BUILD_DIR/libquirky_native.so" "$NATIVE_SRC/libquirky_native.so"
echo "Rebuilt $NATIVE_SRC/libquirky_native.so successfully."
