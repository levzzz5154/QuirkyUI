#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -z "${QUIRKY_TORCH_DIR:-}" ]] && command -v python3 >/dev/null 2>&1; then
    PY_TORCH="$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))' 2>/dev/null || true)"
    if [[ -n "$PY_TORCH" && -f "$PY_TORCH/lib/libtorch.so" ]]; then
        export QUIRKY_TORCH_DIR="$PY_TORCH"
        export QUIRKY_TORCH_LIB="$PY_TORCH/lib"
    fi
fi

if [[ $# -gt 0 ]]; then
    exec ./gradlew :quirky-app:run --args="$*"
else
    exec ./gradlew :quirky-app:run
fi
