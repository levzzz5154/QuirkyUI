#!/usr/bin/env bash
set -euo pipefail

# QuirkyUI Runtime Installer (Linux x86_64)
# Installs pinned LibTorch + optional comfy-aimdo (VBAR VRAM streaming) + optional comfy-kitchen (INT8 attention)
# into $APP_DIR/runtime/ with zero Python environment required!

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNTIME_DIR="$APP_DIR/runtime"

FLAVOR=""
FORCE=0
ONLY_EXTRAS=0
SKIP_EXTRAS=0

usage() {
    cat <<'EOF'
Usage: setup-runtime.sh [options]

Downloads and extracts QuirkyUI's native runtime into ./runtime/:
  - Java 25 JRE  (auto-downloaded only if Java 25+ is not already installed)
  - LibTorch     (matched to this build's ABI)
  - comfy-aimdo  (aimdo.so — virtual VRAM streaming on NVIDIA GPUs)
  - comfy-kitchen (_C.abi3.so — optional INT8 attention CUDA kernel)

Options:
  --flavor <spec>   Override LibTorch flavor: cu128 | cu130 | cu126 | cpu
                    (or full spec like 2.10.0+cu128, 2.10.0+cu130, 2.7.1+cu126, 2.10.0+cpu)
  --only-extras     Install only comfy-aimdo and comfy-kitchen (skip LibTorch)
  --skip-extras     Install only LibTorch (skip comfy-aimdo and comfy-kitchen)
  --force           Re-download and overwrite existing runtime files
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --flavor) FLAVOR="${2:-}"; shift 2 ;;
        --only-extras) ONLY_EXTRAS=1; shift ;;
        --skip-extras) SKIP_EXTRAS=1; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

require_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Error: '$1' is required. Please install it first." >&2
        exit 1
    fi
}
require_cmd curl
require_cmd unzip
require_cmd tar

java_major_version() {
    local bin="$1"
    [[ -x "$bin" ]] || return 1
    local ver
    ver="$("$bin" -version 2>&1 | sed -nE 's/.*version "([0-9]+)(\.[0-9]+)?.*".*/\1/p' | head -n 1)"
    [[ -n "$ver" ]] && echo "$ver" || return 1
}

find_java25() {
    local cand
    for cand in \
        "$RUNTIME_DIR/jre/bin/java" \
        "${JAVA_HOME:+$JAVA_HOME/bin/java}" \
        "$(command -v java 2>/dev/null || true)" \
        "/usr/lib/jvm/java-25-openjdk/bin/java" \
        "/usr/lib/jvm/java-25-openjdk-amd64/bin/java"
    do
        [[ -n "$cand" && -x "$cand" ]] || continue
        local maj
        maj="$(java_major_version "$cand" || true)"
        if [[ -n "$maj" && "$maj" -ge 25 ]]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

# Determine target LibTorch flavor:
# 1. Explicit --flavor flag
# 2. Baked native/runtime_flavor.txt from release tarball
# 3. Auto-detect GPU via nvidia-smi (cu128 if NVIDIA GPU present, else cpu)
if [[ -z "$FLAVOR" && -f "$APP_DIR/native/runtime_flavor.txt" ]]; then
    FLAVOR="$(tr -d '[:space:]' < "$APP_DIR/native/runtime_flavor.txt")"
fi
if [[ -z "$FLAVOR" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        FLAVOR="2.10.0+cu128"
    else
        FLAVOR="2.10.0+cpu"
    fi
fi

# Expand shorthand flavors
case "$FLAVOR" in
    cu128) FLAVOR="2.10.0+cu128" ;;
    cu130) FLAVOR="2.10.0+cu130" ;;
    cu126) FLAVOR="2.7.1+cu126" ;;
    cpu)   FLAVOR="2.10.0+cpu" ;;
esac

libtorch_url_for() {
    local spec="$1"
    local ver="${spec%%+*}"
    local tag="${spec#*+}"
    local minor="${ver#*.}"
    minor="${minor%%.*}"
    # PyTorch 2.8+ dropped the pre-cxx11 ABI and uses `libtorch-shared-with-deps-...`
    if [[ "$ver" == 2.[0-7].* ]]; then
        echo "https://download.pytorch.org/libtorch/${tag}/libtorch-cxx11-abi-shared-with-deps-${ver}%2B${tag}.zip"
    else
        echo "https://download.pytorch.org/libtorch/${tag}/libtorch-shared-with-deps-${ver}%2B${tag}.zip"
    fi
}

pypi_wheel_url() {
    local pkg="$1"
    local pattern="$2"
    local json
    json="$(curl -fsSL "https://pypi.org/pypi/${pkg}/json")"
    if command -v python3 >/dev/null 2>&1; then
        python3 -c '
import json, re, sys
pat = re.compile(sys.argv[1])
data = json.load(sys.stdin)
for item in data.get("urls", []):
    fn = item.get("filename", "")
    if pat.search(fn):
        print(item["url"])
        sys.exit(0)
sys.exit(1)
' "$pattern" <<<"$json"
    else
        echo "$json" | grep -oE '"url"\s*:\s*"https://[^"]+\.whl"' | sed -E 's/^"url"\s*:\s*"([^"]+)"$/\1/' | grep -E "$pattern" | head -n 1
    fi
}

mkdir -p "$RUNTIME_DIR"
TMP_DL="$(mktemp -d)"
trap 'rm -rf "$TMP_DL"' EXIT

# 1. Ensure Java 25+ JRE (auto-download Eclipse Temurin 25 JRE if not already installed)
JAVA_BIN="$(find_java25 || true)"
if [[ -n "$JAVA_BIN" && "$FORCE" -eq 0 ]]; then
    echo "[1/4] Java 25+ already available: $JAVA_BIN"
else
    JRE_URL="https://api.adoptium.net/v3/binary/latest/25/ga/linux/x64/jre/hotspot/normal/eclipse"
    echo "[1/4] Downloading Eclipse Temurin 25 JRE (~50 MB)..."
    curl -fL --progress-bar "$JRE_URL" -o "$TMP_DL/jre25.tar.gz"
    rm -rf "$RUNTIME_DIR/jre"
    mkdir -p "$RUNTIME_DIR/jre"
    tar -xzf "$TMP_DL/jre25.tar.gz" --strip-components=1 -C "$RUNTIME_DIR/jre"
    JAVA_BIN="$RUNTIME_DIR/jre/bin/java"
    echo "      Installed Java 25 JRE -> $RUNTIME_DIR/jre"
fi

# 2. Install LibTorch
if [[ "$ONLY_EXTRAS" -eq 0 ]]; then
    if [[ -f "$RUNTIME_DIR/libtorch/lib/libtorch.so" && "$FORCE" -eq 0 ]]; then
        echo "[2/4] LibTorch already installed at $RUNTIME_DIR/libtorch (use --force to reinstall)"
    else
        TORCH_URL="$(libtorch_url_for "$FLAVOR")"
        echo "[2/4] Downloading official LibTorch ($FLAVOR)..."
        echo "      $TORCH_URL"
        curl -fL --progress-bar "$TORCH_URL" -o "$TMP_DL/libtorch.zip"
        rm -rf "$RUNTIME_DIR/libtorch"
        echo "      Extracting LibTorch to $RUNTIME_DIR/libtorch ..."
        unzip -q "$TMP_DL/libtorch.zip" -d "$RUNTIME_DIR"
        echo "$FLAVOR" > "$RUNTIME_DIR/libtorch/.quirky_flavor"
        echo "      Installed LibTorch ($FLAVOR) -> $RUNTIME_DIR/libtorch"
    fi
else
    echo "[2/4] Skipping LibTorch (--only-extras)"
fi

IS_CPU=0
[[ "$FLAVOR" == *"+cpu" ]] && IS_CPU=1

# 3. Install comfy-aimdo (aimdo.so — pure C/CUDA, zero Python needed)
if [[ "$SKIP_EXTRAS" -eq 0 && ( "$IS_CPU" -eq 0 || "$ONLY_EXTRAS" -eq 1 ) ]]; then
    if [[ -f "$RUNTIME_DIR/comfy_aimdo/aimdo.so" && "$FORCE" -eq 0 ]]; then
        echo "[3/4] comfy-aimdo already installed at $RUNTIME_DIR/comfy_aimdo/aimdo.so"
    else
        echo "[3/4] Fetching comfy-aimdo Linux x86_64 wheel from PyPI..."
        AIMDO_URL="$(pypi_wheel_url "comfy-aimdo" 'manylinux.*x86_64.*\.whl$' || true)"
        if [[ -n "$AIMDO_URL" ]]; then
            curl -fL --progress-bar "$AIMDO_URL" -o "$TMP_DL/comfy_aimdo.whl"
            mkdir -p "$RUNTIME_DIR/comfy_aimdo"
            unzip -oq -j "$TMP_DL/comfy_aimdo.whl" 'comfy_aimdo/aimdo.so' -d "$RUNTIME_DIR/comfy_aimdo"
            echo "      Installed comfy-aimdo -> $RUNTIME_DIR/comfy_aimdo/aimdo.so"
        else
            echo "      Warning: could not resolve comfy-aimdo wheel URL from PyPI (optional; skipping)."
        fi
    fi

    # 4. Install comfy-kitchen (_C.abi3.so — optional INT8 SageAttention CUDA kernel)
    if [[ -f "$RUNTIME_DIR/comfy_kitchen/backends/cuda/_C.abi3.so" && "$FORCE" -eq 0 ]]; then
        echo "[4/4] comfy-kitchen already installed at $RUNTIME_DIR/comfy_kitchen/backends/cuda/_C.abi3.so"
    else
        echo "[4/4] Fetching comfy-kitchen Linux x86_64 wheel from PyPI..."
        KITCHEN_URL="$(pypi_wheel_url "comfy-kitchen" 'cp312-abi3-manylinux.*x86_64\.whl$' || true)"
        if [[ -z "$KITCHEN_URL" ]]; then
            KITCHEN_URL="$(pypi_wheel_url "comfy-kitchen" 'manylinux.*x86_64\.whl$' || true)"
        fi
        if [[ -n "$KITCHEN_URL" ]]; then
            curl -fL --progress-bar "$KITCHEN_URL" -o "$TMP_DL/comfy_kitchen.whl"
            mkdir -p "$RUNTIME_DIR/comfy_kitchen/backends/cuda"
            if unzip -oq -j "$TMP_DL/comfy_kitchen.whl" 'comfy_kitchen/backends/cuda/_C.abi3.so' -d "$RUNTIME_DIR/comfy_kitchen/backends/cuda" 2>/dev/null; then
                echo "      Installed comfy-kitchen -> $RUNTIME_DIR/comfy_kitchen/backends/cuda/_C.abi3.so"
            else
                echo "      Note: comfy-kitchen wheel did not contain _C.abi3.so (optional; skipping)."
            fi
        else
            echo "      Warning: could not resolve comfy-kitchen wheel URL from PyPI (optional; skipping)."
        fi
    fi
else
    echo "[3/4] Skipping comfy-aimdo & comfy-kitchen (CPU flavor or --skip-extras)"
fi

echo ""
echo "QuirkyUI runtime setup complete!"
echo "  Java 25+:      READY (${JAVA_BIN:-unknown})"
echo "  LibTorch:      $( [[ -f "$RUNTIME_DIR/libtorch/lib/libtorch.so" ]] && echo "READY ($RUNTIME_DIR/libtorch)" || echo "not installed (will auto-detect system/Python torch)" )"
echo "  comfy-aimdo:   $( [[ -f "$RUNTIME_DIR/comfy_aimdo/aimdo.so" ]] && echo "READY ($RUNTIME_DIR/comfy_aimdo/aimdo.so)" || echo "not installed (optional)" )"
echo "  comfy-kitchen: $( [[ -f "$RUNTIME_DIR/comfy_kitchen/backends/cuda/_C.abi3.so" ]] && echo "READY ($RUNTIME_DIR/comfy_kitchen/backends/cuda/_C.abi3.so)" || echo "not installed (optional)" )"
echo ""
echo "Launch QuirkyUI:"
echo "  $APP_DIR/bin/quirkyui"
