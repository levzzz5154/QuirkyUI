# QuirkyUI

A native **Kotlin + Compose/Skia + LibTorch + `comfy-aimdo`** ComfyUI-compatible desktop node graph and local inference engine for Linux.

![QuirkyUI Desktop Screenshot](docs/screenshot.jpg)

QuirkyUI works in **two modes**:
1. **Standalone native engine**: runs ComfyUI-format workflows locally on your GPU (or CPU) with zero Python interpreter overhead — using a thin C++20/CUDA JNI bridge to LibTorch, native INT8 W8A8 ConvRot & FP8 kernels, and optional `comfy-aimdo` VBAR virtual VRAM streaming.
2. **Native desktop client for ComfyUI (`--connect`)**: connects the Compose + Skia Nodes 1.0 desktop frontend directly to any vanilla ComfyUI server (`http://127.0.0.1:8188` or remote).

---

## Key Features

### Desktop Frontend & Canvas (Compose + Skia, Nodes 1.0 LiteGraph)
- **Infinite Skia Canvas**: pan, cursor-anchored scroll zoom, marquee multi-select (`Ctrl+drag` / `Shift+drag`), `Alt+drag` wire cutter, slot hover wire highlighting, right-click wire menu (`Insert Reroute Here` / `Disconnect Link`), snap-to-grid, auto-scrollbars on overflowing multiline text widgets, and 100-step **Undo / Redo** (`Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y`).
- **Node & Group Authoring**: inline rename (`F2` / double-click), 10-swatch node & group color pickers, node pinning (`flags.pinned`), key-value Properties editor, Align & Distribute (`L`/`T`/`R`/`B`/`H`/`V`), numeric pill drag-scrubbing, hover tooltips, per-node timing (`1.4s`) & `CACHED` badges, and full **Subgraphs** (convert, dive-in, breadcrumbs, unpack).
- **Workspace & Queue UX**: interactive bottom-right Skia **Minimap**, `Ctrl+F` Find-in-Graph, **Multi-Tab Open Workflows** (top tab bar + `OPEN WORKFLOWS` sidebar section), Missing Nodes warning dialog, Export LiteGraph JSON & **Export API JSON**, **Queue Front**, **Auto-Queue**, live expandable Queue job list, drag-and-drop PNG workflow loading, and a built-in **Full-Resolution Mask Editor**.
- **Native Frontend Extension API (`QuirkyUiExtension`)**: custom Compose node UIs loaded from `.jar` plugins (e.g., interactive Bounding Box Editor, `rgthree` Fast Groups Bypasser / Image Comparer / Display Any, `PreviewAny`, inline Audio Player for `SaveAudio*`/`PreviewAudio`, `Reroute`, `Note`, and rendered `MarkdownNote` with Edit/Preview toggle).

### Execution Engine v2, Models & Quantization
- **ComfyUI Execution Engine v2**: demand-driven DAG evaluation with `IS_CHANGED` cache invalidation, lazy inputs (`checkLazyStatus`), `ExecutionBlocker`, `INPUT_IS_LIST` / `OUTPUT_IS_LIST`, dynamic runtime `expand`, `VALIDATE_INPUTS`, native `{a|b|{c|d}}` dynamic prompts, and configurable Classic / LRU / None cache policies.
- **Built-in Model Stacks**:
  - **SDXL** (EPS & v-prediction + ZSNR, Dual CLIP-L / OpenCLIP-G, AutoencoderKL)
  - **Anima** (BF16 & INT8 W8A8 ConvRot, Qwen3-0.6B + LLMAdapter, Cosmos `MiniTrainDIT`, Wan 2.1 VAE)
  - **MOSS-Image** (INT8 W8A8 ConvRot 42-layer DiT, Qwen3.5-9B hybrid GatedDeltaNet + GatedAttention, Flux 2 VAE, `comfy-aimdo` VBAR streaming)
  - **Krea 2** (SingleStreamDiT INT8-ConvRot + Qwen3-VL-4B + Wan 2.1 VAE)
  - **ACE Music v1 Flash** (single-file INT8-ConvRot checkpoint: looped 24-layer Qwen3.5-2B LM for YAML plan / ABC score / 25 Hz music tokens, 0.8B prompt & lyrics encoders, 24-layer DiT with `RefinerBlock`, 48 kHz stereo spectral iSTFT decoder, `ab3` sampler, embedded BPE tokenizers, and audio save/preview nodes)
  - **Microraptor / Nanosaur2** (via bundled plugin)
  - **Super-Resolution Upscalers** (`UpscaleModelLoader`, `ImageUpscaleWithModel`): native **RRDBNet** (ESRGAN / Real-ESRGAN x1/x2/x4/x8) and **SRVGGNetCompact** with tiled feathered inference and a safe pure-Kotlin `.pth`/`.pt` zip reader
  - **ControlNet, CLIP Vision & IP-Adapter**: native SDXL **ControlNet** (`ControlNetLoader`, `ControlNetApply`, `ControlNetApplyAdvanced`, chained multi-ControlNet support), **CLIP Vision** (`CLIPVisionLoader`, `CLIPVisionEncode`), and **IP-Adapter** (`IPAdapterModelLoader`, `IPAdapterApply` decoupled cross-attention)
- **Quantization, LoRAs, Tokenizers & Acceleration**:
  - Native **INT8 W8A8 ConvRot** (`at::_int_mm` + fused CUDA kernels) and **FP8 Linear** (`at::_scaled_mm` on SM89+ CUDA with universal fallback)
  - **True on-the-fly CUDA + CPU GGUF v2/v3** (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0/1`, `Q5_0/1`, `Q8_0`): weights stay compressed in RAM & VRAM (with `comfy-aimdo` VBAR streaming and llama.cpp text-encoder key remapping) and dequantize per-layer on GPU
  - **LyCORIS & LoRA Hooks**: LoRA (2D/Conv2d), **DoRA**, **LoHa**, **LoKr**, **OFT/BOFT**, **GLoRA**, **IA3**, `diff`/`diff_b`, plus timestep-keyframed **LoRA Hooks** (`CreateHookLora`, `CreateHookKeyframe`, `CreateHookKeyframesInterpolated`, `SetHookKeyframes`, `CombineHooks`, `ApplyHooksToModel`)
  - **Zero-setup Tokenizers**: `sd1`, `t5`, `qwen25`, and `qwen35` tokenizers auto-discover from local/custom ComfyUI roots or auto-download on demand
  - **Acceleration & Previews**: SDPA backend switches (Flash / Mem-Efficient / cuDNN / Math), native CUDA Graph JNI, **TeaCache** / **FirstBlockCache** (`TorchCompileModel`), **Textual Inversion** (`embedding:<name>`), `CLIPSetLastLayer`, and **TAESD** neural live previews
- **Samplers, Schedulers & Nodes**:
  - **38 built-in samplers** (including `ab3`), **13 built-in schedulers**, regional/scheduled conditioning, and inpaint `noiseMask` blending
  - **140+ built-in core nodes** (including ACE Music Flash & Audio nodes) + **18 bundled Kotlin plugin packs** (`custom_nodes/*.jar`, ~300+ nodes total) + hot-reloadable `*.quirky.kts` scripts + built-in **Git/URL** plugin installer
- **ComfyUI HTTP / WebSocket Server API**:
  - Dual `/` and `/api/*` routes (`/prompt`, `/object_info`, `/queue`, `/history`, `/view` with `preview=` & `channel=`, `/upload/*`, `/models`, `/features`, `/users`, `/userdata`, `/settings`, `/view_metadata/{folder}`, `/jobs`, `/internal/*`, `/ws` with `progress_state`, `feature_flags`, and `PREVIEW_IMAGE_WITH_METADATA`).

---

## Verified GPU Benchmarks (RTX 4070 SUPER 12 GB)

| Pipeline | Resolution / Steps | Precision & Offload | Time |
| --- | --- | --- | --- |
| **SDXL v-pred + ZSNR** | 1024×1024, 20 steps | FP16/BF16 + `VramCoordinator` | **8.5 s** |
| **Anima Base** | 512×512, 8 steps | BF16 + `VramCoordinator` | **7.6 s** |
| **Anima INT8-ConvRot** | 768×768, 12 steps | Fused CUDA INT8 W8A8 ConvRot (`at::_int_mm`) | **6.8–7.9 s** |
| **MOSS-Image INT8-ConvRot** | 768×768, 12 steps | Fused CUDA INT8 W8A8 ConvRot + `comfy-aimdo` VBAR | **15.3 s** |
| **ACE Music v1 Flash** | 6 s 48 kHz stereo, 15 steps (`ab3`) | INT8-ConvRot LM (~64–103 tok/s) + DiT (1.3 s) + Spectral VAE (0.4 s) | **~11.8 s** |

---

## Requirements (Linux x86_64)

- **From a Release Tarball (zero manual prerequisites)**:
  - **Java 25+** is auto-downloaded (Eclipse Temurin 25 JRE, ~50 MB) into `./runtime/jre/` on first launch if not already installed.
  - **Standalone GPU mode**: NVIDIA GPU (RTX 20xx–50xx) with a recent NVIDIA display driver (`libcuda.so.1`) — **no system CUDA Toolkit or Python required** (`setup-runtime.sh` installs official LibTorch + `comfy-aimdo` + `comfy-kitchen`).
  - **Remote ComfyUI frontend mode (`--connect`)**: no LibTorch or GPU driver needed.
- **When Building From Source**:
  - **JDK 25+**, **CMake 3.22+**, **C++20 compiler** (`g++` / `clang++`), and **LibTorch (C++11 ABI)** or any local PyTorch install (auto-detected from `QUIRKY_TORCH_DIR`, `LIBTORCH_HOME`, active `python3`, Conda, or `~/ComfyUI/venv`).
  - **Optional**: NVIDIA CUDA Toolkit (`nvcc`) for compiling fused INT8 CUDA kernels.

---

## Quick Start

### Option 1: From a Release Tarball (Recommended)
1. Download the Linux release archive (`cu128` for NVIDIA GPUs RTX 20xx–50xx, or `cpu` for CPU / pure ComfyUI frontend):
   ```bash
   tar -xzf quirkyui-0.5.3-alpha-linux-x86_64-cu128.tar.gz
   cd quirkyui-0.5.3-alpha-linux-x86_64-cu128
   ```
2. **Using QuirkyUI as a native frontend for an existing ComfyUI server** (zero LibTorch/CUDA install needed!):
   ```bash
   ./bin/quirkyui --connect http://127.0.0.1:8188
   ```
3. **Using QuirkyUI standalone (local GPU/CPU engine)**:
   - Install the matching official **LibTorch** + **`comfy-aimdo`** (VBAR VRAM streaming) + **`comfy-kitchen`** (INT8 attention) into `./runtime/` with one command:
     ```bash
     ./bin/setup-runtime.sh
     ./bin/quirkyui
     ```
   - *(Optional)* Already have a local PyTorch / ComfyUI install and want to reuse it instead of downloading LibTorch? Rebuild just the JNI bridge against your local PyTorch (~10s):
     ```bash
     ./bin/rebuild-native.sh
     ./bin/setup-runtime.sh --only-extras   # optional: installs aimdo.so & kitchen if missing
     ./bin/quirkyui
     ```

### Option 2: Build & Run From Source
```bash
# Desktop app with embedded native server
./quirkyui.sh

# Pure ComfyUI desktop frontend (no LibTorch required)
./quirkyui.sh --connect http://127.0.0.1:8188

# Headless ComfyUI-compatible server
./quirkyui.sh --headless --host 127.0.0.1 --port 8189

# Build a distributable Linux release tarball (pass -PportableCuda=true for multi-GPU fatbin, -PincludePlugins=false for core-only)
./gradlew :quirky-app:packageLinuxTar -PruntimeFlavor=2.10.0+cu128 -PportableCuda=true
```

### Model Paths & Directories
QuirkyUI never requires duplicating model files — all four sources below are merged automatically:
1. **In-App Settings → Paths**: add any number of model root directories in **ComfyUI**, **A1111**, or **SD.Next** layouts (persisted with live model counts).
2. **Automatic `~/ComfyUI` detection** (on by default; override via `QUIRKY_COMFYUI_DIR=/path/to/ComfyUI` or toggle off in Settings).
3. **`extra_model_paths.yaml`**: automatically parsed from QuirkyUI's root, `~/ComfyUI`, or any added ComfyUI root.
4. **Local `./models/` directory**: drop weights directly into `./models/{checkpoints,diffusion_models,vae,text_encoders,loras,...}`.

### Custom Nodes & Plugins
- **Install via Git / URL**: open the **Custom Nodes** sidebar → click **Git/URL** and paste a GitHub repo URL or direct `.jar` / `.quirky.kts` link.
- **Run with built-in nodes only**: `./bin/quirkyui --disable-custom-nodes`
- **Author your own nodes, samplers, schedulers, model loaders, or UI extensions**: see [docs/CUSTOM_NODES_API.md](docs/CUSTOM_NODES_API.md).

### Run Verification Test Suite
```bash
./gradlew :quirky-torch:test :quirky-core:test :quirky-models:test --tests "ai.quirkyui.models.QuantLoraTiTest" :quirky-nodes:test :quirky-server:test :quirky-plugins:test --tests "ai.quirkyui.plugins.CustomPluginsSuiteTest" :quirky-ui:test
```

---

## JVM & Native Bridge Choice (JDK 25 LTS)
- **Target Runtime**: **JDK/JRE 25 LTS** (bytecode major version 69), built with **Gradle 9.8.0** and **Kotlin 2.3.21**. Release launchers automatically detect any installed Java 25+ (including `/usr/lib/jvm/java-25-openjdk*`) or download **Eclipse Temurin 25 JRE** (~59 MB) into `./runtime/jre/`.
- **Runtime Flags**: Launches with `-XX:+UseCompactObjectHeaders` (JEP 519, lower JVM heap footprint alongside VRAM/native allocations) and `--enable-native-access=ALL-UNNAMED` (JEP 472 native-access opt-in for both `libquirky_native.so` and Compose/Skiko).
- **JNI vs. Panama FFM**: `libquirky_native.so` intentionally remains a **JNI** bridge because LibTorch (`at::Tensor`, ATen, CUDA kernels) is a C++ API that cannot be called directly over a C ABI; JDK 25's finalized **Foreign Function & Memory (FFM)** API is available for any future pure-C library integrations or >2 GB `MemorySegment` mappings.

---

## Project Structure

| Module | Responsibility |
| --- | --- |
| `native/` | C++20/CUDA JNI bridge (`libquirky_native.so`) for LibTorch, INT8 ConvRot, FP8 `_scaled_mm`, `chunkGatedDeltaRule`, POSIX `mmap`, and `comfy-aimdo` VBAR |
| `quirky-torch/` | Kotlin `Tensor`, RAII `tensorScope`, `SafetensorsFile`, `GgufFile`, `AimdoManager`, `VramCoordinator` |
| `quirky-core/` | Execution Engine v2, `NodeRegistry`, `FolderPaths`, `QuirkyRuntimeSettings`, LiteGraph JSON & PNG metadata codecs |
| `quirky-models/` | Tokenizers, 38 samplers / 13 schedulers, `LycorisCodec`, `TextualInversion`, `TaesdPreviewDecoder`, NVFP4/FP8/INT8/GGUF, SDXL, Anima, MOSS-Image, Krea 2, Flux 2 Klein, Qwen-Image 2.1, PiD 1.5, ACE Music v1 Flash, RRDBNet/SRVGGNetCompact/RCAN upscalers |
| `quirky-nodes/` | 140+ built-in ComfyUI nodes + `.quirky.kts` / `.jar` SPI `CustomNodeManager` |
| `quirky-plugins/` | 18 modular `QuirkyPlugin` / `QuirkyUiExtension` packs compiled to `custom_nodes/*.jar` |
| `quirky-server/` | Ktor HTTP + WebSocket server with `/` and `/api/*` ComfyUI API parity |
| `quirky-ui/` | Compose Multiplatform + Skia Nodes 1.0 canvas, overlays, MaskEditor, and `QuirkyUiExtension` registry |
| `quirky-app/` | Desktop + headless launcher and Linux release packager |

---

## Known Limitations (`v0.5.3-alpha`)
- **Platform**: Linux x86_64 and Windows x86_64 (NVIDIA CUDA + CPU fallback); macOS and ROCm/Metal are not yet supported.
- **Native Model Coverage**: SDXL (with ControlNet, CLIP Vision & IP-Adapter), Anima, MOSS-Image, Krea 2, Flux 2 Klein, Qwen-Image 2.1, PiD 1.5, Microraptor, and RRDBNet/SRVGGNetCompact/RCAN upscalers are implemented natively. Flux.1, SD 1.5, and Video/Audio stacks are not yet implemented natively (use `--connect` against a ComfyUI backend for those workflows).
- **Custom Nodes**: Embedded mode loads Kotlin `.quirky.kts` scripts and `.jar` plugins rather than Python `*.py` custom nodes. See [docs/COMFYUI_GAPS.md](docs/COMFYUI_GAPS.md) for the full parity audit.

---

## License
Licensed under the **GNU General Public License v3.0** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
