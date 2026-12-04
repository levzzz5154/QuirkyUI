# QuirkyUI

A native **Kotlin + Compose/Skia + LibTorch + `comfy-aimdo`** clone of ComfyUI (frontend + backend) designed around **Nodes 1.0 (LiteGraph)** workflows, minimal Python dependency, hardware **INT8 W8A8 ConvRot** quantization, **`comfy-aimdo` VBAR offloading**, and hot-reloadable **Kotlin Script (`.quirky.kts`)** + **`.jar` SPI** custom nodes.

## Supported Model Architectures & Quantization

- **MOSS-Image (INT8 W8A8 ConvRot + `comfy-aimdo` VBAR Offloading)**
  - 42-layer single-stream DiT (`TextEmbedder` + 2 `TextBlock`s, 4D `(r,f,h,w)` split-half RoPE, `situ`, `ModelSamplingDiscreteFlow(shift=5.0)`), **Qwen3.5-9B INT8-ConvRot** hybrid text encoder (24 GatedDeltaNet + 8 GatedAttention layers with native C++ chunked gated-delta rule), and **Flux 2 VAE** (BN denorm `eps=1e-4` + 2×2 unpatchify `128ch → 32ch`).
  - Streams layers cleanly over `comfy-aimdo` VBAR virtual memory on 12 GB VRAM GPUs without OOM.
- **Anima (BF16 & INT8 W8A8 ConvRot)**
  - Qwen3-0.6B GQA text encoder, 6-layer `LLMAdapter`, 28-block Cosmos `MiniTrainDIT` (AdaLN-LoRA + 3D VideoRoPE, `ModelSamplingDiscreteFlow(shift=3.0)`), and Wan 2.1 3D Causal VAE.
- **SDXL (EPS & v-prediction + ZSNR + Kohya LoRA)**
  - Dual CLIP (`CLIP-L` QuickGELU + `OpenCLIP-G` GELU), OpenAI UNet with 2816-dim ADM conditioning, AutoencoderKL, automatic `v_pred`/`ztsnr` detection, and Kohya LoRA weight patching.
- **Native INT8 W8A8 ConvRot Engine (`at::_int_mm`)**
  - Exact `comfy_kitchen` Regular Hadamard rotation ($H_{256} = H_4^{\otimes 4} / 16$), dynamic per-row INT8 activation quantization, hardware INT8 TensorCore GEMM (`at::_int_mm`), and sparse row-wise INT8 embeddings.

## Verified GPU Benchmarks (RTX 4070 SUPER 12 GB)

| Pipeline | Resolution / Steps | Precision & Offload | Time |
| --- | --- | --- | --- |
| **SDXL v-pred + ZSNR** (`rouwei_080_vpred_fp16`) | 1024×1024, 20 steps | FP16/BF16 + `VramCoordinator` | **8.5 s** (12.0 s cold) |
| **Anima Base** (`anima-base-v1.0`) | 512×512, 8 steps | BF16 + `VramCoordinator` | **7.6 s** |
| **Anima INT8-ConvRot** (`anima-int8-convrot`, 426 layers) | 768×768, 12 steps | Fused CUDA INT8 W8A8 ConvRot (`at::_int_mm`) | **6.8–7.9 s** (**1.76×** faster linear vs BF16) |
| **MOSS-Image INT8-ConvRot** (`moss_image_sft_int8_convrot` + `qwen3.5_9b_int8_convrot` + `flux2-vae`) | 768×768, 12 steps | Fused CUDA INT8 W8A8 ConvRot + **`comfy-aimdo` VBAR** | **15.3 s** (`1.04 it/s` sampling) |

## Architecture

| Module | Responsibility |
| --- | --- |
| `native/` | Thin C++20 JNI bridge (`libquirky_native.so`) linking directly against local LibTorch (`ATen` + CUDA + SDPA + `at::_int_mm` INT8 ConvRot + native `chunkGatedDeltaRule`) and `dlopen`ing `comfy-aimdo` (`aimdo.so`) with POSIX `mmap` safetensors loading and zero-copy `vbarStageTensor` staging |
| `quirky-torch/` | Idiomatic Kotlin `Tensor`, `DType`, `Device`, deterministic RAII `tensorScope { ... }`, `SafetensorsFile`, `AimdoManager`, `ModelVbar`, and `VramCoordinator` |
| `quirky-core/` | Content-addressed caching DAG `ExecutionEngine`, `NodeRegistry` + `quirkyNode { ... }` DSL, `FolderPaths` (reusing `/home/levzzz/ComfyUI/models` + `extra_model_paths.yaml`), Nodes 1.0 LiteGraph JSON codec (with Reroute, Bypass, Mute), and ComfyUI PNG `prompt`/`workflow` metadata codec |
| `quirky-models/` | Pure Kotlin + LibTorch inference stacks: CLIP BPE / Qwen BPE / Qwen3.5 (with `<think>` special tokens) / T5 Unigram tokenizers, `KSamplerEngine` (`Euler`, `EulerA`, `Heun`, `DPM++ 2M`, `LCM`; `EPS`, `V_PREDICTION` + `ZSNR`, `DiscreteFlow`), **SDXL**, **Anima**, and **MOSS-Image** |
| `quirky-nodes/` | 22 standard ComfyUI-compatible nodes (`CheckpointLoaderSimple`, `UNETLoader`, `CLIPLoader`, `VAELoader`, `LoraLoader`, `CLIPTextEncode`, `CLIPTextEncodeSDXL`, `EmptyLatentImage`, `EmptySD3LatentImage`, `EmptyFlux2LatentImage`, `KSampler`, `ModelSamplingDiscrete`, `ModelSamplingAuraFlow`, `VAEDecode`, `VAEEncode`, `SaveImage`, `PreviewImage`, `LoadImage`, etc.) + hot-reloadable `.quirky.kts` & `.jar` SPI plugin loader |
| `quirky-server/` | ComfyUI-compatible Ktor HTTP + WebSocket server (`/prompt`, `/object_info`, `/queue`, `/history`, `/view`, `/upload/image`, `/models`, `/system_stats`, `/interrupt`, `/free`, `/quirky/reload_custom_nodes`, `/ws` with binary JPEG latent previews) |
| `quirky-ui/` | Compose Multiplatform + Skia **Nodes 1.0 (LiteGraph)** desktop frontend: infinite pan/zoom canvas, cubic Bezier wires, color-coded typed slots, inline widgets, groups, reroutes, double-click node search, right-click context menus, live image previews, built-in templates (MOSS-Image INT8, Anima, SDXL v-pred, SDXL + KTS), and classic floating queue/history panel |
| `quirky-app/` | Unified desktop & headless launcher (runs embedded Ktor server by default, or connects to remote/vanilla ComfyUI) |

## Quick Start

### 1. Run Desktop App (with embedded Kotlin + LibTorch + `aimdo` backend)
```bash
./gradlew :quirky-app:run
```

### 2. Connect Compose+Skia UI to Vanilla ComfyUI (or a remote QuirkyUI server)
```bash
./gradlew :quirky-app:run --args="--connect http://127.0.0.1:8188"
```

### 3. Run Headless ComfyUI-Compatible Server
```bash
./gradlew :quirky-app:run --args="--headless --host 127.0.0.1 --port 8189"
```

### 4. Run Full Build & Verification Suite (native C++, Kotlin unit/server/UI tests, and real GPU pipelines)
```bash
./gradlew build --no-daemon
```

## Hot-Reloadable Custom Nodes (`.quirky.kts` & `.jar` SPI)

Drop any `*.quirky.kts` file in `custom_nodes/` (see `custom_nodes/color_grade.quirky.kts`) — QuirkyUI watches the folder via `WatchService` and hot-reloads nodes automatically on save:

```kotlin
node("MyCustomNode") {
    displayName = "My Custom Node"
    category = "custom"
    input("image", "IMAGE")
    floatInput("gain", default = 1.2, min = 0.0, max = 3.0, step = 0.05)
    output("IMAGE", "IMAGE")
    execute { inp ->
        val img = inp.require<ImageBatch>("image")
        val gain = inp.double("gain", 1.2)
        val out = untrackedScope { (img.tensor * gain).clamp(0.0, 1.0).cpu() }
        NodeResult(listOf(ImageBatch(out)))
    }
}
```

Compiled `.jar` plugins implementing `ai.quirkyui.nodes.scripting.QuirkyPlugin` (via `META-INF/services/ai.quirkyui.nodes.scripting.QuirkyPlugin`) dropped into `custom_nodes/` are also automatically loaded.

## Environment Overrides

- `QUIRKY_COMFYUI_DIR` — Path to existing ComfyUI install (defaults to `~/ComfyUI`)
- `QUIRKY_TORCH_DIR` / `QUIRKY_TORCH_LIB` — Path to local PyTorch / LibTorch libraries
- `QUIRKY_AIMDO_DIR` — Path to `comfy_aimdo` directory containing `aimdo.so`
