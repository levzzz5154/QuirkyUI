# QuirkyUI vs. Upstream ComfyUI — Feature & Parity Gap Analysis

> **Scope:** Accurate code-level audit of QuirkyUI (`quirky-core`, `quirky-torch`, `quirky-models`, `quirky-nodes`, `quirky-plugins`, `quirky-server`, `quirky-ui`, `native/`) against upstream ComfyUI (backend, execution engine, model support, node library, HTTP/WS API, and frontend).
>
> **Status:** Updated after closing Phases 1–4 parity tracks (Execution Engine v2, FP8/GGUF/LyCORIS/TI/TAESD, 37 samplers / 13 schedulers / 116 built-in nodes, Server API `/api/*` & v2 endpoints, and Desktop Canvas/UX polish).

---

## Executive Summary

| Subsystem | Current Status | What Exists Today | Remaining Gaps vs. ComfyUI |
| --- | --- | --- | --- |
| **Model Architectures** | Specialized (Modern DiT + SDXL + Upscalers) | SDXL, Anima, MOSS-Image, Krea 2 (+ Microraptor/Nanosaur2 via plugin), native RRDBNet (ESRGAN/Real-ESRGAN) & SRVGGNetCompact upscalers | No SD 1.5, Flux.1, SD3.5, Qwen-Image, Video (Wan/Hunyuan/LTX), Audio, ControlNet, or IP-Adapter |
| **Quantization & Offload** | Very Strong | Native INT8 W8A8 ConvRot (`at::_int_mm`), native FP8 (`at::_scaled_mm` SM89+ w/ fallback), **true on-the-fly CUDA + CPU GGUF** (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0/1`, `Q5_0/1`, `Q8_0` kept compressed in RAM/VRAM + llama.cpp key remapping), safe pure-Kotlin PyTorch zip `.pth`/`.pt` reader, `comfy-aimdo` VBAR, zero-copy POSIX `mmap` | No NVFP4/MXFP4/NF4/GPTQ/AWQ or legacy pre-zip Pickle `.ckpt` loaders |
| **LoRA & Prompting** | **Parity** | Standard LoRA + LyCORIS (DoRA, LoHa, LoKr, OFT/BOFT, GLoRA, IA3, Conv2d, `diff`/`diff_b`), timestep-keyframed **LoRA Hooks** (`CreateHookLora`, `CreateHookKeyframe`, `CreateHookKeyframesInterpolated`, `SetHookKeyframes`, `CombineHooks`, `ApplyHooksToModel`), auto-downloaded tokenizers (`sd1`, `t5`, `qwen25`, `qwen35`), Textual Inversion `embedding:<name>`, CLIP-skip, `DualCLIPLoader`/`TripleCLIPLoader`, dynamic prompts `{a\|b}`, `(word:1.3)` emphasis | None for standard image LoRA/LyCORIS/prompting workflows |
| **Execution Engine** | **Execution v2 Parity** | Demand-driven DAG, `IS_CHANGED`, lazy inputs (`checkLazyStatus`), `ExecutionBlocker`, `INPUT_IS_LIST`/`OUTPUT_IS_LIST`, dynamic `NodeResult.expand`, `VALIDATE_INPUTS`, Classic/LRU/None cache modes | No Python `comfy_api` V3 schema runtime |
| **Samplers & Schedulers** | **Parity** | **37 built-in samplers** (`euler`, `dpmpp_*`, `uni_pc`, `ddim`, `ipndm`, `deis`, `sa_solver`, `*_cfg_pp`, etc.), **13 built-in schedulers** (`normal`..`ays`/`gits`/`kl_optimal`/`vp`/`polyexponential`), regional & timestep-ranged conditioning, inpaint `noiseMask` blending, TAESD neural previews, + RES4LYF/DetailDaemon/FDG plugins | No `TomePatchModel` or `FluxGuidance` (ties to Flux stack) |
| **Built-in Nodes** | Broad Core Coverage | **116 built-in nodes** + **146 bundled plugin nodes** (262 total across 19 packs) covering tiled VAE, inpaint/masking, regional conditioning, latent ops, custom sampling/sigmas/guiders, model merging/saving, image filters, lazy switch/blocker | Upstream ships additional video/audio I/O, ControlNet/CLIPVision/Upscale, LoRA Hooks, and hosted partner API nodes |
| **Desktop UI / Canvas** | **Near-Full Nodes 1.0 Parity** | Infinite Skia canvas, marquee select (`Ctrl`/`Shift+drag`), wire cutter (`Alt+drag`), wire menu + insert Reroute, node rename/color/pin/properties/align, numeric drag-scrub, hover tooltips, per-node timing/cached badges, minimap, `Ctrl+F` find, multi-tab workflows, Missing Nodes dialog, Export API JSON, Queue Front / Auto-Queue / Queue job list, Groups, Subgraphs, Undo/Redo, MaskEditor, Frontend Extension API | No camera bookmarks (`1`–`9`), no video/audio/3D media preview players, no light/custom themes or keybinding editor, no Nodes 2.0 sidebar mode |
| **Custom Node Ecosystem** | Kotlin-native | Hot-reload `.quirky.kts` scripts, `.jar` SPI backend & Compose UI extensions | Cannot run Python ComfyUI custom nodes or JS web extensions; no online Manager/registry |
| **HTTP / WS Server API** | **Parity** | Dual `/` and `/api/*` routes, `/features`, `/users`, `/userdata`, `/settings`, `/view_metadata/{folder}` (safetensors & GGUF), `/jobs`, `/internal/*`, `/view` (`preview=` & `channel=`), WS `progress_state`, `feature_flags`, `PREVIEW_IMAGE_WITH_METADATA` | No hosted browser web UI (native Compose desktop UI by design); no TLS/auth hooks |
| **Hardware & OS** | Linux + CUDA + Acceleration | Linux x86_64, NVIDIA CUDA (LibTorch), CPU fallback, optional SageAttention INT8, SDPA backend switches (Flash/MemEfficient/cuDNN/Math), native CUDA Graph JNI, TeaCache / FirstBlockCache step-skipping | No Windows/macOS native builds, no ROCm/MPS/XPU, no multi-GPU placement, no TensorRT |

---

## Recently Closed Parity Tracks (Phases 1–4)

### Execution Engine v2 (`quirky-core`)
- Demand-driven DAG evaluator with **lazy input evaluation** (`checkLazyStatus`), **`ExecutionBlocker`** clean branch halting, **`INPUT_IS_LIST` / `OUTPUT_IS_LIST`** list iteration & aggregation, **dynamic runtime graph expansion** (`NodeResult.expand`), **`IS_CHANGED`** cache invalidation (wired into `LoadImage` / `LoadImageMask` file mtime+size), **`VALIDATE_INPUTS`** validation hooks, native **`{a|b|{c|d}}` / `{N$$...}` dynamic prompt evaluation**, and configurable **Classic / LRU / None** cache policies.

### Quantization, Weight Formats, LoRAs, Prompting & Previews (`native/`, `quirky-torch`, `quirky-models`)
- **Native FP8 Linear**: CUDA SM89+ cuBLASLt `at::_scaled_mm` in `quirky_torch.cpp` with universal dense fallback and `WeightStore.quantizeLinearsToFp8InPlace` wired into `UNETLoader` (`fp8_e4m3fn` / `fp8_e5m2`).
- **GGUF v2/v3 Reader & Block Dequantizer**: Pure-Kotlin GGUF parser + dequantizers for `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` wired into `WeightStore.loadFromGguf`.
- **LyCORIS Support**: `LycorisCodec` supporting LoRA (2D/Conv2d), **DoRA** (`dora_scale`), **LoHa** (Hadamard + Tucker), **LoKr** (Kronecker), and `diff`/`diff_b` patches across SDXL and DiT loaders.
- **Textual Inversion & CLIP Skip**: `embedding:<name>` resolution & vector injection for CLIP-L / OpenCLIP-G + `CLIPSetLastLayer` configurable skip layer.
- **TAESD Neural Previews**: `TaesdPreviewDecoder` auto-discovering `models/vae_approx/*.safetensors` with automatic fallback to fast linear RGB.

### Samplers, Schedulers & Core Built-in Nodes (`quirky-models`, `quirky-nodes`)
- **37 built-in samplers** (including `dpmpp_2s_ancestral`, `dpmpp_3m_sde`, `dpmpp_2m_sde_heun`, `heunpp2`, `dpm_2`, `lms`, `ddim`, `ddpm`, `uni_pc`, `uni_pc_bh2`, `ipndm`, `ipndm_v`, `deis`, `res_multistep`, `gradient_estimation`, `sa_solver`, `seeds_2`, `seeds_3`, and `*_cfg_pp` variants) and **13 built-in schedulers** (`normal`, `karras`, `exponential`, `sgm_uniform`, `simple`, `ddim_uniform`, `beta`, `kl_optimal`, `ays`, `gits`, `laplace`, `vp`, `polyexponential`).
- **Regional / scheduled conditioning** (`area`, `mask`, `mask_strength`, `timestep_start`/`timestep_end`) and **inpaint `noiseMask` blending** inside the sampling loop.
- **+52 core built-in ComfyUI nodes** (116 built-ins total): `VAEDecodeTiled`, `VAEEncodeTiled`, `VAEEncodeForInpaint`, `InpaintModelConditioning`, `DifferentialDiffusion`, `GrowMask`, `FeatherMask`, `CropMask`, `MaskComposite`, `ThresholdMask`, `ImageCompositeMasked`, `ImagePadForOutpaint`, `ConditioningSetArea`, `ConditioningSetAreaPercentage`, `ConditioningSetMask`, `ConditioningSetTimestepRange`, `CLIPSetLastLayer`, `DualCLIPLoader`, `TripleCLIPLoader`, `LatentComposite`, `LatentCompositeMasked`, `LatentFlip`, `LatentRotate`, `LatentMultiply`, `LatentAdd`, `LatentSubtract`, `LatentInterpolate`, `LatentBatch`, `SaveLatent`, `LoadLatent`, `SamplerCustom`, `SplitSigmas`, `SplitSigmasDenoise`, `FlipSigmas`, `KarrasScheduler`, `ExponentialScheduler`, `PolyexponentialScheduler`, `VPScheduler`, `BetaSamplingScheduler`, `AlignYourStepsScheduler`, `SDTurboScheduler`, `PerpNegGuider`, `DualCFGGuider`, `CFGZeroStar`, `FreeU`, `FreeU_V2`, `PerturbedAttentionGuidance`, `PatchModelAddDownscale`, `ModelMergeSimple`, `ModelMergeAdd`, `ModelMergeSubtract`, `CLIPMergeSimple`, `CheckpointSave`, `ImageScaleToTotalPixels`, `ImageStitch`, `RebatchImages`, `ImageBlur`, `ImageSharpen`, `ImageQuantize`, `Canny`, `Morphology`, `LazySwitch`, `ExecutionBlockerNode`.

### ComfyUI Server API Parity (`quirky-server`)
- All standard ComfyUI routes mounted at **both `/` and `/api/*`**.
- Added `/features`, `/users`, `/userdata` + `/userdata/{path...}` (GET/POST/DELETE), `/settings` + `/settings/{id}`, `/view_metadata/{folder_name}` (safetensors & GGUF metadata), `/jobs` + `/jobs/{job_id}`, `/internal/logs`, `/internal/logs/raw`, `/internal/folder_paths`, `/internal/files/{directory_type}`.
- Enhanced `/view` with `preview=jpeg;80` transcoding and `channel=rgb|a` extraction.
- Added WS `feature_flags`, `progress_state`, `quirky_node_timing`, and binary frame type `4` (`PREVIEW_IMAGE_WITH_METADATA`).

### Desktop UI & Canvas UX (`quirky-ui`)
- **Canvas Interactions**: Marquee box multi-select (`Ctrl+drag` / `Shift+drag`), wire cutter (`Alt+drag`), right-click wire context menu (`Insert Reroute Here` / `Disconnect Link`), horizontal drag-scrubbing on numeric pills, slot & widget hover tooltips.
- **Node Controls & Badges**: Inline rename (`F2` / double-click / context menu), 10-swatch node color picker + reset, Pin/Unpin (persisted in LiteGraph `flags.pinned`), Node Properties key-value modal editor, Align & Distribute (`L`/`T`/`R`/`B`/`H`/`V`), per-node execution timing (`1.4s`/`42ms`) and `CACHED` badges, and red `MISSING` badges/borders.
- **Workspace & Queue UX**: Bottom-right interactive Skia minimap, `Ctrl+F` Find-in-Graph quick jump, multi-tab workflow bar, Missing Nodes warning dialog, `Export API` JSON button, `Queue Front`, `Auto-Queue` toggle, expandable live Queue job list with per-job cancel, and Settings controls for TAESD previews, execution cache mode (Classic/LRU/None), and minimap toggle.

---

## Remaining Gaps vs. Upstream ComfyUI

### 1. Model Architectures & Modalities (Deferred — Phase 5)
- **Major Image Architectures**: Flux.1 (Dev/Schnell/Fill/Kontext/Redux), SD 1.5 / SD 2.x, SD3 / SD3.5, HunyuanDiT, Lumina2, AuraFlow, PixArt, Kolors, HiDream, Qwen-Image, Chroma, Z-Image, Stable Cascade.
- **Video Generation Models**: Wan 2.1 / Wan 2.2 (T2V/I2V/VACE), HunyuanVideo, LTX-Video / LTX-2, CogVideoX, Mochi, Cosmos Video, SVD, AnimateDiff.
- **Audio & 3D Models**: Stable Audio, ACE-Step, Hunyuan3D, TripoSG.
- **Structural Guidance**: ControlNet / DiffControlNet / T2I-Adapter, CLIP Vision (`CLIPVisionLoader`, `CLIPVisionEncode`), IP-Adapter, StyleModel, GLIGEN, PhotoMaker, InstantID, and transformer upscalers (SwinIR/HAT/DAT).

### 2. Advanced Quantization & Legacy Formats
- **4-bit & Legacy Formats**: NVFP4 / MXFP4 / NF4 / GPTQ / AWQ kernels and legacy pre-zip Pickle `.ckpt` weight loaders.

### 3. Custom Node Ecosystem & Media Players
- **Python / JS Extensions**: Cannot execute Python ComfyUI custom nodes (`*.py`) or JavaScript web extensions (`web/*.js`) inside the native Kotlin runtime (use `--connect` against a ComfyUI backend or Kotlin `.quirky.kts`/`.jar` extensions). No online ComfyUI-Manager registry.
- **Non-Still Media & Minor UI**: No animated WebP/MP4 video preview player, audio waveform player, 3D mesh viewer, camera bookmark hotkeys (`1`–`9`), custom themes/keybindings, or Nodes 2.0 sidebar mode.

### 4. Hardware, Platform & Acceleration
- **OS & Accelerators**: Linux x86_64 + NVIDIA CUDA/CPU only (no Windows `.dll` / macOS `.dylib`, no ROCm / Metal MPS / Intel XPU / Vulkan, no multi-GPU model placement).
- **Compiler & Media Codecs**: No TensorRT, no FFmpeg / WebP / AVIF / EXR media codecs.
