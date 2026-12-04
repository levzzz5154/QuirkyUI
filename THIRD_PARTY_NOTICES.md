# Third-Party Notices & Attribution

QuirkyUI is licensed under the GNU General Public License v3.0 ([LICENSE](LICENSE)) and builds upon or ports algorithms, API conventions, and node packs from the open-source ecosystem below.

## Core Dependencies & Upstream Projects

| Project | Role | License |
| --- | --- | --- |
| **ComfyUI** (comfyanonymous / Comfy-Org) | Workflow JSON schema, HTTP/WS protocol, and built-in node semantics | GPL-3.0 |
| **PyTorch / LibTorch** (Meta / Linux Foundation) | Native C++ tensor, CUDA, SDPA, INT8 (`_int_mm`), and FP8 (`_scaled_mm`) runtime | BSD-3-Clause |
| **Compose Multiplatform & Skia** (JetBrains / Google) | Desktop Skia canvas and UI toolkit | Apache-2.0 / BSD-3-Clause |
| **Ktor** (JetBrains) | Embedded HTTP & WebSocket server/client | Apache-2.0 |
| **Kotlin & kotlinx.serialization / coroutines** (JetBrains) | Core language, scripting, and runtime libraries | Apache-2.0 |
| **comfy-aimdo** (Comfy-Org) | Optional dynamically loaded VBAR virtual VRAM streaming (`aimdo.so`) | GPL-3.0 |
| **comfy-kitchen** (Comfy-Org) | Optional dynamically loaded INT8 attention CUDA kernel (`_C.abi3.so`) | Apache-2.0 |
| **LiteGraph.js** (Javi Agenjo) | Inspiration for classic Nodes 1.0 visual design and JSON serialization format | MIT |

## Bundled Plugin Packs (`quirky-plugins/` → `custom_nodes/*.jar`)

Each bundled plugin pack is built as an independent JAR under `custom_nodes/` and can be enabled, disabled, or removed individually in the Custom Nodes manager.

| Plugin JAR | Upstream Inspiration / Port | Upstream License / Notes |
| --- | --- | --- |
| `rgthree.jar` | `rgthree-comfy` (Regis Gaughan III) | MIT |
| `was-node-suite.jar` | `was-node-suite-comfyui` (Jordan Thompson) | MIT |
| `detail-daemon.jar` | `comfyui-detail-daemon` (Jonseed) | MIT |
| `vae-utils.jar` | `ComfyUI-VAE-Utils` (spacepxl) | MIT |
| `sigmoid-scheduler.jar` | `ComfyUI_SigmoidOffsetScheduler` (Silveroxides) | MIT |
| `fdg-guidance.jar` | `ComfyUI_FDGuidance` (Silveroxides) | MIT |
| `krea2-ostris-edit.jar` | `ComfyUI-Krea2-Ostris-Edit` (Ostris, LLC) | MIT |
| `cosmos-reference.jar` | `ComfyUI-Cosmos-Reference` | Apache-2.0 |
| `anima-lllite.jar` | `ComfyUI-Anima-LLLite` | Apache-2.0 |
| `kjnodes.jar` | `ComfyUI-KJNodes` (Kijai) | GPL-3.0 |
| `steudio.jar` | `comfyui_steudio` | GPL-3.0 |
| `moss-prompt-weight.jar` | `ComfyUI-MOSS-PromptWeight` | GPL-3.0 |
| `utils-collection.jar` | `ComfyUI-UtilsCollection` (Silveroxides) | AGPL-3.0 (see GPL-3.0 §13 compatibility) |
| `res4lyf.jar` | `RES4LYF` (ClownsharkBatwing) | Custom upstream license (restricts commercial SaaS/API hosting; remove `res4lyf.jar` if commercial hosting is required) |
| `hdr-nodes.jar` | `ComfyUI-HDR` (`levzzz5154/ComfyUI-HDR`) | Open-source |
| `sampling-utils.jar` | `ComfyUI_SamplingUtils` (Silveroxides) | Open-source |
| `adaptive-sampler.jar` | `ComfyUI-Sampler-Adaptive` | Open-source |
| `blur-guidance.jar` | `ComfyUI-Blur-Guidance` | Open-source |
| `microraptor.jar` | `nanosaur2_support` / Microraptor | Open-source |
