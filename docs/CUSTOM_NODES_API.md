# QuirkyUI Custom Nodes & Plugin API

QuirkyUI supports two native extension formats in `custom_nodes/` (plus immediate subdirectories `custom_nodes/<repo>/`):

1. **Hot-reloadable Kotlin scripts (`*.quirky.kts`)** — zero build step, live reload on save, ideal for quick nodes, math/image utilities, and prototypes.
2. **Compiled plugin JARs (`*.jar`)** — fast startup, full Kotlin/Compose access, SPI discovery for backend nodes/samplers/schedulers/model loaders (`QuirkyPlugin`) and optional custom frontend renderers / virtual nodes (`QuirkyUiExtension`).

> **Python ComfyUI custom nodes (`*.py`)** are not executed in embedded mode. To run Python custom nodes, connect QuirkyUI's native desktop UI to an existing ComfyUI server via `./bin/quirkyui --connect http://127.0.0.1:8188`.

---

## 1. Quick Start: Hot-Reloadable `.quirky.kts` Scripts

Drop any `*.quirky.kts` file into `custom_nodes/` (or click **Custom Nodes → + KTS** in the sidebar). QuirkyUI compiles and registers it immediately and watches the file for live edits.

```kotlin
// custom_nodes/invert_image.quirky.kts
node("InvertImageKts") {
    displayName = "Invert Image (KTS)"
    category = "custom/image"
    description = "Inverts RGB values of an IMAGE batch on LibTorch tensors."

    input("image", "IMAGE")
    floatInput("strength", default = 1.0, min = 0.0, max = 1.0, step = 0.05)
    output("IMAGE", "IMAGE")

    execute { inp ->
        val img = inp.require<ImageBatch>("image")
        val strength = inp.double("strength", 1.0)

        val out = untrackedScope {
            tensorScope {
                val x = img.tensor.float32()
                val inv = 1.0 - x
                (x * (1.0 - strength) + inv * strength).clamp(0.0, 1.0).cpu()
            }
        }
        NodeResult(listOf(ImageBatch(out)))
    }
}
```

### Default Imports in `.quirky.kts`
Scripts automatically import:
- `ai.quirkyui.core.*` (`NodeBuilder`, `NodeInputs`, `NodeResult`, `ImageBatch`, `Latent`, `SigmasSpec`, `SamplerSpec`, `Conditioning`, etc.)
- `ai.quirkyui.torch.*` (`Tensor`, `DType`, `Device`, `tensorScope`, `untrackedScope`)
- `ai.quirkyui.models.samplers.*` (`SamplerRegistry`, `SchedulerRegistry`, `ModelLoaderRegistry`, `DiffusionModel`, `TextEncoderModel`, `VaeModel`)
- `ai.quirkyui.nodes.builtin.*`
- `kotlinx.serialization.json.*`

### `NodeBuilder` DSL Reference

| Method | Description |
| --- | --- |
| `displayName = "..."` | Display title shown in node search and canvas header |
| `category = "custom/..."` | Submenu path in node search / context menu |
| `description = "..."` | Tooltip shown on hover |
| `isOutputNode = true` | Marks node as a graph execution sink (like `SaveImage` / `PreviewImage`) |
| `input(name, type, optional = false)` | Link input (`"IMAGE"`, `"LATENT"`, `"MASK"`, `"MODEL"`, `"CLIP"`, `"VAE"`, `"CONDITIONING"`, `"SIGMAS"`, `"SAMPLER"`, `"*"`, etc.) |
| `intInput(name, default, min, max, step, optional)` | Integer widget/input |
| `floatInput(name, default, min, max, step, optional)` | Float widget/input |
| `stringInput(name, default, multiline = false, optional)` | String widget/input |
| `boolInput(name, default, optional)` | Boolean toggle widget/input |
| `comboInput(name, options, default, optional)` | Dropdown (`List<String>`) widget/input |
| `output(type, name)` | Declares an output slot (call in output order) |
| `execute { inputs -> NodeResult(listOf(...)) }` | Node execution lambda (also `executeWithContext { ctx, inputs -> ... }` for prompt/node ID and progress callbacks) |

### Tensor Memory Rules (`tensorScope` & `untrackedScope`)
Native LibTorch tensors hold off-heap C++/CUDA memory:
- Wrap intermediate calculations in `tensorScope { ... }` so all temporary tensors are freed deterministically when the block exits.
- Return surviving output tensors from `untrackedScope { ... }` (or escape them from `tensorScope`) so they remain alive for downstream nodes.

### Registering Samplers, Schedulers & Model Loaders from `.quirky.kts`
Scripts can also register extensions directly:
```kotlin
registerScheduler("my_linear_sigmas") { sampling, steps ->
    FloatArray(steps + 1) { i -> 1f - i.toFloat() / steps.toFloat() }
}

registerSampler("my_sampler", mySamplerImpl)
registerDiffusionLoader("my_dit", priority = 100, detector = { file, entries -> ... }, loader = { file, dtype -> ... })
registerTextEncoderLoader("my_clip", priority = 100, detector = { file, entries, clipType -> ... }, loader = { file, clipType -> ... })
registerVaeLoader("my_vae", priority = 100, detector = { file, entries -> ... }, loader = { file -> ... })
```

---

## 2. Compiled Plugin JARs (`QuirkyPlugin` SPI)

For larger node packs or zero-latency startup, compile a standard JVM JAR implementing `ai.quirkyui.nodes.scripting.QuirkyPlugin`:

```kotlin
package com.example.myplugin

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin

class MyPlugin : QuirkyPlugin {
    override val name: String = "My QuirkyUI Plugin"
    private val ownerId = "plugin:my-plugin"

    override fun onLoad() {
        SchedulerRegistry.register("my_custom_sched", owner = ownerId) { _, steps ->
            FloatArray(steps + 1) { i -> 1f - i.toFloat() / steps.toFloat() }
        }
    }

    override fun onUnload() {
        SchedulerRegistry.unregisterByOwner(ownerId)
        SamplerRegistry.unregisterByOwner(ownerId)
        ModelLoaderRegistry.unregisterByOwner(ownerId)
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("MyCustomNode") {
            displayName = "My Custom Node"
            category = "custom/example"
            stringInput("text", default = "hello")
            output("STRING", "text")
            execute { inp ->
                NodeResult(listOf(inp.string("text").uppercase()))
            }
        },
    )
}
```

Register your implementation via Java SPI in:
```text
src/main/resources/META-INF/services/ai.quirkyui.nodes.scripting.QuirkyPlugin
```
containing the fully qualified class name:
```text
com.example.myplugin.MyPlugin
```

### Standalone Plugin Gradle Setup
Compile against QuirkyUI's release `lib/*.jar` (using `compileOnly` so your plugin JAR stays tiny, ~20–100 KB):

```kotlin
plugins {
    kotlin("jvm") version "2.1.21"
}

repositories { mavenCentral() }

val quirkyLibDir = file(project.findProperty("quirkyLibDir") ?: "../quirkyui/lib")

dependencies {
    compileOnly(fileTree(quirkyLibDir) { include("*.jar") })
    compileOnly("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    compileOnly("org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.1")
    compileOnly("org.slf4j:slf4j-api:2.0.17")
}

kotlin { jvmToolchain(21) }
```

---

## 3. Frontend UI Extensions (`QuirkyUiExtension` SPI)

Plugin JARs can also customize how nodes render on the Compose/Skia canvas or add virtual (frontend-only) nodes (such as `rgthree`'s Fast Groups Bypasser or Power Lora Loader) by implementing `ai.quirkyui.ui.ext.QuirkyUiExtension`:

- Declare `META-INF/services/ai.quirkyui.ui.ext.QuirkyUiExtension` inside the same plugin JAR.
- Use `FrontendNodeBuilder` to declare virtual nodes with `VirtualNodeCompileBehavior.OMIT` or `VirtualNodeCompileBehavior.PASSTHROUGH`.
- Provide custom Compose `@Composable` body renderers via `customRenderers()`.
- See [RgthreeUiExtension.kt](../quirky-plugins/src/main/kotlin/ai/quirkyui/plugins/rgthree/RgthreeUiExtension.kt) for a full reference implementation.

---

## 4. Distributing & Installing via Git / URL

Users can install external plugins directly inside QuirkyUI via **Custom Nodes → Git/URL** (or `POST /quirky/custom_nodes/install_url` with `{"url": "..."}`):

1. **Direct `.jar` or `.quirky.kts` URL**: downloaded straight into `custom_nodes/` and hot-loaded immediately.
2. **GitHub repository URL** (`https://github.com/user/my-quirky-plugin`):
   - QuirkyUI first checks the repo's **latest GitHub Release** for attached `.jar` / `.quirky.kts` assets and downloads them automatically (fastest — no `git` required).
   - Otherwise, QuirkyUI runs `git clone --depth 1` into `custom_nodes/<repo>/` and hot-loads any `*.jar` or `*.quirky.kts` found at the repository root (or inside `dist/`).

**Recommended plugin repo layout**: commit your source + attach the built `*.jar` to GitHub Releases (or include the prebuilt `*.jar` at the repo root / `dist/`).

---

## 5. Managing & Disabling Custom Nodes

- **In the UI**: open the **Custom Nodes** sidebar to toggle packs on/off (renames to `.disabled`), hot-reload individual or all packs, create `.quirky.kts` templates, install from **Git/URL** or **File...**, or delete packs.
- **Start with built-in nodes only**:
  ```bash
  ./bin/quirkyui --disable-custom-nodes
  ```
- **Build a barebones release tarball without bundled plugins**:
  ```bash
  ./gradlew :quirky-app:packageLinuxTar -PincludePlugins=false
  ```
- **REST API endpoints**:
  - `GET /quirky/custom_nodes` — list inventory, status, errors, and registered nodes
  - `POST /quirky/custom_nodes/toggle` — `{"id": "kjnodes.jar", "enabled": false}`
  - `POST /quirky/custom_nodes/reload` — `{"id": "color_grade.quirky.kts"}` (or `{}` to reload all)
  - `POST /quirky/custom_nodes/create_script` — `{"name": "my_node"}`
  - `POST /quirky/custom_nodes/install` — multipart `.jar` / `.quirky.kts` upload
  - `POST /quirky/custom_nodes/install_url` — `{"url": "https://github.com/..."}`
  - `POST /quirky/custom_nodes/delete` — `{"id": "..."}`
