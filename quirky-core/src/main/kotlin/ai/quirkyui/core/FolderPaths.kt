package ai.quirkyui.core

import org.slf4j.LoggerFactory
import org.yaml.snakeyaml.Yaml
import java.io.File

/**
 * Resolves model, input, output, temp, tokenizer, and custom-node directories.
 * Automatically reuses a local ComfyUI installation (`~/ComfyUI` by default)
 * and parses its `extra_model_paths.yaml` without duplicating any model weights.
 */
object FolderPaths {
    private val logger = LoggerFactory.getLogger(FolderPaths::class.java)

    val comfyUiDir: File by lazy {
        val env = System.getProperty("quirky.comfyui.dir")
            ?: System.getenv("QUIRKY_COMFYUI_DIR")
            ?: "${System.getProperty("user.home")}/ComfyUI"
        File(env)
    }

    val quirkyRootDir: File by lazy {
        val explicit = System.getProperty("quirky.root.dir") ?: System.getenv("QUIRKY_ROOT_DIR")
        if (!explicit.isNullOrBlank()) {
            File(explicit).canonicalFile
        } else {
            val cwd = File(System.getProperty("user.dir")).canonicalFile
            val parent = cwd.parentFile
            if (!File(cwd, "settings.gradle.kts").isFile &&
                parent != null &&
                File(parent, "settings.gradle.kts").isFile &&
                File(parent, "custom_nodes").isDirectory
            ) {
                parent
            } else {
                cwd
            }
        }
    }

    val outputDir: File
        get() {
            val override = QuirkyRuntimeSettings.outputDirOverride.takeIf { it.isNotBlank() }
                ?: System.getProperty("quirky.output.dir")
            val dir = if (!override.isNullOrBlank()) expandUserPath(override) else File(quirkyRootDir, "output")
            return dir.apply { mkdirs() }
        }

    val inputDir: File
        get() {
            val override = QuirkyRuntimeSettings.inputDirOverride.takeIf { it.isNotBlank() }
            if (!override.isNullOrBlank()) {
                return expandUserPath(override).apply { mkdirs() }
            }
            val local = File(quirkyRootDir, "input")
            val comfyInput = File(comfyUiDir, "input")
            return when {
                local.isDirectory -> local
                QuirkyRuntimeSettings.autoDetectLocalComfyUi && comfyInput.isDirectory -> comfyInput
                else -> local.apply { mkdirs() }
            }
        }

    fun expandUserPath(raw: String): File {
        val trimmed = raw.trim()
        return when {
            trimmed == "~" -> File(System.getProperty("user.home"))
            trimmed.startsWith("~/") || trimmed.startsWith("~\\") ->
                File(System.getProperty("user.home"), trimmed.substring(2))
            else -> File(trimmed)
        }
    }

    val tempDir: File by lazy {
        File(quirkyRootDir, "temp").apply { mkdirs() }
    }

    val customNodesDir: File by lazy {
        File(System.getProperty("quirky.custom_nodes.dir") ?: File(quirkyRootDir, "custom_nodes").absolutePath).apply {
            mkdirs()
        }
    }

    private val modelExtensions = setOf("safetensors", "ckpt", "pt", "pth", "bin", "gguf", "sft")
    private val folderMap = LinkedHashMap<String, MutableList<File>>()

    init {
        reloadPaths()
    }

    @Synchronized
    fun reloadPaths() {
        folderMap.clear()
        val standardFolders = listOf(
            "checkpoints", "diffusion_models", "unet", "vae", "vae_approx",
            "text_encoders", "clip", "clip_vision", "loras",
            "controlnet", "ipadapter", "embeddings", "upscale_models", "configs",
        )
        for (f in standardFolders) {
            folderMap[f] = mutableListOf()
        }

        // 1. QuirkyUI's own models/ folder if present
        addBaseModelDir(File(quirkyRootDir, "models"))

        // 2. Local ComfyUI installation models/ (when auto-detect is enabled)
        if (QuirkyRuntimeSettings.autoDetectLocalComfyUi) {
            val comfyModels = File(comfyUiDir, "models")
            if (comfyModels.isDirectory) {
                addBaseModelDir(comfyModels)
            }
        }

        // 3. Parse extra_model_paths.yaml from QuirkyUI or local ComfyUI root
        val yamlCandidates = buildList {
            add(File(quirkyRootDir, "extra_model_paths.yaml"))
            if (QuirkyRuntimeSettings.autoDetectLocalComfyUi) {
                add(File(comfyUiDir, "extra_model_paths.yaml"))
            }
        }
        yamlCandidates.filter { it.isFile }.forEach { loadExtraModelPathsYaml(it) }

        // 4. User-configured custom model root directories (ComfyUI / A1111 / SD.Next formats)
        for (root in QuirkyRuntimeSettings.modelRoots) {
            if (!root.enabled || root.path.isBlank()) continue
            addModelRoot(expandUserPath(root.path), ModelRootFormat.fromString(root.format))
        }

        // Alias diffusion_models <-> unet and text_encoders <-> clip just like ComfyUI
        mergeAlias("diffusion_models", "unet")
        mergeAlias("text_encoders", "clip")
    }

    fun addModelRoot(rootDir: File, format: ModelRootFormat) {
        if (!rootDir.isDirectory) return
        when (format) {
            ModelRootFormat.COMFY -> {
                val modelsRoot = File(rootDir, "models").takeIf { it.isDirectory } ?: rootDir
                addBaseModelDir(modelsRoot)
                val yaml = File(rootDir, "extra_model_paths.yaml")
                if (yaml.isFile) loadExtraModelPathsYaml(yaml)
            }
            ModelRootFormat.A1111 -> {
                val m = File(rootDir, "models").takeIf { it.isDirectory } ?: rootDir
                addSubpaths("checkpoints", m, "Stable-diffusion")
                addSubpaths("diffusion_models", m, "Diffusion", "UNET", "unet", "diffusion_models")
                addSubpaths("vae", m, "VAE", "vae")
                addSubpaths("text_encoders", m, "text_encoder", "CLIP", "clip", "text_encoders")
                addSubpaths("clip_vision", m, "CLIP", "clip_vision")
                addSubpaths("loras", m, "Lora", "LyCORIS", "loras")
                addSubpaths("controlnet", m, "ControlNet", "controlnet")
                addSubpaths("embeddings", rootDir, "embeddings")
                addSubpaths("embeddings", m, "embeddings")
                addSubpaths("upscale_models", m, "ESRGAN", "RealESRGAN", "SwinIR", "DAT", "Upscale", "upscale_models")
                addSubpaths("configs", m, "Stable-diffusion")
            }
            ModelRootFormat.SDNEXT -> {
                val m = File(rootDir, "models").takeIf { it.isDirectory } ?: rootDir
                addSubpaths("checkpoints", m, "Stable-diffusion", "Diffusers")
                addSubpaths("diffusion_models", m, "UNET", "Diffusion", "diffusion_models", "unet")
                addSubpaths("vae", m, "VAE", "vae")
                addSubpaths("text_encoders", m, "text_encoder", "CLIP", "text_encoders", "clip")
                addSubpaths("clip_vision", m, "CLIP", "clip_vision")
                addSubpaths("loras", m, "Lora", "LyCORIS", "loras")
                addSubpaths("controlnet", m, "ControlNet", "controlnet")
                addSubpaths("embeddings", m, "embeddings")
                addSubpaths("embeddings", rootDir, "embeddings")
                addSubpaths("upscale_models", m, "ESRGAN", "RealESRGAN", "SwinIR", "LDSR", "SCUNet", "Upscale", "upscale_models")
                addSubpaths("configs", m, "Stable-diffusion")
            }
        }
    }

    private fun addSubpaths(folder: String, base: File, vararg names: String) {
        for (name in names) {
            val dir = File(base, name)
            if (dir.isDirectory) addSearchPath(folder, dir)
        }
    }

    fun getFolderCounts(): Map<String, Int> {
        val displayFolders = listOf(
            "checkpoints", "diffusion_models", "vae", "text_encoders",
            "loras", "controlnet", "embeddings", "upscale_models", "clip_vision",
        )
        return displayFolders.associateWith { listFiles(it).size }
    }

    private fun addBaseModelDir(modelsRoot: File) {
        if (!modelsRoot.isDirectory) return
        for (folder in folderMap.keys.toList()) {
            val dir = File(modelsRoot, folder)
            if (dir.isDirectory) {
                addSearchPath(folder, dir)
            }
        }
    }

    private fun mergeAlias(primary: String, secondary: String) {
        val p = folderMap.getOrPut(primary) { mutableListOf() }
        val s = folderMap.getOrPut(secondary) { mutableListOf() }
        val combined = (p + s).distinctBy { it.canonicalPath }
        p.clear(); p.addAll(combined)
        s.clear(); s.addAll(combined)
    }

    fun addSearchPath(folder: String, dir: File) {
        if (!dir.isDirectory) return
        val list = folderMap.getOrPut(folder) { mutableListOf() }
        val canon = dir.canonicalFile
        if (list.none { it.canonicalFile == canon }) {
            list.add(canon)
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun loadExtraModelPathsYaml(yamlFile: File) {
        try {
            val parsed = Yaml().load<Any>(yamlFile.readText()) as? Map<String, Any?> ?: return
            for ((sectionName, sectionVal) in parsed) {
                val section = sectionVal as? Map<String, Any?> ?: continue
                val basePath = section["base_path"]?.toString()?.trim() ?: ""
                for ((key, rawPaths) in section) {
                    if (key == "base_path" || key == "is_default" || rawPaths == null) continue
                    val lines = rawPaths.toString().lines().map { it.trim() }.filter { it.isNotEmpty() }
                    for (line in lines) {
                        val candidate = if (basePath.isNotEmpty() && !File(line).isAbsolute) {
                            File(basePath, line)
                        } else {
                            File(line)
                        }
                        if (candidate.isDirectory) {
                            addSearchPath(key, candidate)
                        }
                    }
                }
                logger.debug("Parsed extra_model_paths section '{}' from {}", sectionName, yamlFile.name)
            }
        } catch (e: Exception) {
            logger.warn("Failed to parse {}: {}", yamlFile.absolutePath, e.message)
        }
    }

    fun getFolderPaths(folder: String): List<File> = folderMap[folder]?.toList() ?: emptyList()

    fun getFolderNames(): List<String> = folderMap.keys.toList()

    /** Lists model filenames relative to their configured folder roots (matching ComfyUI's combo values). */
    fun listFiles(folder: String): List<String> {
        val dirs = folderMap[folder] ?: return emptyList()
        val seen = LinkedHashSet<String>()
        for (root in dirs) {
            if (!root.isDirectory) continue
            root.walkTopDown().maxDepth(4).forEach { file ->
                if (file.isFile && file.extension.lowercase() in modelExtensions) {
                    val rel = file.relativeTo(root).path.replace('\\', '/')
                    seen.add(rel)
                }
            }
        }
        return seen.sorted()
    }

    fun resolveFile(folder: String, filename: String): File? {
        val direct = File(filename)
        if (direct.isAbsolute && direct.isFile) return direct
        val dirs = folderMap[folder] ?: return null
        for (root in dirs) {
            val candidate = File(root, filename)
            if (candidate.isFile) return candidate
        }
        // Fallback: match basename
        val baseName = File(filename).name
        for (root in dirs) {
            val hit = root.walkTopDown().maxDepth(4).firstOrNull { it.isFile && it.name == baseName }
            if (hit != null) return hit
        }
        return null
    }

    private data class TokenizerDownloadSpec(
        val subPath: String,
        val files: List<String>,
        val requiredFile: String,
    )

    private val KNOWN_TOKENIZER_SPECS: Map<String, TokenizerDownloadSpec> = mapOf(
        "sd1_tokenizer" to TokenizerDownloadSpec(
            subPath = "comfy/sd1_tokenizer",
            files = listOf("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"),
            requiredFile = "vocab.json",
        ),
        "t5_tokenizer" to TokenizerDownloadSpec(
            subPath = "comfy/text_encoders/t5_tokenizer",
            files = listOf("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"),
            requiredFile = "tokenizer.json",
        ),
        "qwen25_tokenizer" to TokenizerDownloadSpec(
            subPath = "comfy/text_encoders/qwen25_tokenizer",
            files = listOf("vocab.json", "merges.txt", "tokenizer_config.json"),
            requiredFile = "vocab.json",
        ),
        "qwen35_tokenizer" to TokenizerDownloadSpec(
            subPath = "comfy/text_encoders/qwen35_tokenizer",
            files = listOf("vocab.json", "merges.txt", "tokenizer_config.json"),
            requiredFile = "vocab.json",
        ),
    )

    private fun isValidTokenizerDir(dir: File, name: String): Boolean {
        if (!dir.isDirectory) return false
        val req = KNOWN_TOKENIZER_SPECS[name]?.requiredFile ?: return true
        return File(dir, req).isFile
    }

    /**
     * Resolves a tokenizer directory (`sd1_tokenizer`, `t5_tokenizer`, `qwen25_tokenizer`, `qwen35_tokenizer`)
     * from local `assets/tokenizers/`, `~/ComfyUI`, configured model roots, or `~/.cache/quirkyui/tokenizers/`.
     * If not found locally and [autoDownload] is true, downloads the tokenizer files automatically from
     * upstream ComfyUI into `assets/tokenizers/<name>` so standalone installs work with zero manual setup.
     */
    fun resolveTokenizerDir(name: String, autoDownload: Boolean = true): File {
        val candidates = LinkedHashSet<File>()
        candidates.add(File(quirkyRootDir, "assets/tokenizers/$name"))
        candidates.add(File(quirkyRootDir, "tokenizers/$name"))
        candidates.add(File(System.getProperty("user.home"), ".cache/quirkyui/tokenizers/$name"))
        candidates.add(File(comfyUiDir, "comfy/$name"))
        candidates.add(File(comfyUiDir, "comfy/text_encoders/$name"))
        for (rootEntry in QuirkyRuntimeSettings.modelRoots) {
            if (!rootEntry.enabled || rootEntry.path.isBlank()) continue
            val root = expandUserPath(rootEntry.path)
            candidates.add(File(root, "comfy/$name"))
            candidates.add(File(root, "comfy/text_encoders/$name"))
            candidates.add(File(root, "assets/tokenizers/$name"))
            candidates.add(File(root, "tokenizers/$name"))
            root.parentFile?.let { parent ->
                candidates.add(File(parent, "comfy/$name"))
                candidates.add(File(parent, "comfy/text_encoders/$name"))
            }
        }
        candidates.firstOrNull { isValidTokenizerDir(it, name) }?.let { return it }

        val spec = KNOWN_TOKENIZER_SPECS[name]
        if (autoDownload && spec != null) {
            val targetDir = File(quirkyRootDir, "assets/tokenizers/$name")
            val downloaded = runCatching { downloadTokenizerFiles(name, spec, targetDir) }.getOrElse { err ->
                logger.warn("Auto-download of tokenizer '{}' failed: {}", name, err.message)
                false
            }
            if (downloaded && isValidTokenizerDir(targetDir, name)) {
                return targetDir
            }
        }
        error("Tokenizer directory '$name' not found in ${candidates.map { it.absolutePath }}")
    }

    private fun downloadTokenizerFiles(name: String, spec: TokenizerDownloadSpec, targetDir: File): Boolean {
        targetDir.mkdirs()
        val baseUrl = System.getProperty("quirky.tokenizer.baseUrl")
            ?: "https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master"
        logger.info("Downloading missing tokenizer '{}' into {} ...", name, targetDir.absolutePath)
        for (fileName in spec.files) {
            val dest = File(targetDir, fileName)
            if (dest.isFile && dest.length() > 0L) continue
            val url = java.net.URI("$baseUrl/${spec.subPath}/$fileName").toURL()
            val conn = (url.openConnection() as java.net.HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 30_000
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "QuirkyUI")
            }
            try {
                val code = conn.responseCode
                if (code !in 200..299) {
                    if (fileName == spec.requiredFile) {
                        error("HTTP $code downloading $url")
                    }
                    continue
                }
                val tmp = File(targetDir, "$fileName.tmp")
                conn.inputStream.use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output) }
                }
                if (!tmp.renameTo(dest)) {
                    tmp.copyTo(dest, overwrite = true)
                    tmp.delete()
                }
            } finally {
                conn.disconnect()
            }
        }
        logger.info("Downloaded tokenizer '{}' successfully ({})", name, targetDir.absolutePath)
        return isValidTokenizerDir(targetDir, name)
    }

    fun listInputImages(): List<String> {
        val exts = setOf("png", "jpg", "jpeg", "webp", "bmp")
        return inputDir.listFiles()
            ?.filter { it.isFile && it.extension.lowercase() in exts }
            ?.map { it.name }
            ?.sorted()
            ?: emptyList()
    }

    /**
     * Resolves a ComfyUI-style annotated image path such as:
     * - `"photo.png"` -> `inputDir/photo.png`
     * - `"clipspace/clipspace-mask-123.png [input]"` -> `inputDir/clipspace/clipspace-mask-123.png`
     * - `"ComfyUI_00001_.png [output]"` -> `outputDir/ComfyUI_00001_.png`
     * - `"QuirkyUI_temp_00001_.png [temp]"` -> `tempDir/QuirkyUI_temp_00001_.png`
     */
    fun resolveAnnotatedImageFile(raw: String): File? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty() || trimmed == "none") return null
        var pathPart = trimmed
        var baseDir = inputDir
        val bracketIdx = trimmed.lastIndexOf('[')
        if (bracketIdx > 0 && trimmed.endsWith("]")) {
            val tag = trimmed.substring(bracketIdx + 1, trimmed.length - 1).trim().lowercase()
            pathPart = trimmed.substring(0, bracketIdx).trim()
            baseDir = when (tag) {
                "output" -> outputDir
                "temp" -> tempDir
                else -> inputDir
            }
        }
        val normalized = pathPart.replace('\\', '/').removePrefix("/")
        val direct = File(pathPart)
        if (direct.isAbsolute && direct.isFile) return direct
        val candidate = File(baseDir, normalized).canonicalFile
        if (candidate.toPath().startsWith(baseDir.canonicalFile.toPath()) && candidate.isFile) {
            return candidate
        }
        // Fallback: also check inputDir directly
        val fallback = File(inputDir, normalized).canonicalFile
        if (fallback.toPath().startsWith(inputDir.canonicalFile.toPath()) && fallback.isFile) {
            return fallback
        }
        return null
    }
}
