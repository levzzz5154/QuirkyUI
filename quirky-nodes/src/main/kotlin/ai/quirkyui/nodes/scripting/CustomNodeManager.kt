package ai.quirkyui.nodes.scripting

import ai.quirkyui.core.CustomNodePackDto
import ai.quirkyui.core.CustomNodeSummaryDto
import ai.quirkyui.core.CustomNodesInventoryDto
import ai.quirkyui.core.FolderPaths
import ai.quirkyui.core.NodeRegistry
import ai.quirkyui.core.PluginServerRegistry
import ai.quirkyui.models.samplers.ModelLoaderRegistry
import ai.quirkyui.models.samplers.SamplerRegistry
import ai.quirkyui.models.samplers.SchedulerRegistry
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.slf4j.LoggerFactory
import java.io.File
import java.net.URI
import java.net.URLClassLoader
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.*
import java.time.Duration
import java.util.ServiceLoader
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.script.experimental.api.*
import kotlin.script.experimental.host.toScriptSource
import kotlin.script.experimental.jvmhost.BasicJvmScriptingHost
import kotlin.script.experimental.jvmhost.createJvmCompilationConfigurationFromTemplate

data class ScriptLoadReport(
    val source: String,
    val loadedNodes: List<String>,
    val errors: List<String> = emptyList(),
)

/**
 * Discovers, compiles, loads, enables/disables, installs, and hot-reloads custom nodes & model/sampler plugins from:
 * 1. `*.quirky.kts` Kotlin Script files in `custom_nodes/` (or immediate subdirectories)
 * 2. Compiled `*.jar` plugins implementing [QuirkyPlugin] (via `META-INF/services/ai.quirkyui.nodes.scripting.QuirkyPlugin`)
 *
 * Disabled packs use the persistent `.disabled` filename suffix (e.g. `kjnodes.jar.disabled`).
 */
class CustomNodeManager(
    private val registry: NodeRegistry,
    val customNodesDir: File = FolderPaths.customNodesDir,
    private val onNodesChanged: () -> Unit = {},
) : AutoCloseable {
    private val logger = LoggerFactory.getLogger(CustomNodeManager::class.java)
    private val scriptingHost = BasicJvmScriptingHost()
    private val compilationConfig = createJvmCompilationConfigurationFromTemplate<QuirkyNodeScript>()
    private val watching = AtomicBoolean(false)
    private var watchThread: Thread? = null
    private var watchService: WatchService? = null

    private val opLock = Any()
    private val activePlugins = ConcurrentHashMap<String, List<QuirkyPlugin>>()
    private val activeClassLoaders = ConcurrentHashMap<String, URLClassLoader>()
    private val packStates = ConcurrentHashMap<String, PackRuntimeState>()
    private val knownNames = ConcurrentHashMap<String, String>()
    private val suppressedPaths = ConcurrentHashMap<String, Long>()

    private data class PackRuntimeState(
        val id: String,
        val name: String,
        val kind: String,
        val nodes: List<CustomNodeSummaryDto>,
        val samplers: List<String>,
        val schedulers: List<String>,
        val loaders: List<String>,
        val errors: List<String>,
        val loadTimeMs: Long,
    )

    private fun isSupportedActiveFile(f: File): Boolean =
        f.isFile && (f.name.endsWith(".quirky.kts") || f.name.endsWith(".jar"))

    private fun isSupportedDisabledFile(f: File): Boolean =
        f.isFile && (f.name.endsWith(".quirky.kts.disabled") || f.name.endsWith(".jar.disabled"))

    private fun packIdFor(file: File): String {
        val base = customNodesDir.canonicalFile
        val rel = runCatching { file.canonicalFile.relativeTo(base).path.replace('\\', '/') }
            .getOrElse { file.name }
        return rel.removeSuffix(".disabled")
    }

    private fun kindForId(id: String): String =
        if (id.endsWith(".quirky.kts")) "kts" else "jar"

    private fun defaultDisplayName(id: String): String {
        knownNames[id]?.let { return it }
        val base = File(id).name
            .removeSuffix(".quirky.kts")
            .removeSuffix(".jar")
        return base.split('-', '_').filter { it.isNotBlank() }
            .joinToString(" ") { part -> part.replaceFirstChar { it.uppercase() } }
            .ifBlank { base }
    }

    private fun suppressWatcherFor(vararg files: File) {
        val until = System.currentTimeMillis() + 900L
        for (f in files) {
            runCatching { suppressedPaths[f.canonicalPath] = until }
        }
    }

    private fun isWatcherSuppressed(file: File): Boolean {
        val path = runCatching { file.canonicalPath }.getOrElse { file.absolutePath }
        val until = suppressedPaths[path] ?: return false
        if (System.currentTimeMillis() > until) {
            suppressedPaths.remove(path)
            return false
        }
        return true
    }

    private fun discoverPackFiles(includeDisabled: Boolean): List<File> {
        customNodesDir.mkdirs()
        val found = mutableListOf<File>()
        val top = customNodesDir.listFiles()?.sortedBy { it.name.lowercase() } ?: emptyList()
        for (entry in top) {
            when {
                isSupportedActiveFile(entry) || (includeDisabled && isSupportedDisabledFile(entry)) -> found.add(entry)
                entry.isDirectory && !entry.name.startsWith(".") -> {
                    entry.listFiles()?.sortedBy { it.name.lowercase() }?.forEach { sub ->
                        if (isSupportedActiveFile(sub) || (includeDisabled && isSupportedDisabledFile(sub))) {
                            found.add(sub)
                        }
                    }
                }
            }
        }
        return found
    }

    private fun resolveSafePackId(id: String): Pair<File, File>? {
        val clean = id.trim().replace('\\', '/').removePrefix("/").removeSuffix(".disabled")
        if (clean.isEmpty() || clean.contains("..")) return null
        if (!clean.endsWith(".jar") && !clean.endsWith(".quirky.kts")) return null
        val rootCanon = customNodesDir.canonicalFile
        val activeFile = File(rootCanon, clean).canonicalFile
        val disabledFile = File(rootCanon, "$clean.disabled").canonicalFile
        if (!activeFile.toPath().startsWith(rootCanon.toPath())) return null
        return activeFile to disabledFile
    }

    fun loadAll(): List<ScriptLoadReport> = synchronized(opLock) {
        customNodesDir.mkdirs()
        val reports = mutableListOf<ScriptLoadReport>()
        val candidates = discoverPackFiles(includeDisabled = false)
        val activeIds = candidates.map { packIdFor(it) }.toSet()

        // Unload any previously active pack whose file was removed or disabled
        for (staleId in packStates.keys.toList()) {
            if (staleId !in activeIds) {
                resolveSafePackId(staleId)?.first?.let { f ->
                    val sourceKey = if (staleId.endsWith(".quirky.kts")) "kts:${f.canonicalPath}" else "jar:${f.canonicalPath}"
                    unregisterSourceHooks(sourceKey)
                }
                packStates.remove(staleId)
            }
        }

        for (file in candidates) {
            when {
                file.name.endsWith(".quirky.kts") -> reports.add(reloadScriptInternal(file))
                file.name.endsWith(".jar") -> reports.add(loadJarPluginInternal(file))
            }
        }
        onNodesChanged()
        reports
    }

    private fun unregisterSourceHooks(sourceKey: String) {
        registry.unregisterBySource(sourceKey)
        ModelLoaderRegistry.unregisterByOwner(sourceKey)
        SamplerRegistry.unregisterByOwner(sourceKey)
        SchedulerRegistry.unregisterByOwner(sourceKey)
        PluginServerRegistry.unregisterByOwner(sourceKey)
        activePlugins.remove(sourceKey)?.forEach { p ->
            runCatching { p.onUnload() }
        }
        activeClassLoaders.remove(sourceKey)?.let { cl ->
            runCatching { cl.close() }
        }
    }

    fun reloadScript(file: File): ScriptLoadReport = synchronized(opLock) {
        val report = reloadScriptInternal(file)
        onNodesChanged()
        report
    }

    private fun reloadScriptInternal(file: File): ScriptLoadReport {
        val id = packIdFor(file)
        val sourceKey = "kts:${file.canonicalPath}"
        unregisterSourceHooks(sourceKey)

        if (!file.isFile) {
            packStates.remove(id)
            logger.info("Unregistered custom script nodes for removed file: {}", file.name)
            return ScriptLoadReport(sourceKey, emptyList())
        }

        val t0 = System.nanoTime()
        val evalConfig = ScriptEvaluationConfiguration {
            scriptsInstancesSharing(false)
        }
        QuirkyNodeScript.currentScriptSource.set(sourceKey)
        val result = try {
            scriptingHost.eval(file.toScriptSource(), compilationConfig, evalConfig)
        } finally {
            QuirkyNodeScript.currentScriptSource.remove()
        }
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L

        val errors = result.reports
            .filter { it.severity == ScriptDiagnostic.Severity.ERROR || it.severity == ScriptDiagnostic.Severity.FATAL }
            .map { "${it.location?.start?.line ?: "?"}: ${it.message}" }

        if (result is ResultWithDiagnostics.Failure) {
            logger.error("Failed to compile custom node script {}: {}", file.name, errors.joinToString("; "))
            packStates[id] = PackRuntimeState(
                id = id,
                name = defaultDisplayName(id),
                kind = "kts",
                nodes = emptyList(),
                samplers = emptyList(),
                schedulers = emptyList(),
                loaders = emptyList(),
                errors = errors.ifEmpty { listOf("Script compilation failed") },
                loadTimeMs = elapsedMs,
            )
            return ScriptLoadReport(sourceKey, emptyList(), errors)
        }

        val returnVal = result.valueOrNull()?.returnValue
        val scriptInstance = when (returnVal) {
            is ResultValue.Value -> returnVal.scriptInstance
            is ResultValue.Unit -> returnVal.scriptInstance
            is ResultValue.Error -> {
                val msg = returnVal.error.message ?: returnVal.error.toString()
                logger.error("Runtime error in custom node script {}: {}", file.name, msg, returnVal.error)
                packStates[id] = PackRuntimeState(
                    id = id,
                    name = defaultDisplayName(id),
                    kind = "kts",
                    nodes = emptyList(),
                    samplers = emptyList(),
                    schedulers = emptyList(),
                    loaders = emptyList(),
                    errors = listOf(msg),
                    loadTimeMs = elapsedMs,
                )
                return ScriptLoadReport(sourceKey, emptyList(), listOf(msg))
            }
            else -> null
        }

        val nodes = (scriptInstance as? QuirkyNodeScript)?.takeNodes()?.map {
            it.copy(source = sourceKey)
        } ?: emptyList()

        registry.registerAll(nodes)
        val displayName = defaultDisplayName(id)
        knownNames[id] = displayName
        packStates[id] = PackRuntimeState(
            id = id,
            name = displayName,
            kind = "kts",
            nodes = nodes.map { CustomNodeSummaryDto(it.classType, it.displayName, it.category) },
            samplers = emptyList(),
            schedulers = emptyList(),
            loaders = emptyList(),
            errors = errors,
            loadTimeMs = elapsedMs,
        )
        logger.info("Loaded {} custom node(s) from {}: {}", nodes.size, file.name, nodes.map { it.classType })
        return ScriptLoadReport(sourceKey, nodes.map { it.classType }, errors)
    }

    fun loadJarPlugin(jarFile: File): ScriptLoadReport = synchronized(opLock) {
        val report = loadJarPluginInternal(jarFile)
        onNodesChanged()
        report
    }

    private fun loadJarPluginInternal(jarFile: File): ScriptLoadReport {
        val id = packIdFor(jarFile)
        val sourceKey = "jar:${jarFile.canonicalPath}"
        unregisterSourceHooks(sourceKey)
        if (!jarFile.isFile) {
            packStates.remove(id)
            return ScriptLoadReport(sourceKey, emptyList())
        }
        val t0 = System.nanoTime()
        return try {
            val samplersBefore = SamplerRegistry.allNames().toSet()
            val schedulersBefore = SchedulerRegistry.allNames().toSet()
            val loadersBefore = ModelLoaderRegistry.allLoaderIds().toSet()

            val cl = URLClassLoader(arrayOf(jarFile.toURI().toURL()), this::class.java.classLoader)
            val plugins = ServiceLoader.load(QuirkyPlugin::class.java, cl).toList()
            val loadedDefs = mutableListOf<CustomNodeSummaryDto>()
            val pluginNames = mutableListOf<String>()

            for (plugin in plugins) {
                plugin.onLoad()
                val defs = plugin.createNodes().map { it.copy(source = sourceKey) }
                registry.registerAll(defs)
                defs.forEach { loadedDefs.add(CustomNodeSummaryDto(it.classType, it.displayName, it.category)) }
                pluginNames.add(plugin.name)
                logger.info(
                    "Loaded plugin '{}' from {}: {} node(s)",
                    plugin.name, jarFile.name, defs.size,
                )
            }
            activePlugins[sourceKey] = plugins
            activeClassLoaders[sourceKey] = cl

            val newSamplers = SamplerRegistry.allNames().filter { it !in samplersBefore }
            val newSchedulers = SchedulerRegistry.allNames().filter { it !in schedulersBefore }
            val newLoaders = ModelLoaderRegistry.allLoaderIds().filter { it !in loadersBefore }
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            val displayName = pluginNames.firstOrNull()?.takeIf { it.isNotBlank() } ?: defaultDisplayName(id)
            knownNames[id] = displayName

            packStates[id] = PackRuntimeState(
                id = id,
                name = displayName,
                kind = "jar",
                nodes = loadedDefs,
                samplers = newSamplers,
                schedulers = newSchedulers,
                loaders = newLoaders,
                errors = emptyList(),
                loadTimeMs = elapsedMs,
            )
            ScriptLoadReport(sourceKey, loadedDefs.map { it.classType })
        } catch (e: Exception) {
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            val msg = e.message ?: e.toString()
            logger.error("Failed to load JAR plugin {}: {}", jarFile.name, msg, e)
            packStates[id] = PackRuntimeState(
                id = id,
                name = defaultDisplayName(id),
                kind = "jar",
                nodes = emptyList(),
                samplers = emptyList(),
                schedulers = emptyList(),
                loaders = emptyList(),
                errors = listOf(msg),
                loadTimeMs = elapsedMs,
            )
            ScriptLoadReport(sourceKey, emptyList(), listOf(msg))
        }
    }

    /** Returns the full inventory of enabled, disabled, and errored custom node packs. */
    fun listInventory(): CustomNodesInventoryDto = synchronized(opLock) {
        val files = discoverPackFiles(includeDisabled = true)
        val byId = LinkedHashMap<String, File>()
        // Prefer active file if both somehow exist
        for (f in files) {
            val id = packIdFor(f)
            if (id !in byId || !f.name.endsWith(".disabled")) {
                byId[id] = f
            }
        }

        val packs = byId.entries.sortedBy { it.key.lowercase() }.map { (id, file) ->
            val enabled = !file.name.endsWith(".disabled")
            val state = if (enabled) packStates[id] else null
            val status = when {
                !enabled -> "disabled"
                state != null && state.errors.isNotEmpty() -> "error"
                else -> "loaded"
            }
            CustomNodePackDto(
                id = id,
                name = state?.name ?: defaultDisplayName(id),
                kind = kindForId(id),
                filename = file.name,
                path = file.absolutePath,
                enabled = enabled,
                status = status,
                nodeCount = state?.nodes?.size ?: 0,
                nodes = state?.nodes ?: emptyList(),
                samplers = state?.samplers ?: emptyList(),
                schedulers = state?.schedulers ?: emptyList(),
                loaders = state?.loaders ?: emptyList(),
                errors = state?.errors ?: emptyList(),
                sizeBytes = file.length(),
                lastModified = file.lastModified(),
                loadTimeMs = state?.loadTimeMs ?: 0L,
            )
        }

        CustomNodesInventoryDto(
            customNodesDir = customNodesDir.canonicalPath,
            totalPacks = packs.size,
            enabledPacks = packs.count { it.enabled },
            disabledPacks = packs.count { !it.enabled },
            errorPacks = packs.count { it.status == "error" },
            totalCustomNodes = packs.sumOf { it.nodeCount },
            totalRegisteredNodes = registry.all().size,
            packs = packs,
        )
    }

    /** Live enable/disable a pack by renaming `.disabled` suffix and loading/unloading its hooks immediately. */
    fun setPackEnabled(id: String, enabled: Boolean): Result<CustomNodePackDto> = synchronized(opLock) {
        runCatching {
            val (activeFile, disabledFile) = resolveSafePackId(id)
                ?: error("Invalid custom node pack id: $id")
            val normId = packIdFor(activeFile)
            val sourceKey = if (normId.endsWith(".quirky.kts")) "kts:${activeFile.canonicalPath}" else "jar:${activeFile.canonicalPath}"

            if (enabled) {
                if (!activeFile.isFile) {
                    if (!disabledFile.isFile) error("Pack not found: $id")
                    suppressWatcherFor(activeFile, disabledFile)
                    Files.move(disabledFile.toPath(), activeFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
                }
                if (activeFile.name.endsWith(".quirky.kts")) reloadScriptInternal(activeFile)
                else loadJarPluginInternal(activeFile)
                onNodesChanged()
                logger.info("Enabled custom node pack '{}'", normId)
            } else {
                unregisterSourceHooks(sourceKey)
                packStates.remove(normId)
                if (activeFile.isFile) {
                    suppressWatcherFor(activeFile, disabledFile)
                    Files.move(activeFile.toPath(), disabledFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
                } else if (!disabledFile.isFile) {
                    error("Pack not found: $id")
                }
                onNodesChanged()
                logger.info("Disabled custom node pack '{}'", normId)
            }

            listInventory().packs.firstOrNull { it.id == normId }
                ?: error("Pack disappeared after toggle: $normId")
        }
    }

    /** Reloads a single active pack by id. */
    fun reloadPack(id: String): Result<ScriptLoadReport> = synchronized(opLock) {
        runCatching {
            val (activeFile, _) = resolveSafePackId(id) ?: error("Invalid pack id: $id")
            if (!activeFile.isFile) error("Pack is disabled or missing: $id")
            val report = if (activeFile.name.endsWith(".quirky.kts")) {
                reloadScriptInternal(activeFile)
            } else {
                loadJarPluginInternal(activeFile)
            }
            onNodesChanged()
            report
        }
    }

    /** Creates a new starter `.quirky.kts` custom node script and immediately compiles & loads it. */
    fun createScriptTemplate(rawName: String): Result<CustomNodePackDto> = synchronized(opLock) {
        runCatching {
            val cleanStem = rawName.trim()
                .removeSuffix(".quirky.kts")
                .replace(Regex("[^A-Za-z0-9_\\-]"), "_")
                .trim('_')
                .ifBlank { "custom_node_${System.currentTimeMillis() % 10000}" }
            val filename = "$cleanStem.quirky.kts"
            val target = File(customNodesDir, filename).canonicalFile
            if (!target.toPath().startsWith(customNodesDir.canonicalFile.toPath())) {
                error("Invalid script name: $rawName")
            }
            if (target.exists()) error("Script '$filename' already exists")

            val className = cleanStem.split('_', '-').filter { it.isNotBlank() }
                .joinToString("") { it.replaceFirstChar { c -> c.uppercase() } }
                .let { if (it.firstOrNull()?.isDigit() == true) "Node$it" else it }
                .ifBlank { "MyCustomNode" }
            val displayName = cleanStem.split('_', '-').filter { it.isNotBlank() }
                .joinToString(" ") { it.replaceFirstChar { c -> c.uppercase() } } + " (KTS)"

            val template = """
                |// Hot-reloadable QuirkyUI Kotlin Script custom node!
                |// Edit and save this file while QuirkyUI is running to hot-reload live.
                |
                |node("$className") {
                |    displayName = "$displayName"
                |    category = "custom"
                |    description = "Custom hot-reloadable Kotlin script node."
                |
                |    input("image", "IMAGE")
                |    floatInput("gain", default = 1.0, min = 0.0, max = 3.0, step = 0.05)
                |    output("IMAGE", "IMAGE")
                |
                |    execute { inp ->
                |        val img = inp.require<ImageBatch>("image")
                |        val gain = inp.double("gain", 1.0)
                |        val out = untrackedScope {
                |            tensorScope {
                |                (img.tensor.float32() * gain).clamp(0.0, 1.0).cpu()
                |            }
                |        }
                |        NodeResult(listOf(ImageBatch(out)))
                |    }
                |}
                |""".trimMargin()

            customNodesDir.mkdirs()
            suppressWatcherFor(target)
            target.writeText(template)
            reloadScriptInternal(target)
            onNodesChanged()
            val normId = packIdFor(target)
            listInventory().packs.firstOrNull { it.id == normId }
                ?: error("Failed to register created script $filename")
        }
    }

    /** Installs a `.jar` or `.quirky.kts` file into `custom_nodes/` and immediately hot-loads it. */
    fun installPackFile(filename: String, bytes: ByteArray): Result<CustomNodePackDto> = synchronized(opLock) {
        runCatching {
            val safeName = File(filename).name.trim()
            if (!safeName.endsWith(".jar") && !safeName.endsWith(".quirky.kts")) {
                error("Only .jar plugins and .quirky.kts scripts can be installed (got '$safeName')")
            }
            customNodesDir.mkdirs()
            val target = File(customNodesDir, safeName).canonicalFile
            val disabledTwin = File(customNodesDir, "$safeName.disabled").canonicalFile
            if (!target.toPath().startsWith(customNodesDir.canonicalFile.toPath())) {
                error("Invalid plugin filename: $filename")
            }
            suppressWatcherFor(target, disabledTwin)
            if (disabledTwin.isFile) disabledTwin.delete()
            target.writeBytes(bytes)
            if (safeName.endsWith(".quirky.kts")) reloadScriptInternal(target)
            else loadJarPluginInternal(target)
            onNodesChanged()
            val normId = packIdFor(target)
            listInventory().packs.firstOrNull { it.id == normId }
                ?: error("Installed file did not appear in inventory: $normId")
        }
    }

    /**
     * Installs a custom node pack from a direct `.jar` / `.quirky.kts` URL or a Git / GitHub repository URL.
     * - Direct `.jar` / `.quirky.kts` URLs are downloaded into `custom_nodes/` and hot-loaded immediately.
     * - GitHub repo URLs (`https://github.com/owner/repo`) first check the latest GitHub Release for `.jar` /
     *   `.quirky.kts` assets, falling back to `git clone --depth 1` into `custom_nodes/<repo>/`.
     * - Any other Git URL (`https://...`, `file://...`, `git@...`) is cloned (or `git pull`ed if already present)
     *   into `custom_nodes/<repo>/` and all discovered `.jar` / `.quirky.kts` packs inside are hot-loaded.
     */
    fun installFromUrl(rawUrl: String): Result<List<CustomNodePackDto>> = synchronized(opLock) {
        runCatching {
            val url = rawUrl.trim()
            if (url.isBlank()) error("URL must not be empty")
            val lower = url.lowercase()
            val allowedScheme = lower.startsWith("https://") || lower.startsWith("http://") ||
                lower.startsWith("file:/") || lower.startsWith("git@")
            if (!allowedScheme) {
                error("Unsupported URL scheme (expected https://, http://, git@, or file://): $url")
            }

            val http = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(15))
                .build()

            fun downloadBytes(downloadUrl: String): ByteArray {
                val req = HttpRequest.newBuilder(URI.create(downloadUrl))
                    .header("User-Agent", "QuirkyUI-PluginInstaller/0.1")
                    .timeout(Duration.ofSeconds(60))
                    .GET()
                    .build()
                val resp = http.send(req, HttpResponse.BodyHandlers.ofByteArray())
                if (resp.statusCode() !in 200..299) {
                    error("HTTP ${resp.statusCode()} downloading $downloadUrl")
                }
                return resp.body()
            }

            // 1. Direct .jar or .quirky.kts URL
            val pathNoQuery = url.substringBefore('?').substringBefore('#')
            if ((lower.startsWith("https://") || lower.startsWith("http://")) &&
                (pathNoQuery.endsWith(".jar", ignoreCase = true) || pathNoQuery.endsWith(".quirky.kts", ignoreCase = true))
            ) {
                val fileName = pathNoQuery.substringAfterLast('/').ifBlank { error("Could not determine filename from URL") }
                val bytes = downloadBytes(url)
                val installed = installPackFile(fileName, bytes).getOrThrow()
                return@runCatching listOf(installed)
            }

            // 2. GitHub repo URL -> try latest release .jar / .quirky.kts assets first (no git/gradle needed)
            val ghMatch = Regex("^https?://github\\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\\.git)?/?$").matchEntire(pathNoQuery)
            if (ghMatch != null) {
                val owner = ghMatch.groupValues[1]
                val repo = ghMatch.groupValues[2]
                val releaseInstalled = runCatching {
                    val apiReq = HttpRequest.newBuilder(URI.create("https://api.github.com/repos/$owner/$repo/releases/latest"))
                        .header("User-Agent", "QuirkyUI-PluginInstaller/0.1")
                        .header("Accept", "application/vnd.github+json")
                        .timeout(Duration.ofSeconds(10))
                        .GET()
                        .build()
                    val apiResp = http.send(apiReq, HttpResponse.BodyHandlers.ofString())
                    if (apiResp.statusCode() in 200..299) {
                        val rootObj = Json.parseToJsonElement(apiResp.body()).jsonObject
                        val assets = rootObj["assets"]?.jsonArray.orEmpty()
                        val installed = mutableListOf<CustomNodePackDto>()
                        for (assetEl in assets) {
                            val obj = assetEl.jsonObject
                            val name = obj["name"]?.jsonPrimitive?.contentOrNull ?: continue
                            val dl = obj["browser_download_url"]?.jsonPrimitive?.contentOrNull ?: continue
                            if (name.endsWith(".jar", ignoreCase = true) || name.endsWith(".quirky.kts", ignoreCase = true)) {
                                logger.info("Downloading GitHub release asset '{}' from {}/{}", name, owner, repo)
                                val bytes = downloadBytes(dl)
                                installed.add(installPackFile(name, bytes).getOrThrow())
                            }
                        }
                        installed
                    } else emptyList()
                }.getOrDefault(emptyList())
                if (releaseInstalled.isNotEmpty()) {
                    return@runCatching releaseInstalled
                }
            }

            // 3. Fallback: git clone / git pull into custom_nodes/<repo>/
            val rawRepoName = pathNoQuery.trimEnd('/').substringAfterLast('/').removeSuffix(".git")
            val repoDirName = rawRepoName.replace(Regex("[^A-Za-z0-9._-]"), "_").trim('.')
                .ifBlank { "git_plugin_${System.currentTimeMillis()}" }
            customNodesDir.mkdirs()
            val targetDir = File(customNodesDir, repoDirName).canonicalFile
            if (!targetDir.toPath().startsWith(customNodesDir.canonicalFile.toPath())) {
                error("Invalid repository directory name: $repoDirName")
            }

            val cmd = if (File(targetDir, ".git").isDirectory) {
                listOf("git", "-C", targetDir.absolutePath, "pull", "--ff-only")
            } else {
                if (targetDir.exists()) targetDir.deleteRecursively()
                listOf("git", "clone", "--depth", "1", url, targetDir.absolutePath)
            }
            val proc = ProcessBuilder(cmd)
                .redirectErrorStream(true)
                .start()
            val out = proc.inputStream.bufferedReader().readText()
            val finished = proc.waitFor(120, java.util.concurrent.TimeUnit.SECONDS)
            if (!finished) {
                proc.destroyForcibly()
                error("git timed out while installing $url")
            }
            if (proc.exitValue() != 0) {
                error("git failed (exit ${proc.exitValue()}): ${out.trim().take(400)}")
            }

            // Load any .jar / .quirky.kts files in the cloned repo (also checking dist/ if top-level has none)
            var found = targetDir.listFiles()?.filter { isSupportedActiveFile(it) }?.sortedBy { it.name.lowercase() }.orEmpty()
            if (found.isEmpty()) {
                val distDir = File(targetDir, "dist")
                val distFiles = distDir.listFiles()?.filter { isSupportedActiveFile(it) }.orEmpty()
                for (df in distFiles) {
                    val dest = File(targetDir, df.name)
                    df.copyTo(dest, overwrite = true)
                }
                found = targetDir.listFiles()?.filter { isSupportedActiveFile(it) }?.sortedBy { it.name.lowercase() }.orEmpty()
            }
            if (found.isEmpty()) {
                error(
                    "Cloned '$repoDirName' but found no .jar plugin or .quirky.kts script in it. " +
                        "QuirkyUI loads compiled .jar plugins and .quirky.kts scripts (Python .py nodes require --connect to a ComfyUI server)."
                )
            }

            val loadedIds = mutableListOf<String>()
            for (f in found) {
                suppressWatcherFor(f)
                if (f.name.endsWith(".quirky.kts")) reloadScriptInternal(f)
                else loadJarPluginInternal(f)
                loadedIds.add(packIdFor(f))
            }
            onNodesChanged()
            val inv = listInventory().packs.associateBy { it.id }
            loadedIds.mapNotNull { inv[it] }
        }
    }

    /** Permanently unloads and deletes a pack (enabled or disabled) from `custom_nodes/`. */
    fun deletePack(id: String): Result<String> = synchronized(opLock) {
        runCatching {
            val (activeFile, disabledFile) = resolveSafePackId(id)
                ?: error("Invalid custom node pack id: $id")
            val normId = packIdFor(activeFile)
            val sourceKey = if (normId.endsWith(".quirky.kts")) "kts:${activeFile.canonicalPath}" else "jar:${activeFile.canonicalPath}"
            unregisterSourceHooks(sourceKey)
            packStates.remove(normId)
            knownNames.remove(normId)
            suppressWatcherFor(activeFile, disabledFile)
            var deleted = false
            if (activeFile.isFile) deleted = activeFile.delete() || deleted
            if (disabledFile.isFile) deleted = disabledFile.delete() || deleted
            if (!deleted) error("Pack file not found: $id")
            onNodesChanged()
            logger.info("Deleted custom node pack '{}'", normId)
            normId
        }
    }

    fun startWatching() {
        if (!watching.compareAndSet(false, true)) return
        customNodesDir.mkdirs()
        val ws = FileSystems.getDefault().newWatchService()
        watchService = ws
        customNodesDir.toPath().register(
            ws,
            StandardWatchEventKinds.ENTRY_CREATE,
            StandardWatchEventKinds.ENTRY_MODIFY,
            StandardWatchEventKinds.ENTRY_DELETE,
        )
        watchThread = Thread({
            logger.info("Watching {} for hot-reloadable .quirky.kts & .jar plugins", customNodesDir.absolutePath)
            while (watching.get()) {
                val key = try {
                    ws.take()
                } catch (_: ClosedWatchServiceException) {
                    break
                } catch (_: InterruptedException) {
                    break
                }
                val touched = LinkedHashSet<File>()
                for (event in key.pollEvents()) {
                    val rel = event.context() as? Path ?: continue
                    val full = customNodesDir.toPath().resolve(rel).toFile()
                    if ((full.name.endsWith(".quirky.kts") || full.name.endsWith(".jar")) && !isWatcherSuppressed(full)) {
                        touched.add(full)
                    }
                }
                key.reset()
                if (touched.isNotEmpty()) {
                    Thread.sleep(150) // debounce editor atomic save
                    for (f in touched) {
                        if (isWatcherSuppressed(f)) continue
                        if (f.name.endsWith(".quirky.kts")) reloadScript(f)
                        else if (f.name.endsWith(".jar")) loadJarPlugin(f)
                    }
                }
            }
        }, "quirky-custom-nodes-watcher").apply {
            isDaemon = true
            start()
        }
    }

    override fun close() {
        watching.set(false)
        runCatching { watchService?.close() }
        watchThread?.interrupt()
        synchronized(opLock) {
            activePlugins.keys.toList().forEach { unregisterSourceHooks(it) }
            packStates.clear()
        }
    }
}
