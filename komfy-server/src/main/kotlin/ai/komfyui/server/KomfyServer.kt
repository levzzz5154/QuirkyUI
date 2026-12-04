package ai.komfyui.server

import ai.komfyui.core.*
import ai.komfyui.nodes.builtin.BuiltinNodes
import ai.komfyui.nodes.builtin.ModelCache
import ai.komfyui.nodes.scripting.CustomNodeManager
import ai.komfyui.torch.AimdoManager
import ai.komfyui.torch.TorchRuntime
import ai.komfyui.torch.VramCoordinator
import io.ktor.http.*
import io.ktor.http.content.*
import io.ktor.serialization.kotlinx.json.*
import io.ktor.server.application.*
import io.ktor.server.engine.*
import io.ktor.server.netty.*
import io.ktor.server.plugins.contentnegotiation.*
import io.ktor.server.plugins.cors.routing.*
import io.ktor.server.request.*
import io.ktor.server.response.*
import io.ktor.server.routing.*
import io.ktor.server.websocket.*
import io.ktor.utils.io.toByteArray
import io.ktor.websocket.*
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.io.File
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlin.time.Duration.Companion.seconds

/**
 * ComfyUI-compatible HTTP REST + WebSocket server built on Ktor Netty.
 * Runs either embedded inside the KomfyUI desktop app OR standalone (`--headless`).
 */
class KomfyServer(
    val host: String = "127.0.0.1",
    val port: Int = 8189,
    val registry: NodeRegistry = NodeRegistry().also { BuiltinNodes.registerAll(it) },
    val customNodeManager: CustomNodeManager = CustomNodeManager(registry),
) : AutoCloseable {
    private val logger = LoggerFactory.getLogger(KomfyServer::class.java)
    private val sessions = ConcurrentHashMap<String, DefaultWebSocketServerSession>()

    private val broadcaster = object : WsBroadcaster {
        override suspend fun sendJson(type: String, data: JsonObject, targetClientId: String?) {
            val payload = buildJsonObject {
                put("type", type)
                put("data", data)
            }.toString()
            val targets = if (targetClientId != null && sessions.containsKey(targetClientId)) {
                listOfNotNull(sessions[targetClientId])
            } else {
                sessions.values.toList()
            }
            for (s in targets) {
                try {
                    s.send(Frame.Text(payload))
                } catch (_: Throwable) {
                }
            }
        }

        override suspend fun sendBinaryPreview(jpegBytes: ByteArray, targetClientId: String?) {
            val targets = if (targetClientId != null && sessions.containsKey(targetClientId)) {
                listOfNotNull(sessions[targetClientId])
            } else {
                sessions.values.toList()
            }
            for (s in targets) {
                try {
                    s.send(Frame.Binary(true, jpegBytes))
                } catch (_: Throwable) {
                }
            }
        }
    }

    val engine = ExecutionEngine(registry)
    val queue = PromptQueue(engine, broadcaster)

    val userDir: File = File(FolderPaths.komfyRootDir, "user/default").also { it.mkdirs() }
    val workflowsDir: File = File(userDir, "workflows").also { it.mkdirs() }
    val settingsFile: File = File(userDir, "komfy_settings.json")

    private var serverEngine: EmbeddedServer<NettyApplicationEngine, NettyApplicationEngine.Configuration>? = null

    fun loadPersistedSettings() {
        if (settingsFile.isFile) {
            runCatching {
                val dto = WorkflowJson.json.decodeFromString<KomfySettingsDto>(settingsFile.readText())
                KomfyRuntimeSettings.apply(dto)
            }.onFailure { logger.warn("Failed to load {}: {}", settingsFile, it.message) }
        }
    }

    fun savePersistedSettings(dto: KomfySettingsDto) {
        KomfyRuntimeSettings.apply(dto)
        runCatching {
            settingsFile.parentFile?.mkdirs()
            settingsFile.writeText(WorkflowJson.json.encodeToString(dto))
        }.onFailure { logger.warn("Failed to save {}: {}", settingsFile, it.message) }
    }

    fun start(wait: Boolean = false) {
        loadPersistedSettings()
        if (TorchRuntime.cudaAvailable) {
            AimdoManager.init(0, simpleVramHeadroomBytes = KomfyRuntimeSettings.aimdoHeadroomMb.toLong() * 1024L * 1024L)
        }
        val reports = customNodeManager.loadAll()
        val loadedCustomNodes = reports.sumOf { it.loadedNodes.size }
        val failedPlugins = reports.count { it.errors.isNotEmpty() }
        logger.info(
            "Loaded {} custom node(s) from {} plugin/script file(s) in {} ({} total nodes registered{})",
            loadedCustomNodes,
            reports.size,
            customNodeManager.customNodesDir.absolutePath,
            registry.all().size,
            if (failedPlugins > 0) ", $failedPlugins failed" else "",
        )
        customNodeManager.startWatching()
        val eng = embeddedServer(Netty, host = host, port = port) {
            installKomfyModule(this, this@KomfyServer)
        }
        serverEngine = eng
        eng.start(wait = wait)
        logger.info("KomfyUI server listening at http://{}:{}", host, port)
    }

    override fun close() {
        serverEngine?.stop(500, 1500)
        serverEngine = null
        queue.close()
        customNodeManager.close()
    }

    companion object {
        fun installKomfyModule(application: Application, komfy: KomfyServer) {
            application.apply {
                install(CORS) {
                    anyHost()
                    allowHeader(HttpHeaders.ContentType)
                    allowMethod(HttpMethod.Get)
                    allowMethod(HttpMethod.Post)
                    allowMethod(HttpMethod.Delete)
                    allowMethod(HttpMethod.Options)
                }
                install(ContentNegotiation) {
                    json(WorkflowJson.json)
                }
                install(WebSockets) {
                    pingPeriod = 20.seconds
                    timeout = 60.seconds
                    maxFrameSize = Long.MAX_VALUE
                }

                routing {
                    get("/") {
                        call.respondText(
                            "KomfyUI Kotlin Server (ComfyUI API compatible) — ${komfy.registry.all().size} nodes loaded",
                            ContentType.Text.Plain,
                        )
                    }

                    // ---- WebSocket ----
                    webSocket("/ws") {
                        val sid = call.request.queryParameters["clientId"]?.takeIf { it.isNotBlank() }
                            ?: UUID.randomUUID().toString()
                        komfy.sessions[sid] = this
                        try {
                            val initMsg = buildJsonObject {
                                put("type", "status")
                                put("data", komfy.queue.getStatusJson(sid))
                            }.toString()
                            send(Frame.Text(initMsg))
                            for (frame in incoming) {
                                // Client messages (if any) are ignored; server pushes execution state
                            }
                        } finally {
                            komfy.sessions.remove(sid)
                        }
                    }

                    // ---- Node Schemas (/object_info) ----
                    get("/object_info") {
                        call.respondText(komfy.registry.toObjectInfoJson().toString(), ContentType.Application.Json)
                    }
                    get("/object_info/{node_class}") {
                        val cls = call.parameters["node_class"] ?: ""
                        val def = komfy.registry[cls]
                        if (def == null) {
                            call.respond(HttpStatusCode.NotFound, "{}")
                        } else {
                            val obj = buildJsonObject { put(cls, def.toObjectInfoJson()) }
                            call.respondText(obj.toString(), ContentType.Application.Json)
                        }
                    }

                    // ---- Prompt Execution ----
                    get("/prompt") {
                        val body = buildJsonObject {
                            put("exec_info", buildJsonObject {
                                put("queue_remaining", komfy.queue.queueRemaining())
                            })
                        }
                        call.respondText(body.toString(), ContentType.Application.Json)
                    }
                    post("/prompt") {
                        val raw = call.receiveText()
                        val req = WorkflowJson.json.parseToJsonElement(raw).jsonObject
                        val promptEl = req["prompt"]?.jsonObject
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing 'prompt' field"}""")
                        val prompt: PromptGraph = WorkflowJson.json.decodeFromJsonElement(promptEl)
                        val clientId = req["client_id"]?.jsonPrimitive?.contentOrNull
                        val extraData = req["extra_data"]?.jsonObject
                        val front = req["front"]?.jsonPrimitive?.booleanOrNull == true

                        val (queued, errors) = komfy.queue.enqueue(prompt, clientId, extraData, front)
                        if (errors.isNotEmpty()) {
                            val errBody = buildJsonObject {
                                put("error", buildJsonObject {
                                    put("type", "prompt_outputs_failed_validation")
                                    put("message", errors.joinToString("; "))
                                })
                                put("node_errors", JsonObject(emptyMap()))
                            }
                            call.respond(HttpStatusCode.BadRequest, errBody.toString())
                        } else {
                            val resp = buildJsonObject {
                                put("prompt_id", queued.promptId)
                                put("number", queued.number)
                                put("node_errors", JsonObject(emptyMap()))
                            }
                            call.respondText(resp.toString(), ContentType.Application.Json)
                        }
                    }

                    // ---- Queue & History ----
                    get("/queue") {
                        call.respondText(komfy.queue.getQueueJson().toString(), ContentType.Application.Json)
                    }
                    post("/queue") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        if (req["clear"]?.jsonPrimitive?.booleanOrNull == true) {
                            komfy.queue.clearPending()
                        }
                        req["delete"]?.jsonArray?.mapNotNull { it.jsonPrimitive.contentOrNull }?.let {
                            komfy.queue.deletePending(it)
                        }
                        call.respond(HttpStatusCode.OK)
                    }

                    get("/history") {
                        val maxItems = call.request.queryParameters["max_items"]?.toIntOrNull() ?: 200
                        call.respondText(komfy.queue.getHistoryJson(maxItems = maxItems).toString(), ContentType.Application.Json)
                    }
                    get("/history/{prompt_id}") {
                        val pid = call.parameters["prompt_id"] ?: ""
                        call.respondText(komfy.queue.getHistoryJson(promptId = pid).toString(), ContentType.Application.Json)
                    }
                    post("/history") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        if (req["clear"]?.jsonPrimitive?.booleanOrNull == true) {
                            komfy.queue.clearHistory()
                        }
                        req["delete"]?.jsonArray?.mapNotNull { it.jsonPrimitive.contentOrNull }?.let {
                            komfy.queue.deleteHistory(it)
                        }
                        call.respond(HttpStatusCode.OK)
                    }

                    // ---- Images (/view & /upload/image) ----
                    get("/view") {
                        val filename = call.request.queryParameters["filename"]
                            ?: return@get call.respond(HttpStatusCode.BadRequest, "Missing filename")
                        val subfolder = call.request.queryParameters["subfolder"] ?: ""
                        val type = call.request.queryParameters["type"] ?: "output"

                        val baseDir = when (type) {
                            "temp" -> FolderPaths.tempDir
                            "input" -> FolderPaths.inputDir
                            else -> FolderPaths.outputDir
                        }
                        val targetDir = if (subfolder.isNotBlank()) File(baseDir, subfolder) else baseDir
                        val file = File(targetDir, File(filename).name).canonicalFile
                        if (!file.path.startsWith(baseDir.canonicalPath) || !file.isFile) {
                            return@get call.respond(HttpStatusCode.NotFound, "File not found")
                        }
                        call.respondFile(file)
                    }

                    post("/upload/image") {
                        val multipart = call.receiveMultipart()
                        var fileName = ""
                        var fileBytes: ByteArray? = null
                        var subfolder = ""
                        var imgType = "input"
                        multipart.forEachPart { part ->
                            when (part) {
                                is PartData.FileItem -> {
                                    fileName = File(part.originalFileName ?: "upload_${System.currentTimeMillis()}.png").name
                                    fileBytes = part.provider().toByteArray()
                                }
                                is PartData.FormItem -> {
                                    when (part.name) {
                                        "subfolder" -> subfolder = part.value.trim().replace('\\', '/').trim('/')
                                        "type" -> imgType = part.value.trim().lowercase().ifBlank { "input" }
                                    }
                                }
                                else -> {}
                            }
                            part.dispose()
                        }
                        val bytes = fileBytes
                        if (fileName.isEmpty() || bytes == null) {
                            call.respond(HttpStatusCode.BadRequest, """{"error":"No image uploaded"}""")
                        } else {
                            val baseDir = when (imgType) {
                                "temp" -> FolderPaths.tempDir
                                "output" -> FolderPaths.outputDir
                                else -> FolderPaths.inputDir
                            }
                            val targetDir = if (subfolder.isNotBlank() && !subfolder.contains("..")) File(baseDir, subfolder) else baseDir
                            val dest = File(targetDir, fileName).canonicalFile
                            if (!dest.toPath().startsWith(baseDir.canonicalFile.toPath())) {
                                return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Invalid destination path"}""")
                            }
                            dest.parentFile?.mkdirs()
                            dest.writeBytes(bytes)
                            val resp = buildJsonObject {
                                put("name", dest.name)
                                put("subfolder", subfolder)
                                put("type", imgType)
                            }
                            call.respondText(resp.toString(), ContentType.Application.Json)
                        }
                    }

                    // ComfyUI-compatible `/upload/mask` endpoint:
                    // Composites the uploaded mask PNG's alpha channel onto `original_ref`'s RGB (if provided)
                    // and saves into `input/clipspace/` so `LoadImage` & `LoadImageMask` consume it seamlessly.
                    post("/upload/mask") {
                        val multipart = call.receiveMultipart()
                        var fileName = "clipspace-mask-${System.currentTimeMillis()}.png"
                        var maskBytes: ByteArray? = null
                        var originalRefRaw: String? = null
                        var subfolder = "clipspace"
                        var imgType = "input"
                        multipart.forEachPart { part ->
                            when (part) {
                                is PartData.FileItem -> {
                                    part.originalFileName?.takeIf { it.isNotBlank() }?.let { fileName = File(it).name }
                                    maskBytes = part.provider().toByteArray()
                                }
                                is PartData.FormItem -> {
                                    when (part.name) {
                                        "original_ref" -> originalRefRaw = part.value
                                        "subfolder" -> subfolder = part.value.trim().replace('\\', '/').trim('/')
                                        "type" -> imgType = part.value.trim().lowercase().ifBlank { "input" }
                                    }
                                }
                                else -> {}
                            }
                            part.dispose()
                        }
                        val uploaded = maskBytes
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"No mask image uploaded"}""")

                        if (!fileName.lowercase().endsWith(".png")) {
                            fileName = fileName.substringBeforeLast('.') + ".png"
                        }

                        val baseDir = when (imgType) {
                            "temp" -> FolderPaths.tempDir
                            "output" -> FolderPaths.outputDir
                            else -> FolderPaths.inputDir
                        }
                        val safeSub = subfolder.takeIf { it.isNotBlank() && !it.contains("..") } ?: ""
                        val targetDir = if (safeSub.isNotEmpty()) File(baseDir, safeSub) else baseDir
                        val dest = File(targetDir, fileName).canonicalFile
                        if (!dest.toPath().startsWith(baseDir.canonicalFile.toPath())) {
                            return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Invalid mask path"}""")
                        }
                        dest.parentFile?.mkdirs()

                        // If original_ref points to an existing file, combine original RGB + uploaded mask alpha
                        val origFile = originalRefRaw?.let { raw ->
                            runCatching {
                                val obj = WorkflowJson.json.parseToJsonElement(raw).jsonObject
                                val fn = obj["filename"]?.jsonPrimitive?.contentOrNull ?: return@runCatching null
                                val sub = obj["subfolder"]?.jsonPrimitive?.contentOrNull ?: ""
                                val tp = obj["type"]?.jsonPrimitive?.contentOrNull ?: "input"
                                val oBase = when (tp) {
                                    "temp" -> FolderPaths.tempDir
                                    "output" -> FolderPaths.outputDir
                                    else -> FolderPaths.inputDir
                                }
                                val oDir = if (sub.isNotBlank() && !sub.contains("..")) File(oBase, sub) else oBase
                                File(oDir, File(fn).name).canonicalFile.takeIf {
                                    it.toPath().startsWith(oBase.canonicalFile.toPath()) && it.isFile
                                }
                            }.getOrNull()
                        }

                        val composited = runCatching {
                            val maskImg = javax.imageio.ImageIO.read(uploaded.inputStream())
                            val origImg = origFile?.let { javax.imageio.ImageIO.read(it) }
                            if (maskImg != null && origImg != null && maskImg.width == origImg.width && maskImg.height == origImg.height) {
                                val w = origImg.width
                                val h = origImg.height
                                val out = java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_INT_ARGB)
                                for (y in 0 until h) {
                                    for (x in 0 until w) {
                                        val rgb = origImg.getRGB(x, y) and 0x00FFFFFF
                                        val alpha = (maskImg.getRGB(x, y) ushr 24) and 0xFF
                                        out.setRGB(x, y, (alpha shl 24) or rgb)
                                    }
                                }
                                javax.imageio.ImageIO.write(out, "png", dest)
                                true
                            } else false
                        }.getOrDefault(false)

                        if (!composited) {
                            dest.writeBytes(uploaded)
                        }

                        val resp = buildJsonObject {
                            put("name", dest.name)
                            put("subfolder", safeSub)
                            put("type", imgType)
                        }
                        call.respondText(resp.toString(), ContentType.Application.Json)
                    }

                    // ---- Models & System Stats ----
                    get("/models") {
                        val arr = buildJsonArray { FolderPaths.getFolderNames().forEach { add(it) } }
                        call.respondText(arr.toString(), ContentType.Application.Json)
                    }
                    get("/models/{folder}") {
                        val folder = call.parameters["folder"] ?: ""
                        val arr = buildJsonArray { FolderPaths.listFiles(folder).forEach { add(it) } }
                        call.respondText(arr.toString(), ContentType.Application.Json)
                    }
                    get("/embeddings") {
                        val arr = buildJsonArray { FolderPaths.listFiles("embeddings").forEach { add(it) } }
                        call.respondText(arr.toString(), ContentType.Application.Json)
                    }
                    get("/extensions") {
                        call.respondText("[]", ContentType.Application.Json)
                    }

                    get("/system_stats") {
                        val rt = Runtime.getRuntime()
                        val devices = buildJsonArray {
                            if (TorchRuntime.cudaAvailable) {
                                val mem = TorchRuntime.cudaMemoryInfo(0)
                                add(buildJsonObject {
                                    put("name", TorchRuntime.deviceName(0))
                                    put("type", "cuda")
                                    put("index", 0)
                                    put("vram_total", mem.totalBytes)
                                    put("vram_free", mem.freeBytes)
                                    put("torch_vram_total", mem.torchReservedBytes)
                                    put("torch_vram_free", (mem.torchReservedBytes - mem.torchAllocatedBytes).coerceAtLeast(0))
                                    put("aimdo_active", AimdoManager.available)
                                })
                            }
                        }
                        val body = buildJsonObject {
                            put("system", buildJsonObject {
                                put("os", System.getProperty("os.name"))
                                put("komfyui_version", "0.1.0")
                                put("jvm_version", System.getProperty("java.version"))
                                put("ram_total", rt.maxMemory())
                                put("ram_free", rt.freeMemory())
                            })
                            put("devices", devices)
                        }
                        call.respondText(body.toString(), ContentType.Application.Json)
                    }

                    // ---- Control ----
                    post("/interrupt") {
                        komfy.queue.interruptCurrent()
                        call.respond(HttpStatusCode.OK)
                    }
                    post("/free") {
                        val raw = call.receiveText()
                        val req = if (raw.isNotBlank()) WorkflowJson.json.parseToJsonElement(raw).jsonObject else JsonObject(emptyMap())
                        if (req["unload_models"]?.jsonPrimitive?.booleanOrNull == true) {
                            ModelCache.clearAll()
                        } else {
                            VramCoordinator.offloadAll()
                        }
                        if (req["free_memory"]?.jsonPrimitive?.booleanOrNull == true) {
                            komfy.engine.clearCache()
                            TorchRuntime.emptyCache()
                        }
                        call.respond(HttpStatusCode.OK)
                    }
                    post("/komfy/reload_custom_nodes") {
                        val reports = komfy.customNodeManager.loadAll()
                        val resp = buildJsonObject {
                            put("reloaded", buildJsonArray {
                                reports.forEach { r ->
                                    add(buildJsonObject {
                                        put("source", r.source)
                                        put("nodes", buildJsonArray { r.loadedNodes.forEach { add(it) } })
                                        put("errors", buildJsonArray { r.errors.forEach { add(it) } })
                                    })
                                }
                            })
                            put("total_nodes", komfy.registry.all().size)
                        }
                        call.respondText(resp.toString(), ContentType.Application.Json)
                    }

                    // ---- Custom Node Pack Manager API ----
                    get("/komfy/custom_nodes") {
                        call.respondText(
                            WorkflowJson.json.encodeToString(komfy.customNodeManager.listInventory()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/komfy/custom_nodes/toggle") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        val id = req["id"]?.jsonPrimitive?.contentOrNull
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing id"}""")
                        val enabled = req["enabled"]?.jsonPrimitive?.booleanOrNull
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing enabled"}""")
                        val res = komfy.customNodeManager.setPackEnabled(id, enabled)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Toggle failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(komfy.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }
                    post("/komfy/custom_nodes/reload") {
                        val raw = call.receiveText()
                        val id = if (raw.isNotBlank()) {
                            runCatching { WorkflowJson.json.parseToJsonElement(raw).jsonObject["id"]?.jsonPrimitive?.contentOrNull }.getOrNull()
                        } else null
                        if (id.isNullOrBlank()) {
                            komfy.customNodeManager.loadAll()
                        } else {
                            val res = komfy.customNodeManager.reloadPack(id)
                            if (res.isFailure) {
                                return@post call.respond(
                                    HttpStatusCode.BadRequest,
                                    buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Reload failed") }.toString(),
                                )
                            }
                        }
                        call.respondText(
                            WorkflowJson.json.encodeToString(komfy.customNodeManager.listInventory()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/komfy/custom_nodes/create_script") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        val name = req["name"]?.jsonPrimitive?.contentOrNull ?: ""
                        val res = komfy.customNodeManager.createScriptTemplate(name)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Create failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(komfy.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }
                    post("/komfy/custom_nodes/install") {
                        val multipart = call.receiveMultipart()
                        var uploadedName = ""
                        var uploadedBytes: ByteArray? = null
                        multipart.forEachPart { part ->
                            if (part is PartData.FileItem) {
                                uploadedName = part.originalFileName ?: ""
                                uploadedBytes = part.provider().toByteArray()
                            }
                            part.dispose()
                        }
                        val bytes = uploadedBytes
                        if (uploadedName.isBlank() || bytes == null) {
                            return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing plugin file"}""")
                        }
                        val res = komfy.customNodeManager.installPackFile(uploadedName, bytes)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Install failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(komfy.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }
                    post("/komfy/custom_nodes/delete") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        val id = req["id"]?.jsonPrimitive?.contentOrNull
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing id"}""")
                        val res = komfy.customNodeManager.deletePack(id)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Delete failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(komfy.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }

                    // ---- Model Paths Status & Rescan ----
                    fun buildModelPathsStatus(): ModelPathsStatusDto = ModelPathsStatusDto(
                        komfyRootDir = FolderPaths.komfyRootDir.canonicalPath,
                        comfyUiDir = FolderPaths.comfyUiDir.absolutePath,
                        comfyUiExists = FolderPaths.comfyUiDir.isDirectory,
                        autoDetectLocalComfyUi = KomfyRuntimeSettings.autoDetectLocalComfyUi,
                        outputDir = FolderPaths.outputDir.canonicalPath,
                        inputDir = FolderPaths.inputDir.canonicalPath,
                        roots = KomfyRuntimeSettings.modelRoots.map { entry ->
                            val resolved = FolderPaths.expandUserPath(entry.path)
                            ModelRootStatusDto(
                                path = entry.path,
                                resolvedPath = resolved.absolutePath,
                                format = ModelRootFormat.fromString(entry.format).name,
                                enabled = entry.enabled,
                                exists = resolved.isDirectory,
                                label = entry.label,
                            )
                        },
                        folderCounts = FolderPaths.getFolderCounts(),
                    )
                    get("/komfy/model_paths") {
                        call.respondText(
                            WorkflowJson.json.encodeToString(buildModelPathsStatus()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/komfy/rescan_models") {
                        FolderPaths.reloadPaths()
                        call.respondText(
                            WorkflowJson.json.encodeToString(buildModelPathsStatus()),
                            ContentType.Application.Json,
                        )
                    }

                    // ---- Runtime Settings (Latent preview, default attention backend, UI prefs) ----
                    get("/komfy/settings") {
                        call.respondText(
                            WorkflowJson.json.encodeToString(KomfyRuntimeSettings.toDto()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/komfy/settings") {
                        val raw = call.receiveText()
                        val dto = WorkflowJson.json.decodeFromString<KomfySettingsDto>(raw)
                        komfy.savePersistedSettings(dto)
                        call.respondText(
                            WorkflowJson.json.encodeToString(KomfyRuntimeSettings.toDto()),
                            ContentType.Application.Json,
                        )
                    }

                    // ---- In-UI Workflow Library (KomfyUI + local ComfyUI user/default/workflows) ----
                    get("/komfy/workflows") {
                        val items = LinkedHashMap<String, JsonObject>()
                        // Also surface any existing ComfyUI workflows if present
                        val comfyWfDir = File(FolderPaths.comfyUiDir, "user/default/workflows")
                        if (comfyWfDir.isDirectory) {
                            comfyWfDir.listFiles()?.filter { it.isFile && !it.name.startsWith(".") && it.extension.equals("json", true) }
                                ?.sortedBy { it.name.lowercase() }
                                ?.forEach { f ->
                                    items[f.name] = buildJsonObject {
                                        put("name", f.name)
                                        put("source", "comfyui")
                                        put("modified", f.lastModified())
                                        put("size", f.length())
                                    }
                                }
                        }
                        komfy.workflowsDir.listFiles()?.filter { it.isFile && !it.name.startsWith(".") && it.extension.equals("json", true) }
                            ?.sortedBy { it.name.lowercase() }
                            ?.forEach { f ->
                                items[f.name] = buildJsonObject {
                                    put("name", f.name)
                                    put("source", "komfyui")
                                    put("modified", f.lastModified())
                                    put("size", f.length())
                                }
                            }
                        val arr = buildJsonArray { items.values.forEach { add(it) } }
                        call.respondText(arr.toString(), ContentType.Application.Json)
                    }

                    get("/komfy/workflows/{name}") {
                        val rawName = call.parameters["name"] ?: return@get call.respond(HttpStatusCode.BadRequest)
                        val safe = sanitizeWorkflowFilename(rawName)
                        val local = File(komfy.workflowsDir, safe)
                        val comfyFallback = File(FolderPaths.comfyUiDir, "user/default/workflows/$safe")
                        val file = when {
                            local.isFile -> local
                            comfyFallback.isFile -> comfyFallback
                            else -> return@get call.respond(HttpStatusCode.NotFound)
                        }
                        call.respondText(file.readText(), ContentType.Application.Json)
                    }

                    post("/komfy/workflows/{name}") {
                        val rawName = call.parameters["name"] ?: return@post call.respond(HttpStatusCode.BadRequest)
                        val safe = sanitizeWorkflowFilename(rawName)
                        val body = call.receiveText()
                        komfy.workflowsDir.mkdirs()
                        val target = File(komfy.workflowsDir, safe)
                        target.writeText(body)
                        call.respondText(
                            buildJsonObject { put("saved", safe) }.toString(),
                            ContentType.Application.Json,
                        )
                    }

                    delete("/komfy/workflows/{name}") {
                        val rawName = call.parameters["name"] ?: return@delete call.respond(HttpStatusCode.BadRequest)
                        val safe = sanitizeWorkflowFilename(rawName)
                        val target = File(komfy.workflowsDir, safe)
                        if (target.isFile) target.delete()
                        call.respondText(
                            buildJsonObject { put("deleted", safe) }.toString(),
                            ContentType.Application.Json,
                        )
                    }
                }
            }
        }
    }
}

private fun sanitizeWorkflowFilename(raw: String): String {
    val base = File(raw).name.replace(Regex("[^a-zA-Z0-9._\\- ()]"), "_").ifBlank { "workflow.json" }
    return if (base.endsWith(".json", ignoreCase = true)) base else "$base.json"
}
