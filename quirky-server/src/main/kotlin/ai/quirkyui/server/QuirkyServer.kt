package ai.quirkyui.server

import ai.quirkyui.core.*
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.builtin.ModelCache
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.torch.AimdoManager
import ai.quirkyui.torch.GgufFile
import ai.quirkyui.torch.SafetensorsFile
import ai.quirkyui.torch.TorchRuntime
import ai.quirkyui.torch.VramCoordinator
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
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.io.File
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlin.time.Duration.Companion.seconds

/**
 * ComfyUI-compatible HTTP REST + WebSocket server built on Ktor Netty.
 * Runs either embedded inside the QuirkyUI desktop app OR standalone (`--headless`).
 */
class QuirkyServer(
    val host: String = "127.0.0.1",
    val port: Int = 8189,
    val registry: NodeRegistry = NodeRegistry().also { BuiltinNodes.registerAll(it) },
    val customNodeManager: CustomNodeManager = CustomNodeManager(registry),
    val loadCustomNodes: Boolean = true,
) : AutoCloseable {
    private val logger = LoggerFactory.getLogger(QuirkyServer::class.java)
    private val sessions = ConcurrentHashMap<String, DefaultWebSocketServerSession>()
    private val sessionFeatureFlags = ConcurrentHashMap<String, JsonObject>()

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

        override suspend fun sendBinaryPreviewWithMetadata(
            jpegBytes: ByteArray,
            metadata: JsonObject,
            targetClientId: String?,
        ) {
            val targetEntries = if (targetClientId != null && sessions.containsKey(targetClientId)) {
                listOfNotNull(sessions[targetClientId]?.let { targetClientId to it })
            } else {
                sessions.entries.map { it.key to it.value }
            }
            val metaBytes = metadata.toString().toByteArray(Charsets.UTF_8)
            val rawJpeg = if (jpegBytes.size > 8) jpegBytes.copyOfRange(8, jpegBytes.size) else jpegBytes
            val withMetaBuf = java.io.ByteArrayOutputStream(8 + metaBytes.size + rawJpeg.size).apply {
                java.io.DataOutputStream(this).use { dos ->
                    dos.writeInt(4) // ComfyUI BinaryEventTypes.PREVIEW_IMAGE_WITH_METADATA
                    dos.writeInt(metaBytes.size)
                    dos.write(metaBytes)
                    dos.write(rawJpeg)
                }
            }.toByteArray()

            for ((sid, s) in targetEntries) {
                val wantsMeta = sessionFeatureFlags[sid]?.get("supports_preview_metadata")?.jsonPrimitive?.booleanOrNull == true
                try {
                    s.send(Frame.Binary(true, if (wantsMeta) withMetaBuf else jpegBytes))
                } catch (_: Throwable) {
                }
            }
        }
    }

    val engine = ExecutionEngine(registry)
    val queue = PromptQueue(engine, broadcaster)
    private val serverScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val wsBridge = object : PluginWsBridge {
        override suspend fun sendJson(type: String, data: JsonObject, targetClientId: String?) {
            broadcaster.sendJson(type, data, targetClientId)
        }

        override fun sendJsonAsync(type: String, data: JsonObject, targetClientId: String?) {
            serverScope.launch { broadcaster.sendJson(type, data, targetClientId) }
        }
    }

    init {
        PluginServerRegistry.setWsBridge(wsBridge)
    }

    val userDir: File = File(FolderPaths.quirkyRootDir, "user/default").also { it.mkdirs() }
    val workflowsDir: File = File(userDir, "workflows").also { it.mkdirs() }
    val settingsFile: File = File(userDir, "quirky_settings.json")
    val comfyUserSettingsFile: File = File(userDir, "comfy.settings.json")

    private var serverEngine: EmbeddedServer<NettyApplicationEngine, NettyApplicationEngine.Configuration>? = null

    fun loadPersistedSettings() {
        if (settingsFile.isFile) {
            runCatching {
                val dto = WorkflowJson.json.decodeFromString<QuirkySettingsDto>(settingsFile.readText())
                QuirkyRuntimeSettings.apply(dto)
            }.onFailure { logger.warn("Failed to load {}: {}", settingsFile, it.message) }
        }
    }

    fun savePersistedSettings(dto: QuirkySettingsDto) {
        QuirkyRuntimeSettings.apply(dto)
        runCatching {
            settingsFile.parentFile?.mkdirs()
            settingsFile.writeText(WorkflowJson.json.encodeToString(dto))
        }.onFailure { logger.warn("Failed to save {}: {}", settingsFile, it.message) }
    }

    fun start(wait: Boolean = false) {
        loadPersistedSettings()
        if (TorchRuntime.cudaAvailable) {
            AimdoManager.init(0, simpleVramHeadroomBytes = QuirkyRuntimeSettings.aimdoHeadroomMb.toLong() * 1024L * 1024L)
        }
        if (loadCustomNodes) {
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
        } else {
            logger.info("Custom nodes disabled (--disable-custom-nodes); {} built-in nodes registered", registry.all().size)
        }
        val eng = embeddedServer(Netty, host = host, port = port) {
            installQuirkyModule(this, this@QuirkyServer)
        }
        serverEngine = eng
        eng.start(wait = wait)
        logger.info("QuirkyUI server listening at http://{}:{}", host, port)
    }

    override fun close() {
        PluginServerRegistry.setWsBridge(null)
        serverScope.cancel()
        serverEngine?.stop(500, 1500)
        serverEngine = null
        queue.close()
        customNodeManager.close()
    }

    companion object {
        fun installQuirkyModule(application: Application, quirky: QuirkyServer) {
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
                            "QuirkyUI Kotlin Server (ComfyUI API compatible) — ${quirky.registry.all().size} nodes loaded",
                            ContentType.Text.Plain,
                        )
                    }

                    // ---- WebSocket ----
                    webSocket("/ws") {
                        val sid = call.request.queryParameters["clientId"]?.takeIf { it.isNotBlank() }
                            ?: UUID.randomUUID().toString()
                        quirky.sessions[sid] = this
                        try {
                            val initMsg = buildJsonObject {
                                put("type", "status")
                                put("data", quirky.queue.getStatusJson(sid))
                            }.toString()
                            send(Frame.Text(initMsg))
                            val flagsMsg = buildJsonObject {
                                put("type", "feature_flags")
                                put("data", serverFeatureFlagsJson())
                            }.toString()
                            send(Frame.Text(flagsMsg))
                            for (frame in incoming) {
                                if (frame is Frame.Text) {
                                    runCatching {
                                        val msg = WorkflowJson.json.parseToJsonElement(frame.readText()).jsonObject
                                        if (msg["type"]?.jsonPrimitive?.contentOrNull == "feature_flags") {
                                            msg["data"]?.jsonObject?.let { quirky.sessionFeatureFlags[sid] = it }
                                        }
                                    }
                                }
                            }
                        } finally {
                            quirky.sessions.remove(sid)
                            quirky.sessionFeatureFlags.remove(sid)
                        }
                    }

                    // Mount all standard ComfyUI endpoints at BOTH root `/` AND `/api/*` for full v1/v2 client compatibility!
                    registerStandardComfyRoutes(quirky)
                    route("/api") {
                        registerStandardComfyRoutes(quirky)
                    }

                    post("/quirky/reload_custom_nodes") {
                        val reports = quirky.customNodeManager.loadAll()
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
                            put("total_nodes", quirky.registry.all().size)
                        }
                        call.respondText(resp.toString(), ContentType.Application.Json)
                    }

                    // ---- Custom Node Pack Manager API ----
                    get("/quirky/custom_nodes") {
                        call.respondText(
                            WorkflowJson.json.encodeToString(quirky.customNodeManager.listInventory()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/quirky/custom_nodes/toggle") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        val id = req["id"]?.jsonPrimitive?.contentOrNull
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing id"}""")
                        val enabled = req["enabled"]?.jsonPrimitive?.booleanOrNull
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing enabled"}""")
                        val res = quirky.customNodeManager.setPackEnabled(id, enabled)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Toggle failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(quirky.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }
                    post("/quirky/custom_nodes/reload") {
                        val raw = call.receiveText()
                        val id = if (raw.isNotBlank()) {
                            runCatching { WorkflowJson.json.parseToJsonElement(raw).jsonObject["id"]?.jsonPrimitive?.contentOrNull }.getOrNull()
                        } else null
                        if (id.isNullOrBlank()) {
                            quirky.customNodeManager.loadAll()
                        } else {
                            val res = quirky.customNodeManager.reloadPack(id)
                            if (res.isFailure) {
                                return@post call.respond(
                                    HttpStatusCode.BadRequest,
                                    buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Reload failed") }.toString(),
                                )
                            }
                        }
                        call.respondText(
                            WorkflowJson.json.encodeToString(quirky.customNodeManager.listInventory()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/quirky/custom_nodes/create_script") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        val name = req["name"]?.jsonPrimitive?.contentOrNull ?: ""
                        val res = quirky.customNodeManager.createScriptTemplate(name)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Create failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(quirky.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }
                    post("/quirky/custom_nodes/install") {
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
                        val res = quirky.customNodeManager.installPackFile(uploadedName, bytes)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Install failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(quirky.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }
                    post("/quirky/custom_nodes/install_url") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        val url = req["url"]?.jsonPrimitive?.contentOrNull?.trim()
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing url"}""")
                        val res = quirky.customNodeManager.installFromUrl(url)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Install from URL failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(quirky.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }
                    post("/quirky/custom_nodes/delete") {
                        val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                        val id = req["id"]?.jsonPrimitive?.contentOrNull
                            ?: return@post call.respond(HttpStatusCode.BadRequest, """{"error":"Missing id"}""")
                        val res = quirky.customNodeManager.deletePack(id)
                        if (res.isFailure) {
                            call.respond(HttpStatusCode.BadRequest, buildJsonObject { put("error", res.exceptionOrNull()?.message ?: "Delete failed") }.toString())
                        } else {
                            call.respondText(
                                WorkflowJson.json.encodeToString(quirky.customNodeManager.listInventory()),
                                ContentType.Application.Json,
                            )
                        }
                    }

                    // ---- Model Paths Status & Rescan ----
                    fun buildModelPathsStatus(): ModelPathsStatusDto = ModelPathsStatusDto(
                        quirkyRootDir = FolderPaths.quirkyRootDir.canonicalPath,
                        comfyUiDir = FolderPaths.comfyUiDir.absolutePath,
                        comfyUiExists = FolderPaths.comfyUiDir.isDirectory,
                        autoDetectLocalComfyUi = QuirkyRuntimeSettings.autoDetectLocalComfyUi,
                        outputDir = FolderPaths.outputDir.canonicalPath,
                        inputDir = FolderPaths.inputDir.canonicalPath,
                        roots = QuirkyRuntimeSettings.modelRoots.map { entry ->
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
                    get("/quirky/model_paths") {
                        call.respondText(
                            WorkflowJson.json.encodeToString(buildModelPathsStatus()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/quirky/rescan_models") {
                        FolderPaths.reloadPaths()
                        call.respondText(
                            WorkflowJson.json.encodeToString(buildModelPathsStatus()),
                            ContentType.Application.Json,
                        )
                    }

                    // ---- Runtime Settings (Latent preview, default attention backend, UI prefs) ----
                    get("/quirky/settings") {
                        call.respondText(
                            WorkflowJson.json.encodeToString(QuirkyRuntimeSettings.toDto()),
                            ContentType.Application.Json,
                        )
                    }
                    post("/quirky/settings") {
                        val raw = call.receiveText()
                        val dto = WorkflowJson.json.decodeFromString<QuirkySettingsDto>(raw)
                        quirky.savePersistedSettings(dto)
                        call.respondText(
                            WorkflowJson.json.encodeToString(QuirkyRuntimeSettings.toDto()),
                            ContentType.Application.Json,
                        )
                    }

                    // ---- In-UI Workflow Library (QuirkyUI + local ComfyUI user/default/workflows) ----
                    get("/quirky/workflows") {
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
                        quirky.workflowsDir.listFiles()?.filter { it.isFile && !it.name.startsWith(".") && it.extension.equals("json", true) }
                            ?.sortedBy { it.name.lowercase() }
                            ?.forEach { f ->
                                items[f.name] = buildJsonObject {
                                    put("name", f.name)
                                    put("source", "quirkyui")
                                    put("modified", f.lastModified())
                                    put("size", f.length())
                                }
                            }
                        val arr = buildJsonArray { items.values.forEach { add(it) } }
                        call.respondText(arr.toString(), ContentType.Application.Json)
                    }

                    get("/quirky/workflows/{name}") {
                        val rawName = call.parameters["name"] ?: return@get call.respond(HttpStatusCode.BadRequest)
                        val safe = sanitizeWorkflowFilename(rawName)
                        val local = File(quirky.workflowsDir, safe)
                        val comfyFallback = File(FolderPaths.comfyUiDir, "user/default/workflows/$safe")
                        val file = when {
                            local.isFile -> local
                            comfyFallback.isFile -> comfyFallback
                            else -> return@get call.respond(HttpStatusCode.NotFound)
                        }
                        call.respondText(file.readText(), ContentType.Application.Json)
                    }

                    post("/quirky/workflows/{name}") {
                        val rawName = call.parameters["name"] ?: return@post call.respond(HttpStatusCode.BadRequest)
                        val safe = sanitizeWorkflowFilename(rawName)
                        val body = call.receiveText()
                        quirky.workflowsDir.mkdirs()
                        val target = File(quirky.workflowsDir, safe)
                        target.writeText(body)
                        call.respondText(
                            buildJsonObject { put("saved", safe) }.toString(),
                            ContentType.Application.Json,
                        )
                    }

                    delete("/quirky/workflows/{name}") {
                        val rawName = call.parameters["name"] ?: return@delete call.respond(HttpStatusCode.BadRequest)
                        val safe = sanitizeWorkflowFilename(rawName)
                        val target = File(quirky.workflowsDir, safe)
                        if (target.isFile) target.delete()
                        call.respondText(
                            buildJsonObject { put("deleted", safe) }.toString(),
                            ContentType.Application.Json,
                        )
                    }

                    // ---- Dynamic Custom Plugin HTTP Routes (PromptServer.instance.routes parity) ----
                    route("{...}") {
                        handle {
                            val rawPath = call.request.path()
                            val method = call.request.httpMethod.value
                            val matched = PluginServerRegistry.matchRoute(method, rawPath)
                                ?: if (rawPath.startsWith("/api/")) {
                                    PluginServerRegistry.matchRoute(method, rawPath.removePrefix("/api"))
                                } else null
                            if (matched == null) {
                                call.respond(HttpStatusCode.NotFound, """{"error":"Not found"}""")
                                return@handle
                            }
                            val (entry, pathParams) = matched
                            val queryMap = LinkedHashMap<String, List<String>>()
                            call.request.queryParameters.forEach { k, v -> queryMap[k] = v }
                            val headerMap = LinkedHashMap<String, String>()
                            call.request.headers.forEach { k, v -> headerMap[k] = v.joinToString(", ") }
                            val bodyBytes = if (method in setOf("POST", "PUT", "PATCH")) {
                                runCatching { call.receive<ByteArray>() }.getOrDefault(ByteArray(0))
                            } else ByteArray(0)
                            val req = PluginHttpRequest(
                                method = method,
                                path = rawPath,
                                pathParams = pathParams,
                                queryParams = queryMap,
                                headers = headerMap,
                                bodyBytes = bodyBytes,
                            )
                            val resp = runCatching { entry.handler(req) }.getOrElse { err ->
                                PluginHttpResponse.error(err.message ?: err.javaClass.simpleName, status = 500)
                            }
                            for ((hk, hv) in resp.headers) {
                                call.response.headers.append(hk, hv)
                            }
                            val ct = runCatching { ContentType.parse(resp.contentType) }.getOrDefault(ContentType.Application.Json)
                            call.respondBytes(resp.bodyBytes, contentType = ct, status = HttpStatusCode.fromValue(resp.status))
                        }
                    }
                }
            }
        }

        private fun serverFeatureFlagsJson(): JsonObject = buildJsonObject {
            put("supports_preview_metadata", true)
            put("max_upload_size", 104857600)
            put("extension", buildJsonObject {
                put("manager", buildJsonObject { put("supports_v4", false) })
            })
            put("v2_execution", true)
            put("subgraphs", true)
        }

        private fun Route.registerStandardComfyRoutes(quirky: QuirkyServer) {
            // ---- Node Schemas (/object_info) ----
            get("/object_info") {
                call.respondText(quirky.registry.toObjectInfoJson().toString(), ContentType.Application.Json)
            }
            get("/object_info/{node_class}") {
                val cls = call.parameters["node_class"] ?: ""
                val def = quirky.registry[cls]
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
                        put("queue_remaining", quirky.queue.queueRemaining())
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

                val (queued, errors) = quirky.queue.enqueue(prompt, clientId, extraData, front)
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

            // ---- Queue, History & Jobs v2 ----
            get("/queue") {
                call.respondText(quirky.queue.getQueueJson().toString(), ContentType.Application.Json)
            }
            post("/queue") {
                val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                if (req["clear"]?.jsonPrimitive?.booleanOrNull == true) {
                    quirky.queue.clearPending()
                }
                req["delete"]?.jsonArray?.mapNotNull { it.jsonPrimitive.contentOrNull }?.let {
                    quirky.queue.deletePending(it)
                }
                call.respond(HttpStatusCode.OK)
            }

            get("/history") {
                val maxItems = call.request.queryParameters["max_items"]?.toIntOrNull() ?: 200
                call.respondText(quirky.queue.getHistoryJson(maxItems = maxItems).toString(), ContentType.Application.Json)
            }
            get("/history/{prompt_id}") {
                val pid = call.parameters["prompt_id"] ?: ""
                call.respondText(quirky.queue.getHistoryJson(promptId = pid).toString(), ContentType.Application.Json)
            }
            post("/history") {
                val req = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                if (req["clear"]?.jsonPrimitive?.booleanOrNull == true) {
                    quirky.queue.clearHistory()
                }
                req["delete"]?.jsonArray?.mapNotNull { it.jsonPrimitive.contentOrNull }?.let {
                    quirky.queue.deleteHistory(it)
                }
                call.respond(HttpStatusCode.OK)
            }

            get("/jobs") {
                val statusFilter = call.request.queryParameters["status"]
                val limit = call.request.queryParameters["limit"]?.toIntOrNull()?.coerceIn(1, 500) ?: 50
                call.respondText(quirky.queue.getJobsJson(statusFilter, limit).toString(), ContentType.Application.Json)
            }
            get("/jobs/{job_id}") {
                val jobId = call.parameters["job_id"] ?: return@get call.respond(HttpStatusCode.BadRequest)
                val job = quirky.queue.getJobByIdJson(jobId)
                    ?: return@get call.respond(HttpStatusCode.NotFound, """{"error":"Job not found"}""")
                call.respondText(job.toString(), ContentType.Application.Json)
            }

            // ---- Images (/view with preview & channel transforms, /upload/image, /upload/mask) ----
            get("/view") {
                val filename = call.request.queryParameters["filename"]
                    ?: return@get call.respond(HttpStatusCode.BadRequest, "Missing filename")
                val subfolder = call.request.queryParameters["subfolder"] ?: ""
                val type = call.request.queryParameters["type"] ?: "output"
                val previewParam = call.request.queryParameters["preview"]
                val channelParam = call.request.queryParameters["channel"]?.lowercase()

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

                if (channelParam == "rgb" || channelParam == "a" || !previewParam.isNullOrBlank()) {
                    val img = runCatching { javax.imageio.ImageIO.read(file) }.getOrNull()
                    if (img != null) {
                        val processed = when (channelParam) {
                            "rgb" -> {
                                val rgb = java.awt.image.BufferedImage(img.width, img.height, java.awt.image.BufferedImage.TYPE_INT_RGB)
                                val g = rgb.createGraphics()
                                g.drawImage(img, 0, 0, null)
                                g.dispose()
                                rgb
                            }
                            "a" -> {
                                val alphaImg = java.awt.image.BufferedImage(img.width, img.height, java.awt.image.BufferedImage.TYPE_INT_RGB)
                                val hasAlpha = img.colorModel.hasAlpha()
                                for (y in 0 until img.height) for (x in 0 until img.width) {
                                    val a = if (hasAlpha) (img.getRGB(x, y) ushr 24) and 0xFF else 255
                                    alphaImg.setRGB(x, y, (a shl 16) or (a shl 8) or a)
                                }
                                alphaImg
                            }
                            else -> img
                        }
                        if (!previewParam.isNullOrBlank()) {
                            val parts = previewParam.split(';')
                            val quality = (parts.getOrNull(1)?.toIntOrNull() ?: parts.getOrNull(0)?.toIntOrNull() ?: 85).coerceIn(20, 100) / 100f
                            val rgbForJpeg = if (processed.type == java.awt.image.BufferedImage.TYPE_INT_RGB) {
                                processed
                            } else {
                                java.awt.image.BufferedImage(processed.width, processed.height, java.awt.image.BufferedImage.TYPE_INT_RGB).also { dst ->
                                    val g = dst.createGraphics()
                                    g.color = java.awt.Color(24, 24, 28)
                                    g.fillRect(0, 0, processed.width, processed.height)
                                    g.drawImage(processed, 0, 0, null)
                                    g.dispose()
                                }
                            }
                            val jpeg = ImageCodec.encodeJpegPreview(rgbForJpeg, quality = quality, maxSize = 1024)
                            return@get call.respondBytes(jpeg, ContentType.Image.JPEG)
                        } else {
                            val baos = java.io.ByteArrayOutputStream()
                            javax.imageio.ImageIO.write(processed, "png", baos)
                            return@get call.respondBytes(baos.toByteArray(), ContentType.Image.PNG)
                        }
                    }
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

            // ---- Models, Metadata & Capabilities ----
            get("/features") {
                call.respondText(serverFeatureFlagsJson().toString(), ContentType.Application.Json)
            }
            get("/models") {
                val arr = buildJsonArray { FolderPaths.getFolderNames().forEach { add(it) } }
                call.respondText(arr.toString(), ContentType.Application.Json)
            }
            get("/models/{folder}") {
                val folder = call.parameters["folder"] ?: ""
                val arr = buildJsonArray { FolderPaths.listFiles(folder).forEach { add(it) } }
                call.respondText(arr.toString(), ContentType.Application.Json)
            }
            get("/view_metadata/{folder_name}") {
                val folder = call.parameters["folder_name"] ?: return@get call.respond(HttpStatusCode.BadRequest)
                val filename = call.request.queryParameters["filename"] ?: return@get call.respond(HttpStatusCode.BadRequest)
                val file = FolderPaths.resolveFile(folder, filename)
                    ?: return@get call.respond(HttpStatusCode.NotFound, "{}")
                val metaJson = runCatching {
                    when {
                        GgufFile.isGgufFile(file) -> {
                            val (meta, _) = GgufFile.inspectKeys(file)
                            buildJsonObject {
                                meta.forEach { (k, v) -> if (v != null) put(k, v.toString()) }
                            }
                        }
                        file.extension.equals("safetensors", ignoreCase = true) -> {
                            val (meta, _) = SafetensorsFile.inspectKeys(file)
                            buildJsonObject { meta.forEach { (k, v) -> put(k, v) } }
                        }
                        else -> JsonObject(emptyMap())
                    }
                }.getOrDefault(JsonObject(emptyMap()))
                call.respondText(metaJson.toString(), ContentType.Application.Json)
            }
            get("/embeddings") {
                val arr = buildJsonArray { FolderPaths.listFiles("embeddings").forEach { add(it) } }
                call.respondText(arr.toString(), ContentType.Application.Json)
            }
            get("/extensions") {
                call.respondText("[]", ContentType.Application.Json)
            }

            // ---- Standard ComfyUI Users, Userdata & Settings API ----
            get("/users") {
                val body = buildJsonObject {
                    put("storage", "server")
                    put("migrated", true)
                    put("users", buildJsonObject { put("default", "default") })
                }
                call.respondText(body.toString(), ContentType.Application.Json)
            }
            get("/userdata") {
                val subDir = call.request.queryParameters["dir"]?.trim()?.replace('\\', '/')?.trim('/') ?: ""
                val recurse = call.request.queryParameters["recurse"]?.equals("true", ignoreCase = true) == true
                val fullInfo = call.request.queryParameters["full_info"]?.equals("true", ignoreCase = true) == true
                val safeSub = subDir.split('/').filter { it.isNotBlank() && it != "." && it != ".." }.joinToString("/")
                val root = if (safeSub.isNotEmpty()) File(quirky.userDir, safeSub) else quirky.userDir
                val files = if (root.isDirectory) {
                    val seq = if (recurse) root.walkTopDown().filter { it.isFile } else root.listFiles()?.asSequence()?.filter { it.isFile } ?: emptySequence()
                    seq.sortedBy { it.relativeTo(root).path.lowercase() }.toList()
                } else emptyList()
                val arr = buildJsonArray {
                    for (f in files) {
                        val rel = f.relativeTo(root).path.replace('\\', '/')
                        if (fullInfo) {
                            add(buildJsonObject {
                                put("path", rel)
                                put("size", f.length())
                                put("modified", f.lastModified())
                            })
                        } else {
                            add(rel)
                        }
                    }
                }
                call.respondText(arr.toString(), ContentType.Application.Json)
            }
            get("/userdata/{path...}") {
                val parts = call.parameters.getAll("path").orEmpty().filter { it.isNotBlank() && it != "." && it != ".." }
                if (parts.isEmpty()) return@get call.respond(HttpStatusCode.BadRequest)
                val target = File(quirky.userDir, parts.joinToString("/")).canonicalFile
                if (!target.path.startsWith(quirky.userDir.canonicalPath) || !target.isFile) {
                    return@get call.respond(HttpStatusCode.NotFound)
                }
                call.respondFile(target)
            }
            post("/userdata/{path...}") {
                val parts = call.parameters.getAll("path").orEmpty().filter { it.isNotBlank() && it != "." && it != ".." }
                if (parts.isEmpty()) return@post call.respond(HttpStatusCode.BadRequest)
                val target = File(quirky.userDir, parts.joinToString("/")).canonicalFile
                if (!target.path.startsWith(quirky.userDir.canonicalPath)) {
                    return@post call.respond(HttpStatusCode.Forbidden)
                }
                target.parentFile?.mkdirs()
                target.writeBytes(call.receive<ByteArray>())
                call.respondText(
                    buildJsonObject { put("path", target.relativeTo(quirky.userDir).path.replace('\\', '/')) }.toString(),
                    ContentType.Application.Json,
                )
            }
            delete("/userdata/{path...}") {
                val parts = call.parameters.getAll("path").orEmpty().filter { it.isNotBlank() && it != "." && it != ".." }
                if (parts.isEmpty()) return@delete call.respond(HttpStatusCode.BadRequest)
                val target = File(quirky.userDir, parts.joinToString("/")).canonicalFile
                if (!target.path.startsWith(quirky.userDir.canonicalPath) || !target.isFile) {
                    return@delete call.respond(HttpStatusCode.NotFound)
                }
                target.delete()
                call.respond(HttpStatusCode.NoContent)
            }
            get("/settings") {
                val content = if (quirky.comfyUserSettingsFile.isFile) quirky.comfyUserSettingsFile.readText() else "{}"
                call.respondText(content, ContentType.Application.Json)
            }
            post("/settings") {
                val incoming = WorkflowJson.json.parseToJsonElement(call.receiveText()).jsonObject
                val merged = LinkedHashMap<String, JsonElement>()
                if (quirky.comfyUserSettingsFile.isFile) {
                    runCatching { WorkflowJson.json.parseToJsonElement(quirky.comfyUserSettingsFile.readText()).jsonObject.forEach { (k, v) -> merged[k] = v } }
                }
                incoming.forEach { (k, v) -> merged[k] = v }
                quirky.comfyUserSettingsFile.parentFile?.mkdirs()
                quirky.comfyUserSettingsFile.writeText(JsonObject(merged).toString())
                call.respond(HttpStatusCode.OK)
            }
            get("/settings/{id}") {
                val id = call.parameters["id"] ?: return@get call.respond(HttpStatusCode.BadRequest)
                val cur = if (quirky.comfyUserSettingsFile.isFile) {
                    runCatching { WorkflowJson.json.parseToJsonElement(quirky.comfyUserSettingsFile.readText()).jsonObject }.getOrNull()
                } else null
                val v = cur?.get(id) ?: JsonNull
                call.respondText(v.toString(), ContentType.Application.Json)
            }
            post("/settings/{id}") {
                val id = call.parameters["id"] ?: return@post call.respond(HttpStatusCode.BadRequest)
                val value = WorkflowJson.json.parseToJsonElement(call.receiveText())
                val merged = LinkedHashMap<String, JsonElement>()
                if (quirky.comfyUserSettingsFile.isFile) {
                    runCatching { WorkflowJson.json.parseToJsonElement(quirky.comfyUserSettingsFile.readText()).jsonObject.forEach { (k, v) -> merged[k] = v } }
                }
                merged[id] = value
                quirky.comfyUserSettingsFile.parentFile?.mkdirs()
                quirky.comfyUserSettingsFile.writeText(JsonObject(merged).toString())
                call.respond(HttpStatusCode.OK)
            }

            // ---- Internal Introspection Endpoints ----
            get("/internal/logs") {
                val text = quirky.queue.recentLogs().joinToString("\n") { (ts, m) -> "[$ts] $m" }
                call.respondText(text, ContentType.Text.Plain)
            }
            get("/internal/logs/raw") {
                val body = buildJsonObject {
                    put("entries", buildJsonArray {
                        for ((ts, m) in quirky.queue.recentLogs()) {
                            add(buildJsonObject { put("t", ts.toString()); put("m", m) })
                        }
                    })
                    put("size", buildJsonObject { put("cols", 120); put("rows", 40) })
                }
                call.respondText(body.toString(), ContentType.Application.Json)
            }
            get("/internal/folder_paths") {
                val body = buildJsonObject {
                    for (folder in FolderPaths.getFolderNames()) {
                        put(folder, buildJsonArray {
                            FolderPaths.getFolderPaths(folder).forEach { add(it.absolutePath) }
                        })
                    }
                }
                call.respondText(body.toString(), ContentType.Application.Json)
            }
            get("/internal/files/{directory_type}") {
                val dirType = call.parameters["directory_type"]?.lowercase() ?: "output"
                val dir = when (dirType) {
                    "input" -> FolderPaths.inputDir
                    "temp" -> FolderPaths.tempDir
                    else -> FolderPaths.outputDir
                }
                val files = dir.listFiles()?.filter { it.isFile }?.sortedByDescending { it.lastModified() }.orEmpty()
                val arr = buildJsonArray { files.forEach { add(it.name) } }
                call.respondText(arr.toString(), ContentType.Application.Json)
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
                        put("quirkyui_version", "0.1.0")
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
                quirky.queue.interruptCurrent()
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
                    quirky.engine.clearCache()
                    TorchRuntime.emptyCache()
                }
                call.respond(HttpStatusCode.OK)
            }
        }
    }
}

private fun sanitizeWorkflowFilename(raw: String): String {
    val base = File(raw).name.replace(Regex("[^a-zA-Z0-9._\\- ()]"), "_").ifBlank { "workflow.json" }
    return if (base.endsWith(".json", ignoreCase = true)) base else "$base.json"
}
