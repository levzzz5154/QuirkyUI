package ai.quirkyui.ui.client

import ai.quirkyui.core.CustomNodesInventoryDto
import ai.quirkyui.core.QuirkySettingsDto
import ai.quirkyui.core.ModelPathsStatusDto
import ai.quirkyui.core.PromptGraph
import ai.quirkyui.core.WorkflowJson
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.toComposeImageBitmap
import io.ktor.client.*
import io.ktor.client.engine.cio.*
import io.ktor.client.plugins.contentnegotiation.*
import io.ktor.client.plugins.websocket.*
import io.ktor.client.request.*
import io.ktor.client.request.forms.*
import io.ktor.client.statement.*
import io.ktor.http.*
import io.ktor.serialization.kotlinx.json.*
import io.ktor.websocket.*
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.serialization.json.*
import org.jetbrains.skia.Image as SkiaImage
import org.slf4j.LoggerFactory
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID

data class RemoteInputDef(
    val name: String,
    val type: String,
    val required: Boolean,
    val isWidget: Boolean,
    val comboOptions: List<String> = emptyList(),
    val defaultValue: JsonElement? = null,
    val min: Double? = null,
    val max: Double? = null,
    val step: Double? = null,
    val multiline: Boolean = false,
    val controlAfterGenerate: Boolean = false,
    val tooltip: String? = null,
    val forceInput: Boolean = false,
    val defaultInput: Boolean = false,
    val display: String? = null,
    val placeholder: String? = null,
    val labelOn: String? = null,
    val labelOff: String? = null,
    val imageUpload: Boolean = false,
    val audioUpload: Boolean = false,
    val advanced: Boolean = false,
    val allowedTypes: List<String> = emptyList(),
    val matchGroup: String? = null,
    val isAutogrow: Boolean = false,
    val autogrowPrefix: String? = null,
    val autogrowMin: Int = 1,
    val autogrowMax: Int = 16,
    val autogrowValueType: String? = null,
    val dynamicComboOptions: Map<String, List<RemoteInputDef>> = emptyMap(),
)

data class RemoteOutputDef(
    val name: String,
    val type: String,
    val tooltip: String? = null,
    val matchGroup: String? = null,
)

data class RemoteNodeSchema(
    val classType: String,
    val displayName: String,
    val category: String,
    val description: String,
    val isOutputNode: Boolean,
    val inputs: List<RemoteInputDef>,
    val outputs: List<RemoteOutputDef>,
    val deprecated: Boolean = false,
    val experimental: Boolean = false,
    val searchAliases: List<String> = emptyList(),
    val acceptAllInputs: Boolean = false,
) {
    fun linkInputs(): List<RemoteInputDef> = inputs.filter { !it.isWidget }
    fun widgetInputs(): List<RemoteInputDef> = inputs.filter { it.isWidget }
}

data class SavedWorkflowEntry(
    val name: String,
    val source: String = "quirkyui",
    val modified: Long = 0L,
    val size: Long = 0L,
)

data class SystemStatsInfo(
    val deviceName: String = "CPU",
    val vramTotalMb: Long = 0,
    val vramFreeMb: Long = 0,
    val aimdoActive: Boolean = false,
    val serverLabel: String = "Disconnected",
)

data class HistoryItemSummary(
    val promptId: String,
    val status: String,
    val images: List<ImageRef>,
)

data class ImageRef(
    val filename: String,
    val subfolder: String = "",
    val type: String = "output",
)

data class QueueJobSummary(
    val promptId: String,
    val number: Int,
    val running: Boolean,
)

data class QueueSnapshot(
    val running: List<QueueJobSummary> = emptyList(),
    val pending: List<QueueJobSummary> = emptyList(),
) {
    val totalCount: Int get() = running.size + pending.size
}

sealed class ServerEvent {
    data class Connected(val url: String) : ServerEvent()
    data class Disconnected(val reason: String) : ServerEvent()
    data class QueueStatus(val remaining: Int) : ServerEvent()
    data class ExecutionStart(val promptId: String) : ServerEvent()
    data class Executing(val promptId: String, val nodeId: String?) : ServerEvent()
    data class ExecutionCached(val promptId: String, val nodeIds: List<String>) : ServerEvent()
    data class NodeTiming(val nodeId: String, val elapsedMs: Long, val cached: Boolean) : ServerEvent()
    data class Progress(val promptId: String, val nodeId: String?, val value: Int, val max: Int) : ServerEvent()
    data class PreviewFrame(val bitmap: ImageBitmap, val nodeId: String? = null) : ServerEvent()
    data class Executed(
        val promptId: String,
        val nodeId: String,
        val images: List<ImageRef>,
        val rawOutput: JsonObject? = null,
    ) : ServerEvent()
    data class ExecutionError(val nodeId: String?, val nodeType: String?, val message: String) : ServerEvent()
    data class ExecutionSuccess(val promptId: String) : ServerEvent()
    data class CustomEvent(val type: String, val data: JsonObject) : ServerEvent()
}

/**
 * ComfyUI-compatible HTTP + WebSocket client.
 * Works seamlessly against QuirkyUI's embedded Ktor server AND vanilla Python ComfyUI (e.g. `127.0.0.1:8188`).
 */
class QuirkyApiClient(
    @Volatile var baseUrl: String = "http://127.0.0.1:8189",
) : AutoCloseable {
    private val logger = LoggerFactory.getLogger(QuirkyApiClient::class.java)
    val clientId: String = UUID.randomUUID().toString()

    private val http = HttpClient(CIO) {
        install(ContentNegotiation) { json(WorkflowJson.json) }
        install(WebSockets)
        engine {
            requestTimeout = 30_000
        }
    }

    private fun cleanBase(): String = baseUrl.trimEnd('/')

    private fun wsUrl(): String {
        val base = cleanBase()
        val wsBase = when {
            base.startsWith("https://") -> "wss://" + base.removePrefix("https://")
            base.startsWith("http://") -> "ws://" + base.removePrefix("http://")
            else -> "ws://$base"
        }
        return "$wsBase/ws?clientId=$clientId"
    }

    suspend fun fetchObjectInfo(): Map<String, RemoteNodeSchema> {
        val resp = http.get("${cleanBase()}/object_info")
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) {
            error("GET /object_info failed (${resp.status.value}): ${text.take(240)}")
        }
        return parseObjectInfoJson(text)
    }

    internal fun parseObjectInfoJson(text: String): Map<String, RemoteNodeSchema> {
        val root = WorkflowJson.json.parseToJsonElement(text) as? JsonObject
            ?: error("GET /object_info did not return a JSON object")
        val out = LinkedHashMap<String, RemoteNodeSchema>(root.size)
        for ((cls, el) in root) {
            runCatching {
                val obj = el as? JsonObject ?: return@runCatching
                val displayName = (obj["display_name"] as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() } ?: cls
                val category = (obj["category"] as? JsonPrimitive)?.contentOrNull ?: "misc"
                val desc = (obj["description"] as? JsonPrimitive)?.contentOrNull ?: ""
                val isOut = (obj["output_node"] as? JsonPrimitive)?.booleanOrNull == true

                val inputs = mutableListOf<RemoteInputDef>()
                val inputObj = obj["input"] as? JsonObject
                fun parseInputEntry(inName: String, specEl: JsonElement, req: Boolean): RemoteInputDef? {
                    val arr = specEl as? JsonArray ?: return null
                    val first = arr.getOrNull(0) ?: return null
                    val cfg = arr.getOrNull(1) as? JsonObject
                    val tooltip = (cfg?.get("tooltip") as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
                    val forceInput = (cfg?.get("forceInput") as? JsonPrimitive)?.booleanOrNull == true
                    val defaultInput = (cfg?.get("defaultInput") as? JsonPrimitive)?.booleanOrNull == true
                    val display = (cfg?.get("display") as? JsonPrimitive)?.contentOrNull
                    val placeholder = (cfg?.get("placeholder") as? JsonPrimitive)?.contentOrNull
                    val labelOn = (cfg?.get("label_on") as? JsonPrimitive)?.contentOrNull
                    val labelOff = (cfg?.get("label_off") as? JsonPrimitive)?.contentOrNull
                    val imageUpload = (cfg?.get("image_upload") as? JsonPrimitive)?.booleanOrNull == true
                    val audioUpload = (cfg?.get("audio_upload") as? JsonPrimitive)?.booleanOrNull == true
                    val advanced = (cfg?.get("advanced") as? JsonPrimitive)?.booleanOrNull == true
                    val matchGroup = (cfg?.get("match_type") as? JsonPrimitive)?.contentOrNull
                    return when (first) {
                        is JsonArray -> {
                            val opts = first.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
                            val defVal = cfg?.get("default") ?: opts.firstOrNull()?.let(::JsonPrimitive)
                            RemoteInputDef(
                                name = inName, type = "COMBO", required = req, isWidget = !forceInput,
                                comboOptions = opts, defaultValue = defVal, tooltip = tooltip,
                                forceInput = forceInput, defaultInput = defaultInput,
                                imageUpload = imageUpload, audioUpload = audioUpload, advanced = advanced,
                            )
                        }
                        is JsonPrimitive -> {
                            val typeStr = first.contentOrNull ?: "*"
                            when (typeStr) {
                                "COMBO" -> {
                                    val opts = (cfg?.get("options") as? JsonArray)
                                        ?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
                                        ?: emptyList()
                                    val defVal = cfg?.get("default") ?: opts.firstOrNull()?.let(::JsonPrimitive)
                                    RemoteInputDef(
                                        name = inName, type = "COMBO", required = req, isWidget = !forceInput,
                                        comboOptions = opts, defaultValue = defVal, tooltip = tooltip,
                                        forceInput = forceInput, defaultInput = defaultInput,
                                        imageUpload = imageUpload, audioUpload = audioUpload, advanced = advanced,
                                    )
                                }
                                "COMFY_AUTOGROW_V3" -> {
                                    val tmpl = cfg?.get("template") as? JsonObject
                                    val prefix = (tmpl?.get("prefix") as? JsonPrimitive)?.contentOrNull ?: "${inName}_"
                                    val minC = (tmpl?.get("min") as? JsonPrimitive)?.intOrNull ?: 1
                                    val maxC = (tmpl?.get("max") as? JsonPrimitive)?.intOrNull ?: 16
                                    val valType = ((tmpl?.get("input") as? JsonArray)?.firstOrNull() as? JsonPrimitive)?.contentOrNull ?: "*"
                                    RemoteInputDef(
                                        name = inName, type = valType, required = req, isWidget = false,
                                        tooltip = tooltip, isAutogrow = true,
                                        autogrowPrefix = prefix, autogrowMin = minC, autogrowMax = maxC,
                                        autogrowValueType = valType,
                                    )
                                }
                                "COMFY_DYNAMICCOMBO_V3" -> {
                                    val optMap = LinkedHashMap<String, List<RemoteInputDef>>()
                                    val optArr = cfg?.get("options") as? JsonArray
                                    if (optArr != null) {
                                        for (el in optArr) {
                                            val o = el as? JsonObject ?: continue
                                            val key = (o["key"] as? JsonPrimitive)?.contentOrNull ?: continue
                                            val subInputs = mutableListOf<RemoteInputDef>()
                                            val subObj = o["inputs"] as? JsonObject
                                            (subObj?.get("required") as? JsonObject)?.forEach { (sn, sv) ->
                                                parseInputEntry(sn, sv, true)?.let(subInputs::add)
                                            }
                                            (subObj?.get("optional") as? JsonObject)?.forEach { (sn, sv) ->
                                                parseInputEntry(sn, sv, false)?.let(subInputs::add)
                                            }
                                            optMap[key] = subInputs
                                        }
                                    }
                                    val opts = optMap.keys.toList()
                                    val defVal = cfg?.get("default") ?: opts.firstOrNull()?.let(::JsonPrimitive)
                                    RemoteInputDef(
                                        name = inName, type = "COMBO", required = req, isWidget = true,
                                        comboOptions = opts, defaultValue = defVal, tooltip = tooltip,
                                        dynamicComboOptions = optMap,
                                    )
                                }
                                else -> {
                                    val explicitMulti = (cfg?.get("multi_types") as? JsonArray)
                                        ?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
                                        ?: emptyList()
                                    val allowedTypes = when {
                                        explicitMulti.size > 1 -> explicitMulti
                                        typeStr.contains(',') -> typeStr.split(',').map { it.trim() }.filter { it.isNotEmpty() }
                                        else -> emptyList()
                                    }
                                    val primaryType = allowedTypes.firstOrNull() ?: typeStr
                                    val isWidget = !forceInput && allowedTypes.isEmpty() &&
                                        primaryType in setOf("INT", "FLOAT", "STRING", "BOOLEAN")
                                    RemoteInputDef(
                                        name = inName,
                                        type = primaryType,
                                        required = req,
                                        isWidget = isWidget,
                                        defaultValue = cfg?.get("default"),
                                        min = (cfg?.get("min") as? JsonPrimitive)?.doubleOrNull,
                                        max = (cfg?.get("max") as? JsonPrimitive)?.doubleOrNull,
                                        step = (cfg?.get("step") as? JsonPrimitive)?.doubleOrNull,
                                        multiline = (cfg?.get("multiline") as? JsonPrimitive)?.booleanOrNull == true,
                                        controlAfterGenerate = (cfg?.get("control_after_generate") as? JsonPrimitive)?.booleanOrNull == true ||
                                            (primaryType == "INT" && (inName == "seed" || inName == "noise_seed")),
                                        tooltip = tooltip,
                                        forceInput = forceInput,
                                        defaultInput = defaultInput,
                                        display = display,
                                        placeholder = placeholder,
                                        labelOn = labelOn,
                                        labelOff = labelOff,
                                        advanced = advanced,
                                        allowedTypes = allowedTypes,
                                        matchGroup = matchGroup,
                                    )
                                }
                            }
                        }
                        else -> RemoteInputDef(inName, "*", req, isWidget = false, tooltip = tooltip, matchGroup = matchGroup)
                    }
                }
                fun parseGroup(groupObj: JsonObject?, req: Boolean) {
                    if (groupObj == null) return
                    for ((inName, specEl) in groupObj) {
                        parseInputEntry(inName, specEl, req)?.let(inputs::add)
                    }
                }
                parseGroup(inputObj?.get("required") as? JsonObject, true)
                parseGroup(inputObj?.get("optional") as? JsonObject, false)

                val outTypes = (obj["output"] as? JsonArray)?.map { outEl ->
                    when (outEl) {
                        is JsonPrimitive -> outEl.contentOrNull ?: "*"
                        is JsonArray -> outEl.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }.firstOrNull() ?: "COMBO"
                        else -> "*"
                    }
                } ?: emptyList()
                val outNames = (obj["output_name"] as? JsonArray)?.mapIndexed { idx, nameEl ->
                    (nameEl as? JsonPrimitive)?.contentOrNull ?: outTypes.getOrElse(idx) { "*" }
                } ?: outTypes
                val outTooltips = (obj["output_tooltips"] as? JsonArray)?.map {
                    (it as? JsonPrimitive)?.contentOrNull?.takeIf { s -> s.isNotBlank() }
                } ?: emptyList()
                val outMatchGroups = (obj["output_match_types"] as? JsonArray)?.map {
                    (it as? JsonPrimitive)?.contentOrNull?.takeIf { s -> s.isNotBlank() }
                } ?: emptyList()
                val outputs = outTypes.mapIndexed { idx, t ->
                    RemoteOutputDef(
                        name = outNames.getOrElse(idx) { t },
                        type = t,
                        tooltip = outTooltips.getOrNull(idx),
                        matchGroup = outMatchGroups.getOrNull(idx),
                    )
                }
                val deprecated = (obj["deprecated"] as? JsonPrimitive)?.booleanOrNull == true
                val experimental = (obj["experimental"] as? JsonPrimitive)?.booleanOrNull == true
                val acceptAll = (obj["accept_all_inputs"] as? JsonPrimitive)?.booleanOrNull == true
                val aliases = (obj["search_aliases"] as? JsonArray)
                    ?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
                    ?: emptyList()

                out[cls] = RemoteNodeSchema(
                    classType = cls,
                    displayName = displayName,
                    category = category,
                    description = desc,
                    isOutputNode = isOut,
                    inputs = inputs,
                    outputs = outputs,
                    deprecated = deprecated,
                    experimental = experimental,
                    searchAliases = aliases,
                    acceptAllInputs = acceptAll,
                )
            }.onFailure { err ->
                logger.warn("Skipping malformed /object_info entry '{}': {}", cls, err.message)
            }
        }
        return out
    }

    suspend fun queuePrompt(prompt: PromptGraph, workflowJson: JsonElement? = null, front: Boolean = false): Result<String> = runCatching {
        val body = buildJsonObject {
            put("prompt", WorkflowJson.json.encodeToJsonElement(prompt))
            put("client_id", clientId)
            if (front) put("front", true)
            if (workflowJson != null) {
                put("extra_data", buildJsonObject {
                    put("extra_pnginfo", buildJsonObject {
                        put("workflow", workflowJson)
                    })
                })
            }
        }
        val resp = http.post("${cleanBase()}/prompt") {
            contentType(ContentType.Application.Json)
            setBody(body.toString())
        }
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) {
            error("Server rejected prompt (${resp.status.value}): $text")
        }
        val json = WorkflowJson.json.parseToJsonElement(text).jsonObject
        json["prompt_id"]?.jsonPrimitive?.content ?: ""
    }

    suspend fun fetchQueue(): QueueSnapshot = runCatching {
        val text = http.get("${cleanBase()}/queue").bodyAsText()
        val obj = WorkflowJson.json.parseToJsonElement(text).jsonObject
        fun parseJobs(key: String, running: Boolean): List<QueueJobSummary> =
            (obj[key] as? JsonArray)?.mapNotNull { el ->
                val arr = el as? JsonArray ?: return@mapNotNull null
                val num = arr.getOrNull(0)?.jsonPrimitive?.intOrNull ?: 0
                val pid = arr.getOrNull(1)?.jsonPrimitive?.contentOrNull ?: return@mapNotNull null
                QueueJobSummary(promptId = pid, number = num, running = running)
            } ?: emptyList()
        QueueSnapshot(
            running = parseJobs("queue_running", true),
            pending = parseJobs("queue_pending", false),
        )
    }.getOrDefault(QueueSnapshot())

    suspend fun deleteQueueItem(promptId: String): Boolean = runCatching {
        val resp = http.post("${cleanBase()}/queue") {
            contentType(ContentType.Application.Json)
            setBody(buildJsonObject { put("delete", buildJsonArray { add(promptId) }) }.toString())
        }
        resp.status.isSuccess()
    }.getOrDefault(false)

    suspend fun interrupt() {
        runCatching { http.post("${cleanBase()}/interrupt") }
    }

    suspend fun clearQueue() {
        runCatching {
            http.post("${cleanBase()}/queue") {
                contentType(ContentType.Application.Json)
                setBody("""{"clear":true}""")
            }
        }
    }

    suspend fun freeMemory(unloadModels: Boolean = true) {
        runCatching {
            http.post("${cleanBase()}/free") {
                contentType(ContentType.Application.Json)
                setBody("""{"unload_models":$unloadModels,"free_memory":true}""")
            }
        }
    }

    suspend fun reloadCustomNodes(): String? = runCatching {
        val resp = http.post("${cleanBase()}/quirky/reload_custom_nodes")
        if (resp.status.isSuccess()) resp.bodyAsText() else null
    }.getOrNull()

    suspend fun fetchCustomNodesInventory(): CustomNodesInventoryDto? = runCatching {
        val resp = http.get("${cleanBase()}/quirky/custom_nodes")
        if (resp.status.isSuccess()) {
            WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(resp.bodyAsText())
        } else null
    }.getOrNull()

    suspend fun toggleCustomNodePack(id: String, enabled: Boolean): Result<CustomNodesInventoryDto> = runCatching {
        val resp = http.post("${cleanBase()}/quirky/custom_nodes/toggle") {
            contentType(ContentType.Application.Json)
            setBody(buildJsonObject { put("id", id); put("enabled", enabled) }.toString())
        }
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) error(extractErrorMessage(text))
        WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(text)
    }

    suspend fun reloadCustomNodePack(id: String? = null): Result<CustomNodesInventoryDto> = runCatching {
        val resp = http.post("${cleanBase()}/quirky/custom_nodes/reload") {
            contentType(ContentType.Application.Json)
            setBody(buildJsonObject { if (id != null) put("id", id) }.toString())
        }
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) error(extractErrorMessage(text))
        WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(text)
    }

    suspend fun createCustomNodeScript(name: String): Result<CustomNodesInventoryDto> = runCatching {
        val resp = http.post("${cleanBase()}/quirky/custom_nodes/create_script") {
            contentType(ContentType.Application.Json)
            setBody(buildJsonObject { put("name", name) }.toString())
        }
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) error(extractErrorMessage(text))
        WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(text)
    }

    suspend fun installCustomNodeFile(file: java.io.File): Result<CustomNodesInventoryDto> = runCatching {
        val bytes = file.readBytes()
        val resp = http.submitFormWithBinaryData(
            url = "${cleanBase()}/quirky/custom_nodes/install",
            formData = formData {
                append(
                    "file",
                    bytes,
                    Headers.build {
                        append(HttpHeaders.ContentType, "application/octet-stream")
                        append(HttpHeaders.ContentDisposition, "filename=\"${file.name}\"")
                    },
                )
            },
        )
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) error(extractErrorMessage(text))
        WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(text)
    }

    suspend fun installCustomNodeUrl(url: String): Result<CustomNodesInventoryDto> = runCatching {
        val resp = http.post("${cleanBase()}/quirky/custom_nodes/install_url") {
            contentType(ContentType.Application.Json)
            setBody(buildJsonObject { put("url", url) }.toString())
        }
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) error(extractErrorMessage(text))
        WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(text)
    }

    suspend fun deleteCustomNodePack(id: String): Result<CustomNodesInventoryDto> = runCatching {
        val resp = http.post("${cleanBase()}/quirky/custom_nodes/delete") {
            contentType(ContentType.Application.Json)
            setBody(buildJsonObject { put("id", id) }.toString())
        }
        val text = resp.bodyAsText()
        if (!resp.status.isSuccess()) error(extractErrorMessage(text))
        WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(text)
    }

    suspend fun fetchModelPathsStatus(): ModelPathsStatusDto? = runCatching {
        val resp = http.get("${cleanBase()}/quirky/model_paths")
        if (resp.status.isSuccess()) {
            WorkflowJson.json.decodeFromString<ModelPathsStatusDto>(resp.bodyAsText())
        } else null
    }.getOrNull()

    suspend fun rescanModels(): ModelPathsStatusDto? = runCatching {
        val resp = http.post("${cleanBase()}/quirky/rescan_models")
        if (resp.status.isSuccess()) {
            WorkflowJson.json.decodeFromString<ModelPathsStatusDto>(resp.bodyAsText())
        } else null
    }.getOrNull()

    private fun extractErrorMessage(body: String): String =
        runCatching {
            WorkflowJson.json.parseToJsonElement(body).jsonObject["error"]?.jsonPrimitive?.contentOrNull
        }.getOrNull()?.takeIf { it.isNotBlank() } ?: body.ifBlank { "Request failed" }

    suspend fun fetchSettings(): QuirkySettingsDto? = runCatching {
        val resp = http.get("${cleanBase()}/quirky/settings")
        if (resp.status.isSuccess()) {
            WorkflowJson.json.decodeFromString<QuirkySettingsDto>(resp.bodyAsText())
        } else null
    }.getOrNull()

    suspend fun saveSettings(dto: QuirkySettingsDto): Boolean = runCatching {
        val resp = http.post("${cleanBase()}/quirky/settings") {
            contentType(ContentType.Application.Json)
            setBody(WorkflowJson.json.encodeToString(dto))
        }
        resp.status.isSuccess()
    }.getOrDefault(false)

    suspend fun listWorkflows(): List<SavedWorkflowEntry> = runCatching {
        val resp = http.get("${cleanBase()}/quirky/workflows")
        if (!resp.status.isSuccess()) return@runCatching emptyList()
        val arr = WorkflowJson.json.parseToJsonElement(resp.bodyAsText()).jsonArray
        arr.map { el ->
            val o = el.jsonObject
            SavedWorkflowEntry(
                name = o["name"]?.jsonPrimitive?.content ?: "",
                source = o["source"]?.jsonPrimitive?.content ?: "quirkyui",
                modified = o["modified"]?.jsonPrimitive?.longOrNull ?: 0L,
                size = o["size"]?.jsonPrimitive?.longOrNull ?: 0L,
            )
        }.filter { it.name.isNotBlank() }
    }.getOrDefault(emptyList())

    suspend fun loadWorkflowJson(name: String): String? = runCatching {
        val encoded = java.net.URLEncoder.encode(name, "UTF-8").replace("+", "%20")
        val resp = http.get("${cleanBase()}/quirky/workflows/$encoded")
        if (resp.status.isSuccess()) resp.bodyAsText() else null
    }.getOrNull()

    suspend fun uploadImageBytes(filename: String, bytes: ByteArray, overwrite: Boolean = true): String? = runCatching {
        val safeName = java.io.File(filename).name.ifBlank { "upload_${System.currentTimeMillis()}.png" }
        val mime = when (safeName.substringAfterLast('.', "").lowercase()) {
            "jpg", "jpeg" -> "image/jpeg"
            "webp" -> "image/webp"
            "bmp" -> "image/bmp"
            "gif" -> "image/gif"
            else -> "image/png"
        }
        val resp = http.submitFormWithBinaryData(
            url = "${cleanBase()}/upload/image",
            formData = formData {
                append("overwrite", overwrite.toString())
                append("type", "input")
                append(
                    "image",
                    bytes,
                    Headers.build {
                        append(HttpHeaders.ContentType, mime)
                        append(HttpHeaders.ContentDisposition, "filename=\"$safeName\"")
                    },
                )
            },
        )
        if (!resp.status.isSuccess()) return null
        val obj = WorkflowJson.json.parseToJsonElement(resp.bodyAsText()).jsonObject
        obj["name"]?.jsonPrimitive?.contentOrNull
    }.onFailure { logger.warn("uploadImageBytes({}) failed: {}", filename, it.message) }.getOrNull()

    suspend fun uploadImage(file: java.io.File, overwrite: Boolean = true): String? =
        uploadImageBytes(file.name, file.readBytes(), overwrite = overwrite)

    suspend fun uploadMaskBytes(
        filename: String,
        pngBytes: ByteArray,
        originalRef: ImageRef?,
        subfolder: String = "clipspace",
        type: String = "input",
    ): ImageRef? = runCatching {
        val safeName = java.io.File(filename).name.ifBlank { "clipspace-mask-${System.currentTimeMillis()}.png" }
        val resp = http.submitFormWithBinaryData(
            url = "${cleanBase()}/upload/mask",
            formData = formData {
                append("type", type)
                append("subfolder", subfolder)
                if (originalRef != null) {
                    val refJson = buildJsonObject {
                        put("filename", originalRef.filename)
                        put("subfolder", originalRef.subfolder)
                        put("type", originalRef.type)
                    }.toString()
                    append("original_ref", refJson)
                }
                append(
                    "image",
                    pngBytes,
                    Headers.build {
                        append(HttpHeaders.ContentType, "image/png")
                        append(HttpHeaders.ContentDisposition, "filename=\"$safeName\"")
                    },
                )
            },
        )
        if (!resp.status.isSuccess()) return null
        val obj = WorkflowJson.json.parseToJsonElement(resp.bodyAsText()).jsonObject
        val name = obj["name"]?.jsonPrimitive?.contentOrNull ?: return null
        ImageRef(
            filename = name,
            subfolder = obj["subfolder"]?.jsonPrimitive?.contentOrNull ?: subfolder,
            type = obj["type"]?.jsonPrimitive?.contentOrNull ?: type,
        )
    }.onFailure { logger.warn("uploadMaskBytes({}) failed: {}", filename, it.message) }.getOrNull()

    suspend fun saveWorkflowJson(name: String, jsonText: String): Boolean = runCatching {
        val encoded = java.net.URLEncoder.encode(name, "UTF-8").replace("+", "%20")
        val resp = http.post("${cleanBase()}/quirky/workflows/$encoded") {
            contentType(ContentType.Application.Json)
            setBody(jsonText)
        }
        resp.status.isSuccess()
    }.getOrDefault(false)

    suspend fun deleteWorkflow(name: String): Boolean = runCatching {
        val encoded = java.net.URLEncoder.encode(name, "UTF-8").replace("+", "%20")
        val resp = http.delete("${cleanBase()}/quirky/workflows/$encoded")
        resp.status.isSuccess()
    }.getOrDefault(false)

    suspend fun fetchSystemStats(): SystemStatsInfo? = runCatching {
        val text = http.get("${cleanBase()}/system_stats").bodyAsText()
        val obj = WorkflowJson.json.parseToJsonElement(text).jsonObject
        val dev = obj["devices"]?.jsonArray?.firstOrNull()?.jsonObject
        val sys = obj["system"]?.jsonObject
        val isQuirky = sys?.containsKey("quirkyui_version") == true
        SystemStatsInfo(
            deviceName = dev?.get("name")?.jsonPrimitive?.contentOrNull ?: "CPU",
            vramTotalMb = (dev?.get("vram_total")?.jsonPrimitive?.longOrNull ?: 0L) / (1024 * 1024),
            vramFreeMb = (dev?.get("vram_free")?.jsonPrimitive?.longOrNull ?: 0L) / (1024 * 1024),
            aimdoActive = dev?.get("aimdo_active")?.jsonPrimitive?.booleanOrNull == true,
            serverLabel = if (isQuirky) "QuirkyUI Native" else "ComfyUI Remote",
        )
    }.getOrNull()

    suspend fun fetchHistory(maxItems: Int = 30): List<HistoryItemSummary> = runCatching {
        val text = http.get("${cleanBase()}/history?max_items=$maxItems").bodyAsText()
        val root = WorkflowJson.json.parseToJsonElement(text).jsonObject
        root.entries.map { (pid, el) ->
            val obj = el.jsonObject
            val status = obj["status"]?.jsonObject?.get("status_str")?.jsonPrimitive?.contentOrNull ?: "done"
            val imgs = mutableListOf<ImageRef>()
            obj["outputs"]?.jsonObject?.values?.forEach { outEl ->
                outEl.jsonObject["images"]?.jsonArray?.forEach { imgEl ->
                    val io = imgEl.jsonObject
                    val fn = io["filename"]?.jsonPrimitive?.contentOrNull ?: return@forEach
                    imgs.add(
                        ImageRef(
                            filename = fn,
                            subfolder = io["subfolder"]?.jsonPrimitive?.contentOrNull ?: "",
                            type = io["type"]?.jsonPrimitive?.contentOrNull ?: "output",
                        )
                    )
                }
            }
            HistoryItemSummary(pid, status, imgs)
        }
    }.getOrDefault(emptyList())

    suspend fun fetchImageBytes(ref: ImageRef): ByteArray? = runCatching {
        val resp = http.get("${cleanBase()}/view") {
            parameter("filename", ref.filename)
            parameter("subfolder", ref.subfolder)
            parameter("type", ref.type)
        }
        if (resp.status.isSuccess()) resp.bodyAsBytes() else null
    }.getOrNull()

    suspend fun fetchImage(ref: ImageRef): ImageBitmap? = runCatching {
        val bytes = fetchImageBytes(ref) ?: return null
        SkiaImage.makeFromEncoded(bytes).toComposeImageBitmap()
    }.getOrNull()

    /** Connects to `/ws` with automatic reconnect loop, streaming JSON events & binary latent previews. */
    suspend fun connectWebSocketLoop(onEvent: (ServerEvent) -> Unit) {
        while (kotlinx.coroutines.currentCoroutineContext().isActive) {
            try {
                http.webSocket(wsUrl()) {
                    onEvent(ServerEvent.Connected(cleanBase()))
                    for (frame in incoming) {
                        when (frame) {
                            is Frame.Text -> handleTextMessage(frame.readText(), onEvent)
                            is Frame.Binary -> handleBinaryPreview(frame.readBytes(), onEvent)
                            else -> {}
                        }
                    }
                }
            } catch (e: Exception) {
                logger.debug("WS disconnected ({}): {}", cleanBase(), e.message)
                onEvent(ServerEvent.Disconnected(e.message ?: "Connection lost"))
            }
            delay(1500)
        }
    }

    private fun handleTextMessage(text: String, onEvent: (ServerEvent) -> Unit) {
        val obj = runCatching { WorkflowJson.json.parseToJsonElement(text).jsonObject }.getOrNull() ?: return
        val type = obj["type"]?.jsonPrimitive?.contentOrNull ?: return
        val data = obj["data"] as? JsonObject ?: return
        when (type) {
            "status" -> {
                val rem = data["status"]?.jsonObject?.get("exec_info")?.jsonObject?.get("queue_remaining")?.jsonPrimitive?.intOrNull ?: 0
                onEvent(ServerEvent.QueueStatus(rem))
            }
            "execution_start" -> {
                onEvent(ServerEvent.ExecutionStart(data["prompt_id"]?.jsonPrimitive?.contentOrNull ?: ""))
            }
            "executing" -> {
                val pid = data["prompt_id"]?.jsonPrimitive?.contentOrNull ?: ""
                val node = data["node"]?.let { if (it is JsonNull) null else it.jsonPrimitive.contentOrNull }
                onEvent(ServerEvent.Executing(pid, node))
            }
            "execution_cached" -> {
                val pid = data["prompt_id"]?.jsonPrimitive?.contentOrNull ?: ""
                val nodeIds = (data["nodes"] as? JsonArray)?.mapNotNull { it.jsonPrimitive.contentOrNull } ?: emptyList()
                onEvent(ServerEvent.ExecutionCached(pid, nodeIds))
            }
            "quirky_node_timing" -> {
                val nid = data["node"]?.jsonPrimitive?.contentOrNull ?: return
                val elapsed = data["elapsed_ms"]?.jsonPrimitive?.longOrNull ?: 0L
                val cached = data["cached"]?.jsonPrimitive?.booleanOrNull == true
                onEvent(ServerEvent.NodeTiming(nid, elapsed, cached))
            }
            "progress" -> {
                onEvent(
                    ServerEvent.Progress(
                        promptId = data["prompt_id"]?.jsonPrimitive?.contentOrNull ?: "",
                        nodeId = data["node"]?.jsonPrimitive?.contentOrNull,
                        value = data["value"]?.jsonPrimitive?.intOrNull ?: 0,
                        max = data["max"]?.jsonPrimitive?.intOrNull ?: 1,
                    )
                )
            }
            "executed" -> {
                val pid = data["prompt_id"]?.jsonPrimitive?.contentOrNull ?: ""
                val nodeId = data["node"]?.jsonPrimitive?.contentOrNull ?: ""
                val outObj = data["output"] as? JsonObject
                val imgs = outObj?.get("images")?.jsonArray?.mapNotNull { el ->
                    val io = el.jsonObject
                    val fn = io["filename"]?.jsonPrimitive?.contentOrNull ?: return@mapNotNull null
                    ImageRef(fn, io["subfolder"]?.jsonPrimitive?.contentOrNull ?: "", io["type"]?.jsonPrimitive?.contentOrNull ?: "output")
                } ?: emptyList()
                onEvent(ServerEvent.Executed(pid, nodeId, imgs, outObj))
            }
            "execution_error" -> {
                onEvent(
                    ServerEvent.ExecutionError(
                        nodeId = data["node_id"]?.jsonPrimitive?.contentOrNull,
                        nodeType = data["node_type"]?.jsonPrimitive?.contentOrNull,
                        message = data["exception_message"]?.jsonPrimitive?.contentOrNull ?: "Execution error",
                    )
                )
            }
            "execution_success" -> {
                onEvent(ServerEvent.ExecutionSuccess(data["prompt_id"]?.jsonPrimitive?.contentOrNull ?: ""))
            }
            "feature_flags", "progress_state" -> { /* handled internally */ }
            else -> {
                onEvent(ServerEvent.CustomEvent(type, data))
            }
        }
    }

    private fun handleBinaryPreview(bytes: ByteArray, onEvent: (ServerEvent) -> Unit) {
        if (bytes.size <= 8) return
        val bb = ByteBuffer.wrap(bytes, 0, 8).order(ByteOrder.BIG_ENDIAN)
        val eventType = bb.int
        when (eventType) {
            1 -> { // PREVIEW_IMAGE: [4B eventType][4B format][image bytes]
                val imgBytes = bytes.copyOfRange(8, bytes.size)
                runCatching {
                    val bmp = SkiaImage.makeFromEncoded(imgBytes).toComposeImageBitmap()
                    onEvent(ServerEvent.PreviewFrame(bmp))
                }
            }
            4 -> { // PREVIEW_IMAGE_WITH_METADATA: [4B eventType][4B metaLen][meta JSON][image bytes]
                val metaLen = bb.int
                val metaStart = 8
                val imgStart = metaStart + metaLen
                if (metaLen >= 0 && imgStart < bytes.size) {
                    val metaNodeId = runCatching {
                        val metaStr = String(bytes, metaStart, metaLen, Charsets.UTF_8)
                        WorkflowJson.json.parseToJsonElement(metaStr).jsonObject["display_node_id"]?.jsonPrimitive?.contentOrNull
                            ?: WorkflowJson.json.parseToJsonElement(metaStr).jsonObject["node_id"]?.jsonPrimitive?.contentOrNull
                    }.getOrNull()
                    val imgBytes = bytes.copyOfRange(imgStart, bytes.size)
                    runCatching {
                        val bmp = SkiaImage.makeFromEncoded(imgBytes).toComposeImageBitmap()
                        onEvent(ServerEvent.PreviewFrame(bmp, nodeId = metaNodeId))
                    }
                }
            }
        }
    }

    override fun close() {
        http.close()
    }
}
