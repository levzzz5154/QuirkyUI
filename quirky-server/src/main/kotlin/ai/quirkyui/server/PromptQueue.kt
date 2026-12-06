package ai.quirkyui.server

import ai.quirkyui.core.*
import kotlinx.coroutines.*
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger

data class QueuedPrompt(
    val number: Int,
    val promptId: String,
    val prompt: PromptGraph,
    val clientId: String?,
    val extraData: JsonObject?,
    val workflowJson: String?,
)

data class HistoryRecord(
    val number: Int,
    val promptId: String,
    val prompt: PromptGraph,
    val outputs: Map<String, JsonObject>,
    val status: String,
    val completed: Boolean,
)

interface WsBroadcaster {
    suspend fun sendJson(type: String, data: JsonObject, targetClientId: String? = null)
    suspend fun sendBinaryPreview(jpegBytes: ByteArray, targetClientId: String? = null)
    suspend fun sendBinaryPreviewWithMetadata(
        jpegBytes: ByteArray,
        metadata: JsonObject,
        targetClientId: String? = null,
    ) = sendBinaryPreview(jpegBytes, targetClientId)
}

/**
 * FIFO prompt execution queue with ComfyUI-compatible history, cancellation, and live WS event streaming.
 */
class PromptQueue(
    val engine: ExecutionEngine,
    private val broadcaster: WsBroadcaster,
) : AutoCloseable {
    private val logger = LoggerFactory.getLogger(PromptQueue::class.java)
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val counter = AtomicInteger(0)

    private val pending = CopyOnWriteArrayList<QueuedPrompt>()
    @Volatile
    private var running: QueuedPrompt? = null
    private val history = ConcurrentHashMap<String, HistoryRecord>()
    private val historyOrder = CopyOnWriteArrayList<String>()
    private val activeProgressNodes = ConcurrentHashMap<String, JsonObject>()
    private val logRing = ArrayDeque<Pair<Long, String>>()
    private val logLock = Any()

    fun appendServerLog(msg: String) {
        synchronized(logLock) {
            logRing.addLast(System.currentTimeMillis() to msg)
            while (logRing.size > 500) logRing.removeFirst()
        }
    }

    fun recentLogs(): List<Pair<Long, String>> = synchronized(logLock) { logRing.toList() }

    fun getJobsJson(statusFilter: String? = null, limit: Int = 50): JsonObject {
        val jobs = mutableListOf<JsonObject>()
        running?.let { r ->
            if (statusFilter == null || statusFilter == "in_progress") {
                jobs.add(buildJsonObject {
                    put("id", r.promptId)
                    put("status", "in_progress")
                    put("priority", r.number)
                    put("execution_start_time", System.currentTimeMillis())
                })
            }
        }
        for (p in pending) {
            if (statusFilter == null || statusFilter == "pending") {
                jobs.add(buildJsonObject {
                    put("id", p.promptId)
                    put("status", "pending")
                    put("priority", p.number)
                })
            }
        }
        for (id in historyOrder.reversed()) {
            val h = history[id] ?: continue
            val st = if (h.status == "success") "completed" else "failed"
            if (statusFilter == null || statusFilter == st) {
                jobs.add(buildJsonObject {
                    put("id", h.promptId)
                    put("status", st)
                    put("priority", h.number)
                    put("outputs_count", h.outputs.size)
                })
            }
            if (jobs.size >= limit) break
        }
        return buildJsonObject {
            put("jobs", buildJsonArray { jobs.take(limit).forEach { add(it) } })
            put("pagination", buildJsonObject {
                put("offset", 0)
                put("limit", limit)
                put("total", jobs.size)
                put("has_more", false)
            })
        }
    }

    fun getJobByIdJson(jobId: String): JsonObject? {
        running?.takeIf { it.promptId == jobId }?.let {
            return buildJsonObject { put("id", it.promptId); put("status", "in_progress"); put("priority", it.number) }
        }
        pending.firstOrNull { it.promptId == jobId }?.let {
            return buildJsonObject { put("id", it.promptId); put("status", "pending"); put("priority", it.number) }
        }
        history[jobId]?.let { h ->
            return buildJsonObject {
                put("id", h.promptId)
                put("status", if (h.status == "success") "completed" else "failed")
                put("priority", h.number)
                put("outputs", buildJsonObject { h.outputs.forEach { (k, v) -> put(k, v) } })
            }
        }
        return null
    }

    private val signal = kotlinx.coroutines.channels.Channel<Unit>(kotlinx.coroutines.channels.Channel.CONFLATED)

    init {
        scope.launch { workerLoop() }
    }

    fun queueRemaining(): Int = pending.size + (if (running != null) 1 else 0)

    fun enqueue(
        prompt: PromptGraph,
        clientId: String? = null,
        extraData: JsonObject? = null,
        front: Boolean = false,
    ): Pair<QueuedPrompt, List<String>> {
        val promptId = UUID.randomUUID().toString()
        val num = counter.incrementAndGet()
        val hookResult = PluginServerRegistry.runOnPromptHandlers(prompt, extraData)
        val hookErr = hookResult.errorMessage
        if (!hookErr.isNullOrBlank()) {
            val wfJson = extraData?.get("extra_pnginfo")?.jsonObject?.get("workflow")?.toString()
            return QueuedPrompt(num, promptId, prompt, clientId, extraData, wfJson) to listOf(hookErr)
        }
        val finalPrompt = hookResult.prompt
        val finalExtra = hookResult.extraData
        val errors = engine.validate(finalPrompt)
        val workflowJson = finalExtra?.get("extra_pnginfo")?.jsonObject?.get("workflow")?.toString()
        val item = QueuedPrompt(num, promptId, finalPrompt, clientId, finalExtra, workflowJson)
        if (errors.isEmpty()) {
            if (front) pending.add(0, item) else pending.add(item)
            signal.trySend(Unit)
            scope.launch { broadcastStatus() }
        }
        return item to errors
    }

    fun clearPending() {
        pending.clear()
        scope.launch { broadcastStatus() }
    }

    fun deletePending(ids: Collection<String>) {
        val set = ids.toSet()
        pending.removeIf { it.promptId in set }
        scope.launch { broadcastStatus() }
    }

    fun interruptCurrent() {
        engine.requestInterrupt()
    }

    fun clearHistory() {
        history.clear()
        historyOrder.clear()
    }

    fun deleteHistory(ids: Collection<String>) {
        for (id in ids) {
            history.remove(id)
            historyOrder.remove(id)
        }
    }

    fun getQueueJson(): JsonObject = buildJsonObject {
        put("queue_running", buildJsonArray {
            running?.let { add(queueEntryToJson(it)) }
        })
        put("queue_pending", buildJsonArray {
            pending.forEach { add(queueEntryToJson(it)) }
        })
    }

    fun getHistoryJson(promptId: String? = null, maxItems: Int = 200): JsonObject = buildJsonObject {
        if (promptId != null) {
            history[promptId]?.let { put(promptId, historyRecordToJson(it)) }
        } else {
            historyOrder.takeLast(maxItems).reversed().forEach { id ->
                history[id]?.let { put(id, historyRecordToJson(it)) }
            }
        }
    }

    fun getStatusJson(sid: String? = null): JsonObject = buildJsonObject {
        put("status", buildJsonObject {
            put("exec_info", buildJsonObject {
                put("queue_remaining", queueRemaining())
            })
        })
        if (sid != null) put("sid", sid)
    }

    private suspend fun broadcastStatus() {
        broadcaster.sendJson("status", getStatusJson())
    }

    private suspend fun workerLoop() {
        while (currentCoroutineContext().isActive) {
            val next = if (pending.isNotEmpty()) pending.removeAt(0) else null
            if (next == null) {
                signal.receive()
                continue
            }

            running = next
            broadcastStatus()
            try {
                val res = engine.execute(
                    promptId = next.promptId,
                    prompt = next.prompt,
                    workflowJson = next.workflowJson,
                ) { event ->
                    scope.launch { emitEvent(event, next.clientId) }
                }

                val rec = HistoryRecord(
                    number = next.number,
                    promptId = next.promptId,
                    prompt = next.prompt,
                    outputs = res.outputs,
                    status = res.status,
                    completed = res.status == "success",
                )
                history[next.promptId] = rec
                historyOrder.add(next.promptId)
                val limit = QuirkyRuntimeSettings.maxHistoryItems.coerceAtLeast(10)
                while (historyOrder.size > limit) {
                    val oldest = historyOrder.removeAt(0)
                    history.remove(oldest)
                }
                if (QuirkyRuntimeSettings.offloadAfterPrompt && pending.isEmpty()) {
                    runCatching {
                        ai.quirkyui.torch.VramCoordinator.offloadAll()
                        ai.quirkyui.torch.TorchRuntime.emptyCache()
                    }
                }
            } catch (e: Throwable) {
                logger.error("Unexpected worker error for prompt {}: {}", next.promptId, e.message, e)
            } finally {
                running = null
                broadcastStatus()
            }
        }
    }

    private suspend fun emitProgressState(promptId: String, clientId: String?) {
        broadcaster.sendJson(
            "progress_state",
            buildJsonObject {
                put("prompt_id", promptId)
                put("nodes", buildJsonObject {
                    for ((nid, info) in activeProgressNodes) put(nid, info)
                })
            },
            clientId,
        )
    }

    private suspend fun emitEvent(event: ExecutionEvent, clientId: String?) {
        when (event) {
            is ExecutionEvent.ExecutionStart -> {
                activeProgressNodes.clear()
                appendServerLog("Prompt ${event.promptId} started")
                broadcaster.sendJson(
                    "execution_start",
                    buildJsonObject { put("prompt_id", event.promptId) },
                    clientId,
                )
            }
            is ExecutionEvent.ExecutionCached -> {
                for (nid in event.nodes) {
                    activeProgressNodes[nid] = buildJsonObject {
                        put("value", 1); put("max", 1); put("state", "finished")
                        put("node_id", nid); put("prompt_id", event.promptId)
                    }
                }
                broadcaster.sendJson(
                    "execution_cached",
                    buildJsonObject {
                        put("prompt_id", event.promptId)
                        put("nodes", buildJsonArray { event.nodes.forEach { add(it) } })
                    },
                    clientId,
                )
            }
            is ExecutionEvent.Executing -> {
                val nid = event.nodeId
                if (nid != null) {
                    activeProgressNodes[nid] = buildJsonObject {
                        put("value", 0); put("max", 1); put("state", "running")
                        put("node_id", nid); put("prompt_id", event.promptId)
                    }
                    emitProgressState(event.promptId, clientId)
                }
                broadcaster.sendJson(
                    "executing",
                    buildJsonObject {
                        put("prompt_id", event.promptId)
                        if (nid != null) put("node", nid) else put("node", JsonNull)
                    },
                    clientId,
                )
            }
            is ExecutionEvent.Progress -> {
                activeProgressNodes[event.nodeId] = buildJsonObject {
                    put("value", event.value); put("max", event.max)
                    put("state", if (event.value >= event.max) "finished" else "running")
                    put("node_id", event.nodeId); put("prompt_id", event.promptId)
                }
                emitProgressState(event.promptId, clientId)
                broadcaster.sendJson(
                    "progress",
                    buildJsonObject {
                        put("prompt_id", event.promptId)
                        put("node", event.nodeId)
                        put("value", event.value)
                        put("max", event.max)
                    },
                    clientId,
                )
                event.preview?.let { img ->
                    val jpeg = ImageCodec.encodeJpegPreview(
                        img,
                        quality = QuirkyRuntimeSettings.previewJpegQuality / 100f,
                        maxSize = QuirkyRuntimeSettings.previewMaxSize,
                    )
                    val baos = ByteArrayOutputStream(8 + jpeg.size)
                    DataOutputStream(baos).use { dos ->
                        dos.writeInt(1) // ComfyUI BinaryEventTypes.PREVIEW_IMAGE
                        dos.writeInt(1) // JPEG
                        dos.write(jpeg)
                    }
                    val meta = buildJsonObject {
                        put("node_id", event.nodeId)
                        put("display_node_id", event.nodeId)
                        put("prompt_id", event.promptId)
                        put("image_type", "image/jpeg")
                    }
                    broadcaster.sendBinaryPreviewWithMetadata(baos.toByteArray(), meta, clientId)
                }
            }
            is ExecutionEvent.Executed -> broadcaster.sendJson(
                "executed",
                buildJsonObject {
                    put("prompt_id", event.promptId)
                    put("node", event.nodeId)
                    put("output", event.ui)
                },
                clientId,
            )
            is ExecutionEvent.NodeFinished -> {
                activeProgressNodes[event.nodeId] = buildJsonObject {
                    put("value", 1); put("max", 1); put("state", "finished")
                    put("node_id", event.nodeId); put("prompt_id", event.promptId)
                }
                emitProgressState(event.promptId, clientId)
                broadcaster.sendJson(
                    "quirky_node_timing",
                    buildJsonObject {
                        put("prompt_id", event.promptId)
                        put("node", event.nodeId)
                        put("elapsed_ms", event.elapsedMs)
                        put("cached", event.cached)
                    },
                    clientId,
                )
            }
            is ExecutionEvent.ExecutionSuccess -> {
                appendServerLog("Prompt ${event.promptId} succeeded")
                broadcaster.sendJson(
                    "execution_success",
                    buildJsonObject { put("prompt_id", event.promptId) },
                    clientId,
                )
            }
            is ExecutionEvent.ExecutionInterrupted -> {
                appendServerLog("Prompt ${event.promptId} interrupted at node ${event.nodeId}")
                broadcaster.sendJson(
                    "execution_interrupted",
                    buildJsonObject {
                        put("prompt_id", event.promptId)
                        if (event.nodeId != null) put("node_id", event.nodeId)
                    },
                    clientId,
                )
            }
            is ExecutionEvent.ExecutionError -> {
                appendServerLog("Prompt ${event.promptId} error on node ${event.nodeId}: ${event.exceptionMessage}")
                broadcaster.sendJson(
                    "execution_error",
                    buildJsonObject {
                        put("prompt_id", event.promptId)
                        if (event.nodeId != null) put("node_id", event.nodeId)
                        if (event.nodeType != null) put("node_type", event.nodeType)
                        put("exception_message", event.exceptionMessage)
                        put("exception_type", event.exceptionType)
                        put("traceback", buildJsonArray { event.traceback.forEach { add(it) } })
                    },
                    clientId,
                )
            }
            is ExecutionEvent.CustomEvent -> {
                broadcaster.sendJson(event.eventType, event.data, clientId)
            }
        }
    }

    private fun queueEntryToJson(q: QueuedPrompt): JsonArray = buildJsonArray {
        add(q.number)
        add(q.promptId)
        add(WorkflowJson.json.encodeToJsonElement(q.prompt))
        add(q.extraData ?: JsonObject(emptyMap()))
        add(buildJsonArray {
            q.prompt.entries
                .filter { engine.registry[it.value.classType]?.isOutputNode == true }
                .forEach { add(it.key) }
        })
    }

    private fun historyRecordToJson(r: HistoryRecord): JsonObject = buildJsonObject {
        put("prompt", buildJsonArray {
            add(r.number)
            add(r.promptId)
            add(WorkflowJson.json.encodeToJsonElement(r.prompt))
            add(JsonObject(emptyMap()))
            add(buildJsonArray { r.outputs.keys.forEach { add(it) } })
        })
        put("outputs", buildJsonObject {
            for ((nodeId, ui) in r.outputs) put(nodeId, ui)
        })
        put("status", buildJsonObject {
            put("status_str", r.status)
            put("completed", r.completed)
            put("messages", buildJsonArray {})
        })
    }

    override fun close() {
        scope.cancel()
    }
}
