package ai.komfyui.core

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ensureActive
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.awt.image.BufferedImage
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.coroutineContext

sealed class ExecutionEvent {
    data class ExecutionStart(val promptId: String) : ExecutionEvent()
    data class ExecutionCached(val promptId: String, val nodes: List<String>) : ExecutionEvent()
    data class Executing(val promptId: String, val nodeId: String?) : ExecutionEvent()
    data class Progress(
        val promptId: String,
        val nodeId: String,
        val value: Int,
        val max: Int,
        val preview: BufferedImage? = null,
    ) : ExecutionEvent()
    data class Executed(val promptId: String, val nodeId: String, val ui: JsonObject) : ExecutionEvent()
    data class ExecutionSuccess(val promptId: String) : ExecutionEvent()
    data class ExecutionInterrupted(val promptId: String, val nodeId: String?) : ExecutionEvent()
    data class ExecutionError(
        val promptId: String,
        val nodeId: String?,
        val nodeType: String?,
        val exceptionMessage: String,
        val exceptionType: String,
        val traceback: List<String>,
    ) : ExecutionEvent()
}

data class PromptExecutionResult(
    val promptId: String,
    val outputs: Map<String, JsonObject>,
    val nodeValues: Map<String, List<Any?>>,
    val status: String,
    val error: ExecutionEvent.ExecutionError? = null,
)

private data class CachedEntry(
    val signature: String,
    val result: NodeResult,
)

/**
 * ComfyUI-compatible DAG execution engine with:
 * - Reachability pruning from output nodes (`isOutputNode == true`)
 * - Topological execution ordering & cycle detection
 * - Per-node content-addressed caching (avoids reloading models when only prompt/seed changes)
 * - Live WebSocket-compatible progress, latent preview, and interrupt hooks
 */
class ExecutionEngine(
    val registry: NodeRegistry,
) {
    private val logger = LoggerFactory.getLogger(ExecutionEngine::class.java)
    private val cache = ConcurrentHashMap<String, CachedEntry>()
    private val interruptRequested = AtomicBoolean(false)

    fun requestInterrupt() {
        interruptRequested.set(true)
    }

    fun clearCache() {
        cache.clear()
    }

    private fun isCachedResultValid(result: NodeResult): Boolean {
        for (v in result.outputs) {
            when (v) {
                is CacheableResource -> if (!v.isCacheValid) return false
                is Latent -> if (v.samples.isClosed || v.noiseMask?.isClosed == true) return false
                is ImageBatch -> if (v.tensor.isClosed) return false
                is List<*> -> {
                    for (item in v) {
                        if (item is ConditioningEntry && item.cond.isClosed) return false
                    }
                }
            }
        }
        return true
    }

    fun validate(prompt: PromptGraph): List<String> {
        val errors = mutableListOf<String>()
        for ((nodeId, node) in prompt) {
            val def = registry[node.classType]
            if (def == null) {
                errors.add("Node $nodeId references unknown class_type '${node.classType}'")
                continue
            }
            for ((inName, inVal) in node.inputs) {
                if (isLinkRef(inVal)) {
                    val srcId = inVal.jsonArray[0].jsonPrimitive.content
                    if (srcId !in prompt) {
                        errors.add("Node $nodeId input '$inName' links to missing node '$srcId'")
                    }
                }
            }
        }
        return errors
    }

    suspend fun execute(
        promptId: String,
        prompt: PromptGraph,
        workflowJson: String? = null,
        onEvent: (ExecutionEvent) -> Unit = {},
    ): PromptExecutionResult {
        interruptRequested.set(false)
        onEvent(ExecutionEvent.ExecutionStart(promptId))

        val errors = validate(prompt)
        if (errors.isNotEmpty()) {
            val err = ExecutionEvent.ExecutionError(
                promptId = promptId,
                nodeId = null,
                nodeType = null,
                exceptionMessage = errors.joinToString("; "),
                exceptionType = "ValidationError",
                traceback = errors,
            )
            onEvent(err)
            return PromptExecutionResult(promptId, emptyMap(), emptyMap(), "error", err)
        }

        val executionOrder = try {
            computeExecutionOrder(prompt)
        } catch (e: Exception) {
            val err = ExecutionEvent.ExecutionError(
                promptId, null, null, e.message ?: "Graph cycle error", e.javaClass.simpleName,
                e.stackTrace.take(10).map { it.toString() },
            )
            onEvent(err)
            return PromptExecutionResult(promptId, emptyMap(), emptyMap(), "error", err)
        }

        // Prune cached entries from previous workflows that are no longer part of this prompt graph
        cache.keys.retainAll(prompt.keys)

        // Compute content signatures bottom-up to determine cache hits
        val signatures = LinkedHashMap<String, String>()
        val cachedNodes = mutableListOf<String>()
        for (nodeId in executionOrder) {
            val node = prompt[nodeId]!!
            val sig = buildString {
                append(node.classType).append('|')
                for (k in node.inputs.keys.sorted()) {
                    append(k).append('=')
                    val v = node.inputs[k]!!
                    if (isLinkRef(v)) {
                        val srcId = v.jsonArray[0].jsonPrimitive.content
                        val slot = v.jsonArray[1].jsonPrimitive.int
                        append("LINK(").append(signatures[srcId] ?: srcId).append(':').append(slot).append(')')
                    } else {
                        append(v.toString())
                    }
                    append(';')
                }
            }
            signatures[nodeId] = sig
            val cached = cache[nodeId]
            val def = registry[node.classType]!!
            // Output nodes always re-run if not purely cached with identical signature (or cache non-output nodes)
            if (cached != null && cached.signature == sig && !def.isOutputNode && isCachedResultValid(cached.result)) {
                cachedNodes.add(nodeId)
            } else if (cached != null && !isCachedResultValid(cached.result)) {
                cache.remove(nodeId)
            }
        }

        if (cachedNodes.isNotEmpty()) {
            onEvent(ExecutionEvent.ExecutionCached(promptId, cachedNodes))
        }

        val promptJsonStr = WorkflowJson.encodePrompt(prompt)
        val results = LinkedHashMap<String, NodeResult>()
        val uiOutputs = LinkedHashMap<String, JsonObject>()
        var currentNodeId: String? = null
        var currentNodeType: String? = null

        try {
            for (nodeId in executionOrder) {
                coroutineContext.ensureActive()
                if (interruptRequested.get()) {
                    throw InterruptedExecutionException(nodeId)
                }

                val node = prompt[nodeId]!!
                val def = registry[node.classType]!!
                currentNodeId = nodeId
                currentNodeType = node.classType

                val sig = signatures[nodeId]!!
                if (nodeId in cachedNodes) {
                    val cached = cache[nodeId]!!
                    results[nodeId] = cached.result
                    cached.result.ui?.let { uiOutputs[nodeId] = it }
                    continue
                }

                // Resolve inputs from upstream outputs or literal JSON values
                val resolvedInputs = LinkedHashMap<String, Any?>()
                for ((inName, rawVal) in node.inputs) {
                    if (isLinkRef(rawVal)) {
                        val srcId = rawVal.jsonArray[0].jsonPrimitive.content
                        val slot = rawVal.jsonArray[1].jsonPrimitive.int
                        val upstream = results[srcId]
                            ?: error("Upstream node $srcId has not been executed before $nodeId")
                        resolvedInputs[inName] = upstream.outputs.getOrNull(slot)
                    } else {
                        resolvedInputs[inName] = decodePrimitive(rawVal)
                    }
                }

                onEvent(ExecutionEvent.Executing(promptId, nodeId))
                logger.info("Executing node {} ({})", nodeId, def.classType)

                val ctx = NodeExecutionContext(
                    promptId = promptId,
                    nodeId = nodeId,
                    promptJson = promptJsonStr,
                    workflowJson = workflowJson,
                    checkCancelledFn = {
                        if (interruptRequested.get()) throw InterruptedExecutionException(nodeId)
                    },
                    progressFn = { step, total, preview ->
                        onEvent(ExecutionEvent.Progress(promptId, nodeId, step, total, preview))
                    },
                )

                val nodeResult = def.execute(ctx, NodeInputs(resolvedInputs))
                if (KomfyRuntimeSettings.emptyCacheBetweenNodes) {
                    runCatching { ai.komfyui.torch.TorchRuntime.emptyCache() }
                }
                results[nodeId] = nodeResult
                if (!def.isOutputNode) {
                    cache[nodeId] = CachedEntry(sig, nodeResult)
                }
                if (nodeResult.ui != null) {
                    uiOutputs[nodeId] = nodeResult.ui
                    onEvent(ExecutionEvent.Executed(promptId, nodeId, nodeResult.ui))
                }
            }

            onEvent(ExecutionEvent.Executing(promptId, null))
            onEvent(ExecutionEvent.ExecutionSuccess(promptId))
            return PromptExecutionResult(
                promptId = promptId,
                outputs = uiOutputs,
                nodeValues = results.mapValues { it.value.outputs },
                status = "success",
            )
        } catch (e: InterruptedExecutionException) {
            logger.info("Prompt {} interrupted at node {}", promptId, e.nodeId)
            onEvent(ExecutionEvent.ExecutionInterrupted(promptId, e.nodeId))
            onEvent(ExecutionEvent.Executing(promptId, null))
            return PromptExecutionResult(promptId, uiOutputs, results.mapValues { it.value.outputs }, "interrupted")
        } catch (e: CancellationException) {
            onEvent(ExecutionEvent.ExecutionInterrupted(promptId, currentNodeId))
            throw e
        } catch (e: Throwable) {
            logger.error("Error executing node {} ({}): {}", currentNodeId, currentNodeType, e.message, e)
            val err = ExecutionEvent.ExecutionError(
                promptId = promptId,
                nodeId = currentNodeId,
                nodeType = currentNodeType,
                exceptionMessage = e.message ?: e.toString(),
                exceptionType = e.javaClass.simpleName,
                traceback = e.stackTrace.take(15).map { it.toString() },
            )
            onEvent(err)
            onEvent(ExecutionEvent.Executing(promptId, null))
            return PromptExecutionResult(promptId, uiOutputs, results.mapValues { it.value.outputs }, "error", err)
        }
    }

    private fun computeExecutionOrder(prompt: PromptGraph): List<String> {
        // Find all output nodes (or fall back to sink nodes if none marked as output)
        val outputNodes = prompt.entries
            .filter { registry[it.value.classType]?.isOutputNode == true }
            .map { it.key }
            .ifEmpty { prompt.keys.toList() }

        val order = mutableListOf<String>()
        val state = HashMap<String, Int>() // 0=unvisited, 1=visiting, 2=visited

        fun dfs(nodeId: String) {
            when (state[nodeId]) {
                2 -> return
                1 -> error("Cycle detected in workflow graph involving node '$nodeId'")
            }
            state[nodeId] = 1
            val node = prompt[nodeId] ?: return
            for ((_, rawVal) in node.inputs) {
                if (isLinkRef(rawVal)) {
                    val srcId = rawVal.jsonArray[0].jsonPrimitive.content
                    dfs(srcId)
                }
            }
            state[nodeId] = 2
            order.add(nodeId)
        }

        for (outId in outputNodes) {
            dfs(outId)
        }
        return order
    }

    private fun isLinkRef(el: JsonElement): Boolean =
        el is JsonArray && el.size == 2 &&
            el[0] is JsonPrimitive && el[0].jsonPrimitive.isString &&
            el[1] is JsonPrimitive && el[1].jsonPrimitive.intOrNull != null

    private fun decodePrimitive(el: JsonElement): Any? = when (el) {
        is JsonNull -> null
        is JsonPrimitive -> {
            if (el.isString) el.content
            else el.booleanOrNull ?: el.longOrNull ?: el.doubleOrNull ?: el.content
        }
        else -> el
    }
}

class InterruptedExecutionException(val nodeId: String?) : RuntimeException("Execution interrupted at node $nodeId")
