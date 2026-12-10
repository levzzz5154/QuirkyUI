package ai.quirkyui.core

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ensureActive
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.awt.image.BufferedImage
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.coroutineContext
import kotlin.random.Random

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
    data class NodeFinished(
        val promptId: String,
        val nodeId: String,
        val elapsedMs: Long,
        val cached: Boolean,
    ) : ExecutionEvent()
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
    data class CustomEvent(
        val promptId: String,
        val nodeId: String?,
        val eventType: String,
        val data: JsonObject,
    ) : ExecutionEvent()
}

data class PromptExecutionResult(
    val promptId: String,
    val outputs: Map<String, JsonObject>,
    val nodeValues: Map<String, List<Any?>>,
    val status: String,
    val error: ExecutionEvent.ExecutionError? = null,
    val nodeTimingsMs: Map<String, Long> = emptyMap(),
)

private data class CachedEntry(
    val signature: String,
    val result: NodeResult,
)

/** Internal wrapper marking an output slot emitted with `OutputSpec.isList = true` or produced by list fan-out. */
private class ListOutputPayload(val items: List<Any?>)

/**
 * ComfyUI Execution v2 compatible DAG execution engine supporting:
 * - Demand-driven reachability pruning & cycle detection
 * - Lazy input evaluation (`checkLazyStatus`) — skips unrequested branches
 * - `ExecutionBlocker` clean downstream branch halting
 * - `INPUT_IS_LIST` / `OUTPUT_IS_LIST` automatic list iteration & collection
 * - Dynamic graph expansion (`NodeResult.expand`) with isolated node namespacing
 * - `IS_CHANGED` cache invalidation (e.g. file mtime / NaN always-dirty)
 * - `VALIDATE_INPUTS` custom validation hooks
 * - Automatic `{a|b}` dynamic prompt evaluation for `dynamicPrompts = true` inputs
 * - Configurable caching (`CLASSIC`, `LRU`, `NONE`) + per-node timing telemetry
 * - Live WebSocket-compatible progress, latent preview, and interrupt hooks
 */
class ExecutionEngine(
    val registry: NodeRegistry,
) {
    private val logger = LoggerFactory.getLogger(ExecutionEngine::class.java)
    private val cacheLock = Any()
    // Access-ordered LinkedHashMap for LRU + Classic cache policies
    private val cache = LinkedHashMap<String, CachedEntry>(64, 0.75f, true)
    private val interruptRequested = AtomicBoolean(false)

    fun requestInterrupt() {
        interruptRequested.set(true)
    }

    fun clearCache() {
        synchronized(cacheLock) {
            cache.clear()
        }
    }

    private fun getCached(key: String): CachedEntry? = synchronized(cacheLock) { cache[key] }

    private fun putCached(key: String, entry: CachedEntry) {
        when (QuirkyRuntimeSettings.cacheMode) {
            ExecutionCacheMode.NONE -> return
            ExecutionCacheMode.CLASSIC -> synchronized(cacheLock) { cache[key] = entry }
            ExecutionCacheMode.LRU -> synchronized(cacheLock) {
                cache[key] = entry
                val maxEntries = QuirkyRuntimeSettings.cacheLruLimit.coerceAtLeast(4)
                val it = cache.entries.iterator()
                while (cache.size > maxEntries && it.hasNext()) {
                    it.next()
                    it.remove()
                }
            }
        }
    }

    private fun removeCached(key: String) {
        synchronized(cacheLock) { cache.remove(key) }
    }

    private fun isValueValid(v: Any?): Boolean = when (v) {
        is CacheableResource -> v.isCacheValid
        is Latent -> !v.samples.isClosed && v.noiseMask?.isClosed != true
        is ImageBatch -> !v.tensor.isClosed
        is ListOutputPayload -> v.items.all(::isValueValid)
        is List<*> -> v.all { item ->
            when (item) {
                is ConditioningEntry -> !item.cond.isClosed
                else -> isValueValid(item)
            }
        }
        else -> true
    }

    private fun isCachedResultValid(result: NodeResult): Boolean =
        result.outputs.all(::isValueValid)

    fun validate(prompt: PromptGraph): List<String> {
        val errors = mutableListOf<String>()
        for ((nodeId, node) in prompt) {
            val def = registry[node.classType]
            if (def == null) {
                errors.add("Node $nodeId references unknown class_type '${node.classType}'")
                continue
            }
            val literalValues = LinkedHashMap<String, Any?>()
            val connectedTypes = LinkedHashMap<String, String>()
            for ((inName, inVal) in node.inputs) {
                if (isLinkRef(inVal)) {
                    val srcId = inVal.jsonArray[0].jsonPrimitive.content
                    val srcSlot = inVal.jsonArray[1].jsonPrimitive.int
                    val srcNode = prompt[srcId]
                    if (srcNode == null) {
                        errors.add("Node $nodeId input '$inName' links to missing node '$srcId'")
                    } else {
                        val srcDef = registry[srcNode.classType]
                        val srcOutType = srcDef?.outputs?.getOrNull(srcSlot)?.type ?: "*"
                        connectedTypes[inName] = srcOutType
                    }
                } else {
                    literalValues[inName] = decodePrimitive(inVal)
                }
            }
            def.validateInputs?.let { validator ->
                val msg = runCatching { validator(NodeInputs(literalValues)) }.getOrElse { it.message ?: "validation failed" }
                if (!msg.isNullOrBlank()) {
                    errors.add("Node $nodeId (${node.classType}): $msg")
                }
            }
            def.validateInputsWithTypes?.let { validator ->
                val msg = runCatching { validator(NodeInputs(literalValues), connectedTypes) }.getOrElse { it.message ?: "validation failed" }
                if (!msg.isNullOrBlank()) {
                    errors.add("Node $nodeId (${node.classType}): $msg")
                }
            }
        }
        // Check static cycle errors across all nodes
        val state = HashMap<String, Int>()
        fun checkCycle(nid: String) {
            when (state[nid]) {
                2 -> return
                1 -> {
                    errors.add("Cycle detected in workflow graph involving node '$nid'")
                    return
                }
            }
            state[nid] = 1
            val n = prompt[nid]
            if (n != null) {
                for ((_, rawVal) in n.inputs) {
                    if (isLinkRef(rawVal)) {
                        val srcId = rawVal.jsonArray[0].jsonPrimitive.content
                        if (srcId in prompt) checkCycle(srcId)
                    }
                }
            }
            state[nid] = 2
        }
        for (nid in prompt.keys) checkCycle(nid)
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

        // Apply cache retention policy at prompt start
        when (QuirkyRuntimeSettings.cacheMode) {
            ExecutionCacheMode.NONE -> clearCache()
            ExecutionCacheMode.CLASSIC -> synchronized(cacheLock) {
                cache.keys.retainAll { key -> key in prompt || key.substringBefore(".exp.") in prompt }
            }
            ExecutionCacheMode.LRU -> Unit
        }

        // Mutable working prompt (allows dynamic `expand` subgraphs to register new nodes on the fly)
        val workingPrompt = LinkedHashMap<String, PromptNode>(prompt)
        val promptJsonStr = WorkflowJson.encodePrompt(prompt)
        val dynamicRng = Random(System.nanoTime())

        // Per-run memoization
        val results = LinkedHashMap<String, NodeResult>()
        val signatures = LinkedHashMap<String, String>()
        val cachedNodesReported = LinkedHashSet<String>()
        val uiOutputs = LinkedHashMap<String, JsonObject>()
        val timingsMs = LinkedHashMap<String, Long>()
        val visiting = HashSet<String>()

        var currentNodeId: String? = null
        var currentNodeType: String? = null

        fun resolveOutputSlot(res: NodeResult, def: NodeDefinition, slotIdx: Int): Any? {
            val raw = res.outputs.getOrNull(slotIdx)
            if (raw is ListOutputPayload) return raw
            val outSpec = def.outputs.getOrNull(slotIdx)
            return if (outSpec?.isList == true && raw is List<*>) ListOutputPayload(raw) else raw
        }

        fun evaluateDynamicInput(spec: InputSpec?, value: Any?): Any? {
            if (spec is InputSpec.StringInput && spec.dynamicPrompts && value is String) {
                return DynamicPromptEvaluator.evaluate(value, dynamicRng)
            }
            return value
        }

        fun buildExecContext(nodeId: String): NodeExecutionContext = NodeExecutionContext(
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
            dynPrompt = DynamicPromptView(prompt, workingPrompt),
            customEventFn = { eventType, data ->
                onEvent(ExecutionEvent.CustomEvent(promptId, nodeId, eventType, data))
            },
        )

        suspend fun executeNodeSingle(
            nodeId: String,
            def: NodeDefinition,
            resolvedInputs: Map<String, Any?>,
        ): NodeResult {
            // Propagate ExecutionBlocker if any evaluated input is blocked
            val blocker = resolvedInputs.values.firstOrNull { it is ExecutionBlocker } as? ExecutionBlocker
            if (blocker != null) {
                val blockedOuts = List(def.outputs.size) { blocker }
                return NodeResult(outputs = blockedOuts, ui = null)
            }

            val ctx = buildExecContext(nodeId)
            return def.execute(ctx, NodeInputs(resolvedInputs))
        }

        suspend fun evaluateNode(nodeId: String): NodeResult {
            results[nodeId]?.let { return it }
            coroutineContext.ensureActive()
            if (interruptRequested.get()) throw InterruptedExecutionException(nodeId)
            if (!visiting.add(nodeId)) {
                error("Cycle detected during execution involving node '$nodeId'")
            }

            try {
                val node = workingPrompt[nodeId]
                    ?: error("Missing node '$nodeId' during execution")
                val def = registry[node.classType]
                    ?: error("Unknown class_type '${node.classType}' on node '$nodeId'")

                val inputSpecsByName = LinkedHashMap<String, InputSpec>().apply {
                    for (spec in def.inputs) {
                        put(spec.name, spec)
                        if (spec is InputSpec.DynamicCombo) {
                            for (subList in spec.options.values) {
                                for (sub in subList) putIfAbsent(sub.name, sub)
                            }
                        }
                    }
                }
                val autogrowSpecs = def.inputs.filterIsInstance<InputSpec.Autogrow>()
                val lazyInputNames = def.inputs
                    .filterIsInstance<InputSpec.Link>()
                    .filter { it.lazy }
                    .map { it.name }
                    .toSet()
                val lazyAutogrowPrefixes = autogrowSpecs.filter { it.lazy }.map { it.prefix }

                val resolvedInputs = LinkedHashMap<String, Any?>()
                val depSignatures = LinkedHashMap<String, String>()
                val deferredLazyLinks = LinkedHashMap<String, Pair<String, Int>>() // inputName -> (srcId, slot)

                // Inject declared hidden inputs (`UNIQUE_ID`, `PROMPT`, `EXTRA_PNGINFO`, `DYNPROMPT`)
                if (def.hiddenInputs.isNotEmpty()) {
                    val dynView = DynamicPromptView(prompt, workingPrompt)
                    for ((hName, hType) in def.hiddenInputs) {
                        resolvedInputs[hName] = when (hType) {
                            HiddenInput.UNIQUE_ID.wireName -> nodeId
                            HiddenInput.PROMPT.wireName -> prompt
                            HiddenInput.EXTRA_PNGINFO.wireName -> workflowJson
                            HiddenInput.DYNPROMPT.wireName -> dynView
                            else -> null
                        }
                    }
                }

                // Pass 1: Decode literals (with dynamic prompts) and evaluate non-lazy linked inputs
                for (inName in node.inputs.keys.sorted()) {
                    val rawVal = node.inputs[inName]!!
                    if (isLinkRef(rawVal)) {
                        val srcId = rawVal.jsonArray[0].jsonPrimitive.content
                        val slot = rawVal.jsonArray[1].jsonPrimitive.int
                        val isLazy = inName in lazyInputNames || lazyAutogrowPrefixes.any { inName.startsWith(it) }
                        if (isLazy && def.checkLazyStatus != null) {
                            deferredLazyLinks[inName] = srcId to slot
                        } else {
                            val srcRes = evaluateNode(srcId)
                            val srcDef = registry[workingPrompt[srcId]!!.classType]!!
                            resolvedInputs[inName] = resolveOutputSlot(srcRes, srcDef, slot)
                            depSignatures[inName] = "LINK(${signatures[srcId] ?: srcId}:$slot)"
                        }
                    } else {
                        val decoded = evaluateDynamicInput(inputSpecsByName[inName], decodePrimitive(rawVal))
                        resolvedInputs[inName] = decoded
                        depSignatures[inName] = decoded?.toString() ?: "null"
                    }
                }

                // Pass 2: Ask lazy-aware nodes which lazy inputs are actually needed
                if (deferredLazyLinks.isNotEmpty()) {
                    val neededLazy = def.checkLazyStatus?.invoke(
                        NodeInputs(resolvedInputs),
                        deferredLazyLinks.keys.toList(),
                    ) ?: deferredLazyLinks.keys.toList()
                    for (inName in neededLazy) {
                        val (srcId, slot) = deferredLazyLinks[inName] ?: continue
                        val srcRes = evaluateNode(srcId)
                        val srcDef = registry[workingPrompt[srcId]!!.classType]!!
                        resolvedInputs[inName] = resolveOutputSlot(srcRes, srcDef, slot)
                        depSignatures[inName] = "LINK(${signatures[srcId] ?: srcId}:$slot)"
                    }
                }

                // Collect V3 Autogrow prefix* slots into an ordered list under `resolvedInputs[autogrow.name]`
                for (ag in autogrowSpecs) {
                    val matched = resolvedInputs.entries
                        .filter { (k, _) -> k.startsWith(ag.prefix) && k != ag.name }
                        .sortedWith(compareBy({ it.key.removePrefix(ag.prefix).toIntOrNull() ?: Int.MAX_VALUE }, { it.key }))
                        .map { it.value }
                    if (matched.isNotEmpty() || ag.name !in resolvedInputs) {
                        resolvedInputs[ag.name] = matched
                    }
                }

                // Evaluate NOT_IDEMPOTENT & IS_CHANGED invalidation token (NaN = always dirty, like ComfyUI)
                var forceUncached = def.notIdempotent
                val rawChangedToken: Any? = when {
                    def.isChangedWithContext != null -> runCatching {
                        def.isChangedWithContext.invoke(buildExecContext(nodeId), NodeInputs(resolvedInputs))
                    }.getOrNull()
                    def.isChanged != null -> runCatching {
                        def.isChanged.invoke(NodeInputs(resolvedInputs))
                    }.getOrNull()
                    else -> null
                }
                val isChangedToken = if (def.isChangedWithContext != null || def.isChanged != null) {
                    if (rawChangedToken is Double && rawChangedToken.isNaN()) {
                        forceUncached = true
                        "NaN_${System.nanoTime()}"
                    } else if (rawChangedToken is Float && rawChangedToken.isNaN()) {
                        forceUncached = true
                        "NaN_${System.nanoTime()}"
                    } else {
                        rawChangedToken?.toString() ?: "null"
                    }
                } else null

                // Compute content signature for this node
                val sig = buildString {
                    append(node.classType).append('|')
                    for (k in depSignatures.keys.sorted()) {
                        append(k).append('=').append(depSignatures[k]).append(';')
                    }
                    if (isChangedToken != null) {
                        append("__changed=").append(isChangedToken).append(';')
                    }
                }
                signatures[nodeId] = sig

                // Check cache hit (matches ComfyUI: output nodes like SaveImage are also cached when all inputs are unchanged)
                val cachedEntry = if (!forceUncached && QuirkyRuntimeSettings.cacheMode != ExecutionCacheMode.NONE) {
                    getCached(nodeId)
                } else null

                if (cachedEntry != null && cachedEntry.signature == sig && isCachedResultValid(cachedEntry.result)) {
                    results[nodeId] = cachedEntry.result
                    cachedEntry.result.ui?.let { uiOutputs[nodeId] = it }
                    timingsMs[nodeId] = 0L
                    if (cachedNodesReported.add(nodeId)) {
                        onEvent(ExecutionEvent.ExecutionCached(promptId, listOf(nodeId)))
                    }
                    onEvent(ExecutionEvent.NodeFinished(promptId, nodeId, elapsedMs = 0L, cached = true))
                    return cachedEntry.result
                } else if (cachedEntry != null && !isCachedResultValid(cachedEntry.result)) {
                    removeCached(nodeId)
                }

                // Execute node (handling INPUT_IS_LIST and OUTPUT_IS_LIST fan-out!)
                currentNodeId = nodeId
                currentNodeType = node.classType
                onEvent(ExecutionEvent.Executing(promptId, nodeId))
                logger.info("Executing node {} ({})", nodeId, def.classType)
                val t0 = System.nanoTime()

                val hasListInput = resolvedInputs.values.any { it is ListOutputPayload }
                var rawResult: NodeResult = when {
                    def.inputIsList -> {
                        val listInputs = LinkedHashMap<String, Any?>()
                        for ((k, v) in resolvedInputs) {
                            listInputs[k] = when (v) {
                                is ListOutputPayload -> v.items
                                is ExecutionBlocker -> v
                                else -> listOf(v)
                            }
                        }
                        executeNodeSingle(nodeId, def, listInputs)
                    }
                    hasListInput -> {
                        val maxLen = resolvedInputs.values
                            .filterIsInstance<ListOutputPayload>()
                            .maxOfOrNull { it.items.size } ?: 0
                        if (maxLen == 0) {
                            NodeResult(outputs = List(def.outputs.size) { ListOutputPayload(emptyList()) })
                        } else {
                            val perSlotCollected = List(def.outputs.size) { mutableListOf<Any?>() }
                            var mergedUi: JsonObject? = null
                            for (idx in 0 until maxLen) {
                                val sliceInputs = LinkedHashMap<String, Any?>()
                                for ((k, v) in resolvedInputs) {
                                    sliceInputs[k] = if (v is ListOutputPayload) {
                                        if (v.items.isEmpty()) null
                                        else v.items[idx.coerceAtMost(v.items.lastIndex)]
                                    } else v
                                }
                                val r = executeNodeSingle(nodeId, def, sliceInputs)
                                val rUi = r.ui
                                if (rUi != null) {
                                    val prevUi = mergedUi
                                    mergedUi = if (prevUi == null) {
                                        rUi
                                    } else {
                                        buildJsonObject {
                                            for ((uk, uv) in prevUi) {
                                                val nextV = rUi[uk]
                                                if (uv is JsonArray && nextV is JsonArray) {
                                                    put(uk, buildJsonArray {
                                                        for (el in uv) add(el)
                                                        for (el in nextV) add(el)
                                                    })
                                                } else if (nextV != null) {
                                                    put(uk, nextV)
                                                } else {
                                                    put(uk, uv)
                                                }
                                            }
                                            for ((uk, uv) in rUi) {
                                                if (uk !in prevUi) put(uk, uv)
                                            }
                                        }
                                    }
                                }
                                for (s in perSlotCollected.indices) {
                                    val outVal = r.outputs.getOrNull(s)
                                    if (outVal is ListOutputPayload) {
                                        perSlotCollected[s].addAll(outVal.items)
                                    } else if (def.outputs.getOrNull(s)?.isList == true && outVal is List<*>) {
                                        perSlotCollected[s].addAll(outVal)
                                    } else {
                                        perSlotCollected[s].add(outVal)
                                    }
                                }
                            }
                            NodeResult(
                                outputs = perSlotCollected.map { ListOutputPayload(it) },
                                ui = mergedUi,
                            )
                        }
                    }
                    else -> executeNodeSingle(nodeId, def, resolvedInputs)
                }

                // Handle dynamic graph expansion (`NodeResult.expand`)
                val expandedGraph = rawResult.expand
                if (expandedGraph != null && expandedGraph.isNotEmpty()) {
                    val prefix = "$nodeId.exp."
                    val remappedIds = expandedGraph.keys.associateWith { "$prefix$it" }
                    for ((subId, subNode) in expandedGraph) {
                        val remappedInputs = LinkedHashMap<String, JsonElement>()
                        for ((k, v) in subNode.inputs) {
                            if (isLinkRef(v)) {
                                val targetSrc = v.jsonArray[0].jsonPrimitive.content
                                val slot = v.jsonArray[1].jsonPrimitive.int
                                val mappedSrc = remappedIds[targetSrc] ?: targetSrc
                                remappedInputs[k] = buildJsonArray { add(mappedSrc); add(slot) }
                            } else {
                                remappedInputs[k] = v
                            }
                        }
                        workingPrompt[remappedIds[subId]!!] = subNode.copy(inputs = remappedInputs)
                    }
                    // Execute any output nodes inside the expanded subgraph
                    for ((subId, subNode) in expandedGraph) {
                        if (registry[subNode.classType]?.isOutputNode == true) {
                            evaluateNode(remappedIds[subId]!!)
                        }
                    }
                    // Resolve node outputs that point to expanded sub-nodes (via JsonArray([subId, slot]) or Pair(subId, slot))
                    val resolvedExpandedOutputs = rawResult.outputs.map { outRef ->
                        when {
                            outRef is JsonArray && isLinkRef(outRef) -> {
                                val subSrc = outRef[0].jsonPrimitive.content
                                val slot = outRef[1].jsonPrimitive.int
                                val mappedId = remappedIds[subSrc] ?: subSrc
                                val subRes = evaluateNode(mappedId)
                                val subDef = registry[workingPrompt[mappedId]!!.classType]!!
                                resolveOutputSlot(subRes, subDef, slot)
                            }
                            outRef is Pair<*, *> && outRef.first is String && outRef.second is Int -> {
                                val subSrc = outRef.first as String
                                val slot = outRef.second as Int
                                val mappedId = remappedIds[subSrc] ?: subSrc
                                val subRes = evaluateNode(mappedId)
                                val subDef = registry[workingPrompt[mappedId]!!.classType]!!
                                resolveOutputSlot(subRes, subDef, slot)
                            }
                            else -> outRef
                        }
                    }
                    rawResult = NodeResult(outputs = resolvedExpandedOutputs, ui = rawResult.ui)
                }

                // Wrap list outputs uniformly for downstream consumers
                val normalizedOutputs = rawResult.outputs.mapIndexed { idx, value ->
                    if (value is ListOutputPayload) value
                    else if (def.outputs.getOrNull(idx)?.isList == true && value is List<*>) ListOutputPayload(value)
                    else value
                }
                val finalResult = NodeResult(outputs = normalizedOutputs, ui = rawResult.ui)

                val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
                timingsMs[nodeId] = elapsedMs

                if (QuirkyRuntimeSettings.emptyCacheBetweenNodes) {
                    runCatching { ai.quirkyui.torch.TorchRuntime.emptyCache() }
                }
                results[nodeId] = finalResult
                if (!forceUncached && finalResult.outputs.none { it is ExecutionBlocker }) {
                    putCached(nodeId, CachedEntry(sig, finalResult))
                }
                if (finalResult.ui != null) {
                    uiOutputs[nodeId] = finalResult.ui
                    onEvent(ExecutionEvent.Executed(promptId, nodeId, finalResult.ui))
                }
                onEvent(ExecutionEvent.NodeFinished(promptId, nodeId, elapsedMs = elapsedMs, cached = false))
                return finalResult
            } finally {
                visiting.remove(nodeId)
            }
        }

        // Determine root output nodes to drive demand-driven evaluation
        val outputNodes = prompt.entries
            .filter { registry[it.value.classType]?.isOutputNode == true }
            .map { it.key }
            .ifEmpty { prompt.keys.toList() }

        fun unwrapNodeValues(): Map<String, List<Any?>> = results.mapValues { (_, res) ->
            res.outputs.map { v -> if (v is ListOutputPayload) v.items else v }
        }

        try {
            for (outId in outputNodes) {
                evaluateNode(outId)
            }
            onEvent(ExecutionEvent.Executing(promptId, null))
            onEvent(ExecutionEvent.ExecutionSuccess(promptId))
            return PromptExecutionResult(
                promptId = promptId,
                outputs = uiOutputs,
                nodeValues = unwrapNodeValues(),
                status = "success",
                nodeTimingsMs = timingsMs,
            )
        } catch (e: InterruptedExecutionException) {
            logger.info("Prompt {} interrupted at node {}", promptId, e.nodeId)
            onEvent(ExecutionEvent.ExecutionInterrupted(promptId, e.nodeId))
            onEvent(ExecutionEvent.Executing(promptId, null))
            return PromptExecutionResult(promptId, uiOutputs, unwrapNodeValues(), "interrupted", nodeTimingsMs = timingsMs)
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
            return PromptExecutionResult(promptId, uiOutputs, unwrapNodeValues(), "error", err, nodeTimingsMs = timingsMs)
        }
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
