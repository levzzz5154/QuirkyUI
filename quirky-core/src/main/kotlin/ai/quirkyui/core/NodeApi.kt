package ai.quirkyui.core

import kotlinx.serialization.json.*
import java.awt.image.BufferedImage
import java.util.concurrent.ConcurrentHashMap

/**
 * ComfyUI hidden input tokens emitted under `/object_info` -> `input.hidden`.
 */
enum class HiddenInput(val wireName: String) {
    PROMPT("PROMPT"),
    EXTRA_PNGINFO("EXTRA_PNGINFO"),
    UNIQUE_ID("UNIQUE_ID"),
    DYNPROMPT("DYNPROMPT"),
}

/**
 * ComfyUI `DYNPROMPT` runtime view passed via [NodeExecutionContext.dynPrompt], allowing nodes
 * to inspect the live executing prompt graph (upstream/downstream nodes, links, original prompt).
 */
class DynamicPromptView(
    private val originalPrompt: PromptGraph,
    private val workingPrompt: Map<String, PromptNode>,
) {
    fun getOriginalPrompt(): PromptGraph = originalPrompt
    fun allNodeIds(): Set<String> = workingPrompt.keys.toSet()
    fun getNode(nodeId: String): PromptNode? = workingPrompt[nodeId]
    fun hasNode(nodeId: String): Boolean = nodeId in workingPrompt

    fun getInputLink(nodeId: String, inputName: String): Pair<String, Int>? {
        val raw = workingPrompt[nodeId]?.inputs?.get(inputName) as? JsonArray ?: return null
        if (raw.size != 2) return null
        val srcId = (raw[0] as? JsonPrimitive)?.contentOrNull ?: return null
        val slot = (raw[1] as? JsonPrimitive)?.intOrNull ?: return null
        return srcId to slot
    }

    fun getUpstreamNodeIds(nodeId: String): List<String> {
        val node = workingPrompt[nodeId] ?: return emptyList()
        return node.inputs.values.mapNotNull { el ->
            val arr = el as? JsonArray ?: return@mapNotNull null
            if (arr.size == 2) (arr[0] as? JsonPrimitive)?.contentOrNull else null
        }.distinct()
    }

    fun getDownstreamNodeIds(nodeId: String): List<String> {
        val out = mutableListOf<String>()
        for ((id, node) in workingPrompt) {
            for (v in node.inputs.values) {
                val arr = v as? JsonArray ?: continue
                if (arr.size == 2 && (arr[0] as? JsonPrimitive)?.contentOrNull == nodeId) {
                    out.add(id)
                    break
                }
            }
        }
        return out
    }
}

/**
 * Specification for a node input parameter (matching ComfyUI's `/object_info` V1/V2 and V3 schema).
 */
sealed class InputSpec {
    abstract val name: String
    abstract val type: String
    abstract val required: Boolean
    abstract val tooltip: String?
    open val forceInput: Boolean get() = false
    open val defaultInput: Boolean get() = false
    open val advanced: Boolean get() = false

    abstract fun toObjectInfoJson(): JsonArray

    data class Link(
        override val name: String,
        override val type: String,
        override val required: Boolean = true,
        override val tooltip: String? = null,
        val lazy: Boolean = false,
        val allowedTypes: List<String> = emptyList(),
        val matchGroup: String? = null,
        override val advanced: Boolean = false,
    ) : InputSpec() {
        constructor(
            name: String,
            type: String,
            required: Boolean,
            tooltip: String?,
            lazy: Boolean,
        ) : this(name, type, required, tooltip, lazy, emptyList(), null, false)

        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            val effectiveTypes = if (allowedTypes.isNotEmpty()) allowedTypes else listOf(type)
            if (effectiveTypes.size > 1) {
                add(effectiveTypes.joinToString(","))
            } else {
                add(effectiveTypes.first())
            }
            if (tooltip != null || lazy || allowedTypes.size > 1 || matchGroup != null || advanced) {
                add(buildJsonObject {
                    if (tooltip != null) put("tooltip", tooltip)
                    if (lazy) put("lazy", true)
                    if (allowedTypes.size > 1) {
                        put("multi_types", buildJsonArray { allowedTypes.forEach { add(it) } })
                    }
                    if (matchGroup != null) put("match_type", matchGroup)
                    if (advanced) put("advanced", true)
                })
            }
        }
    }

    data class IntInput(
        override val name: String,
        val default: Long = 0L,
        val min: Long = Long.MIN_VALUE / 2,
        val max: Long = Long.MAX_VALUE / 2,
        val step: Long = 1L,
        val controlAfterGenerate: Boolean = false,
        override val required: Boolean = true,
        override val tooltip: String? = null,
        val display: String? = null,
        override val forceInput: Boolean = false,
        override val defaultInput: Boolean = false,
        override val advanced: Boolean = false,
    ) : InputSpec() {
        constructor(
            name: String,
            default: Long,
            min: Long,
            max: Long,
            step: Long,
            controlAfterGenerate: Boolean,
            required: Boolean,
            tooltip: String?,
        ) : this(name, default, min, max, step, controlAfterGenerate, required, tooltip, null, false, false, false)

        override val type: String = "INT"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("INT")
            add(buildJsonObject {
                put("default", default)
                put("min", min)
                put("max", max)
                put("step", step)
                if (controlAfterGenerate) put("control_after_generate", true)
                if (display != null) put("display", display)
                if (forceInput) put("forceInput", true)
                if (defaultInput) put("defaultInput", true)
                if (advanced) put("advanced", true)
                if (tooltip != null) put("tooltip", tooltip)
            })
        }
    }

    data class FloatInput(
        override val name: String,
        val default: Double = 0.0,
        val min: Double = -1e9,
        val max: Double = 1e9,
        val step: Double = 0.01,
        val round: Double? = null,
        override val required: Boolean = true,
        override val tooltip: String? = null,
        val display: String? = null,
        override val forceInput: Boolean = false,
        override val defaultInput: Boolean = false,
        override val advanced: Boolean = false,
    ) : InputSpec() {
        constructor(
            name: String,
            default: Double,
            min: Double,
            max: Double,
            step: Double,
            round: Double?,
            required: Boolean,
            tooltip: String?,
        ) : this(name, default, min, max, step, round, required, tooltip, null, false, false, false)

        override val type: String = "FLOAT"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("FLOAT")
            add(buildJsonObject {
                put("default", default)
                put("min", min)
                put("max", max)
                put("step", step)
                if (round != null) put("round", round)
                if (display != null) put("display", display)
                if (forceInput) put("forceInput", true)
                if (defaultInput) put("defaultInput", true)
                if (advanced) put("advanced", true)
                if (tooltip != null) put("tooltip", tooltip)
            })
        }
    }

    data class StringInput(
        override val name: String,
        val default: String = "",
        val multiline: Boolean = false,
        val dynamicPrompts: Boolean = false,
        override val required: Boolean = true,
        override val tooltip: String? = null,
        val placeholder: String? = null,
        override val forceInput: Boolean = false,
        override val defaultInput: Boolean = false,
        override val advanced: Boolean = false,
    ) : InputSpec() {
        constructor(
            name: String,
            default: String,
            multiline: Boolean,
            dynamicPrompts: Boolean,
            required: Boolean,
            tooltip: String?,
        ) : this(name, default, multiline, dynamicPrompts, required, tooltip, null, false, false, false)

        override val type: String = "STRING"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("STRING")
            add(buildJsonObject {
                put("default", default)
                if (multiline) put("multiline", true)
                if (dynamicPrompts) put("dynamicPrompts", true)
                if (placeholder != null) put("placeholder", placeholder)
                if (forceInput) put("forceInput", true)
                if (defaultInput) put("defaultInput", true)
                if (advanced) put("advanced", true)
                if (tooltip != null) put("tooltip", tooltip)
            })
        }
    }

    data class BoolInput(
        override val name: String,
        val default: Boolean = false,
        override val required: Boolean = true,
        override val tooltip: String? = null,
        val labelOn: String? = null,
        val labelOff: String? = null,
        override val forceInput: Boolean = false,
        override val defaultInput: Boolean = false,
        override val advanced: Boolean = false,
    ) : InputSpec() {
        constructor(
            name: String,
            default: Boolean,
            required: Boolean,
            tooltip: String?,
        ) : this(name, default, required, tooltip, null, null, false, false, false)

        override val type: String = "BOOLEAN"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("BOOLEAN")
            add(buildJsonObject {
                put("default", default)
                if (labelOn != null) put("label_on", labelOn)
                if (labelOff != null) put("label_off", labelOff)
                if (forceInput) put("forceInput", true)
                if (defaultInput) put("defaultInput", true)
                if (advanced) put("advanced", true)
                if (tooltip != null) put("tooltip", tooltip)
            })
        }
    }

    data class ComboInput(
        override val name: String,
        val optionsProvider: () -> List<String>,
        val default: String? = null,
        override val required: Boolean = true,
        override val tooltip: String? = null,
        val imageUpload: Boolean = false,
        val audioUpload: Boolean = false,
        override val forceInput: Boolean = false,
        override val defaultInput: Boolean = false,
        override val advanced: Boolean = false,
    ) : InputSpec() {
        constructor(
            name: String,
            optionsProvider: () -> List<String>,
            default: String?,
            required: Boolean,
            tooltip: String?,
        ) : this(name, optionsProvider, default, required, tooltip, false, false, false, false, false)

        override val type: String = "COMBO"
        val options: List<String> get() = optionsProvider()

        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            val opts = optionsProvider()
            add(buildJsonArray { opts.forEach { add(it) } })
            if (default != null || tooltip != null || imageUpload || audioUpload || forceInput || defaultInput || advanced) {
                add(buildJsonObject {
                    if (default != null) put("default", default)
                    if (imageUpload) put("image_upload", true)
                    if (audioUpload) put("audio_upload", true)
                    if (forceInput) put("forceInput", true)
                    if (defaultInput) put("defaultInput", true)
                    if (advanced) put("advanced", true)
                    if (tooltip != null) put("tooltip", tooltip)
                })
            }
        }
    }

    /**
     * ComfyUI V3 `Autogrow` variadic input slot template (e.g. `image_0`, `image_1`, ...).
     * During execution, [ExecutionEngine] collects matching `prefix*` inputs into a `List<Any?>`
     * under `inputs[name]` (while keeping the individual `prefix*` keys available).
     */
    data class Autogrow(
        override val name: String,
        val valueType: String = "*",
        val prefix: String = "${name}_",
        val min: Int = 1,
        val max: Int = 16,
        override val required: Boolean = false,
        override val tooltip: String? = null,
        val lazy: Boolean = false,
    ) : InputSpec() {
        override val type: String = "COMFY_AUTOGROW_V3"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("COMFY_AUTOGROW_V3")
            add(buildJsonObject {
                put("template", buildJsonObject {
                    put("prefix", prefix)
                    put("min", min)
                    put("max", max)
                    put("input", buildJsonArray { add(valueType) })
                })
                if (lazy) put("lazy", true)
                if (tooltip != null) put("tooltip", tooltip)
            })
        }
    }

    /**
     * ComfyUI V3 `DynamicCombo` input whose selection reveals conditional sub-inputs per choice.
     */
    data class DynamicCombo(
        override val name: String,
        val options: Map<String, List<InputSpec>>,
        val default: String? = options.keys.firstOrNull(),
        override val required: Boolean = true,
        override val tooltip: String? = null,
    ) : InputSpec() {
        override val type: String = "COMFY_DYNAMICCOMBO_V3"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("COMFY_DYNAMICCOMBO_V3")
            add(buildJsonObject {
                if (default != null) put("default", default)
                if (tooltip != null) put("tooltip", tooltip)
                put("options", buildJsonArray {
                    for ((key, subSpecs) in options) {
                        add(buildJsonObject {
                            put("key", key)
                            put("inputs", buildJsonObject {
                                put("required", buildJsonObject {
                                    subSpecs.filter { it.required }.forEach { put(it.name, it.toObjectInfoJson()) }
                                })
                                val opt = subSpecs.filter { !it.required }
                                if (opt.isNotEmpty()) {
                                    put("optional", buildJsonObject {
                                        opt.forEach { put(it.name, it.toObjectInfoJson()) }
                                    })
                                }
                            })
                        })
                    }
                })
            })
        }
    }
}

data class OutputSpec(
    val name: String,
    val type: String,
    val isList: Boolean = false,
    val tooltip: String? = null,
    val matchGroup: String? = null,
) {
    constructor(name: String, type: String, isList: Boolean) : this(name, type, isList, null, null)
}

class NodeExecutionContext(
    val promptId: String,
    val nodeId: String,
    val promptJson: String? = null,
    val workflowJson: String? = null,
    private val checkCancelledFn: () -> Unit = {},
    private val progressFn: (step: Int, total: Int, preview: BufferedImage?) -> Unit = { _, _, _ -> },
    val dynPrompt: DynamicPromptView? = null,
    private val customEventFn: ((eventType: String, data: JsonObject) -> Unit)? = null,
) {
    constructor(
        promptId: String,
        nodeId: String,
        promptJson: String?,
        workflowJson: String?,
        checkCancelledFn: () -> Unit,
        progressFn: (step: Int, total: Int, preview: BufferedImage?) -> Unit,
    ) : this(promptId, nodeId, promptJson, workflowJson, checkCancelledFn, progressFn, null, null)

    fun checkCancelled() = checkCancelledFn()
    fun reportProgress(step: Int, total: Int, preview: BufferedImage? = null) = progressFn(step, total, preview)

    /**
     * Broadcasts a custom WebSocket JSON event to connected clients (ComfyUI `PromptServer.instance.send_sync` parity).
     * Falls back to [PluginServerRegistry.sendSync] when executed outside a server-managed event callback.
     */
    fun sendEvent(type: String, data: JsonObject) {
        val fn = customEventFn
        if (fn != null) fn(type, data) else PluginServerRegistry.sendSync(type, data)
    }
}

class NodeInputs(private val values: Map<String, Any?>) {
    operator fun get(name: String): Any? = values[name]
    fun contains(name: String): Boolean = name in values

    @Suppress("UNCHECKED_CAST")
    fun <T> require(name: String): T =
        values[name] as? T ?: error("Missing or mismatched required input '$name' (got ${values[name]?.javaClass?.simpleName})")

    @Suppress("UNCHECKED_CAST")
    fun <T> optional(name: String): T? = values[name] as? T

    fun int(name: String, default: Int = 0): Int = when (val v = values[name]) {
        is Number -> v.toInt()
        is String -> v.toIntOrNull() ?: default
        else -> default
    }

    fun long(name: String, default: Long = 0L): Long = when (val v = values[name]) {
        is Number -> v.toLong()
        is String -> v.toLongOrNull() ?: default
        else -> default
    }

    fun float(name: String, default: Float = 0f): Float = when (val v = values[name]) {
        is Number -> v.toFloat()
        is String -> v.toFloatOrNull() ?: default
        else -> default
    }

    fun double(name: String, default: Double = 0.0): Double = when (val v = values[name]) {
        is Number -> v.toDouble()
        is String -> v.toDoubleOrNull() ?: default
        else -> default
    }

    fun string(name: String, default: String = ""): String = values[name]?.toString() ?: default

    fun bool(name: String, default: Boolean = false): Boolean = when (val v = values[name]) {
        is Boolean -> v
        is String -> v.equals("true", ignoreCase = true)
        is Number -> v.toInt() != 0
        else -> default
    }
}

/**
 * ComfyUI Execution v2 sentinel returned from a node output to halt downstream execution
 * cleanly without triggering an error (e.g. inactive branch of a Switch/Router node).
 */
data class ExecutionBlocker(
    val message: String? = null,
)

/**
 * Evaluates ComfyUI dynamic prompt syntax `{opt1|opt2|{nested1|nested2}}` and `{2$$opt1|opt2|opt3}`
 * with escaped brace support (`\{`, `\}`, `\|`).
 */
object DynamicPromptEvaluator {
    fun containsDynamicSyntax(text: String): Boolean {
        var i = 0
        while (i < text.length) {
            if (text[i] == '\\') {
                i += 2
                continue
            }
            if (text[i] == '{') return true
            i++
        }
        return false
    }

    fun evaluate(text: String, rng: kotlin.random.Random = kotlin.random.Random.Default): String {
        if (!containsDynamicSyntax(text)) return text
        val (out, _) = parseSegment(text, 0, stopAtBrace = false, rng = rng)
        return out
    }

    private fun parseSegment(
        text: String,
        start: Int,
        stopAtBrace: Boolean,
        rng: kotlin.random.Random,
    ): Pair<String, Int> {
        val sb = StringBuilder()
        var i = start
        while (i < text.length) {
            val c = text[i]
            when {
                c == '\\' && i + 1 < text.length -> {
                    val next = text[i + 1]
                    if (next == '{' || next == '}' || next == '|') {
                        sb.append(next)
                    } else {
                        sb.append(c).append(next)
                    }
                    i += 2
                }
                c == '{' -> {
                    val (chosen, nextIdx) = parseChoiceBlock(text, i + 1, rng)
                    sb.append(chosen)
                    i = nextIdx
                }
                stopAtBrace && (c == '}' || c == '|') -> {
                    return sb.toString() to i
                }
                else -> {
                    sb.append(c)
                    i++
                }
            }
        }
        return sb.toString() to i
    }

    private fun parseChoiceBlock(
        text: String,
        start: Int,
        rng: kotlin.random.Random,
    ): Pair<String, Int> {
        val options = mutableListOf<String>()
        var i = start
        while (i <= text.length) {
            val (seg, endIdx) = parseSegment(text, i, stopAtBrace = true, rng = rng)
            options.add(seg)
            if (endIdx >= text.length) {
                // Unclosed brace: return literal reconstruction
                return ("{" + options.joinToString("|")) to endIdx
            }
            when (text[endIdx]) {
                '|' -> i = endIdx + 1
                '}' -> {
                    val first = options.firstOrNull().orEmpty()
                    val ddIdx = first.indexOf("$$")
                    val chosen = if (ddIdx > 0) {
                        val countSpec = first.substring(0, ddIdx).trim()
                        val cleanedFirst = first.substring(ddIdx + 2)
                        val pool = listOf(cleanedFirst) + options.drop(1)
                        val rangeParts = countSpec.split('-')
                        val minC = rangeParts.getOrNull(0)?.trim()?.toIntOrNull() ?: 1
                        val maxC = rangeParts.getOrNull(1)?.trim()?.toIntOrNull() ?: minC
                        val lo = minC.coerceIn(0, pool.size)
                        val hi = maxC.coerceIn(lo, pool.size)
                        val k = if (lo == hi) lo else rng.nextInt(lo, hi + 1)
                        pool.shuffled(rng).take(k).joinToString(", ")
                    } else {
                        options[rng.nextInt(options.size)]
                    }
                    return chosen to (endIdx + 1)
                }
            }
        }
        return "" to i
    }
}

data class NodeResult(
    val outputs: List<Any?> = emptyList(),
    val ui: JsonObject? = null,
    val expand: PromptGraph? = null,
) {
    constructor(outputs: List<Any?>, ui: JsonObject?) : this(outputs, ui, null)
}

/**
 * Definition of an executable ComfyUI-compatible node (used by both built-in nodes, `.quirky.kts`, and `.jar` plugins).
 */
data class NodeDefinition(
    val classType: String,
    val displayName: String = classType,
    val category: String = "custom",
    val description: String = "",
    val isOutputNode: Boolean = false,
    val inputIsList: Boolean = false,
    val inputs: List<InputSpec> = emptyList(),
    val outputs: List<OutputSpec> = emptyList(),
    val source: String = "builtin",
    val isChanged: ((inputs: NodeInputs) -> Any?)? = null,
    val checkLazyStatus: ((inputs: NodeInputs, needed: List<String>) -> List<String>)? = null,
    val validateInputs: ((inputs: NodeInputs) -> String?)? = null,
    val execute: suspend (ctx: NodeExecutionContext, inputs: NodeInputs) -> NodeResult,
    val notIdempotent: Boolean = false,
    val acceptAllInputs: Boolean = false,
    val deprecated: Boolean = false,
    val experimental: Boolean = false,
    val searchAliases: List<String> = emptyList(),
    val hiddenInputs: Map<String, String> = emptyMap(),
    val validateInputsWithTypes: ((inputs: NodeInputs, inputTypes: Map<String, String>) -> String?)? = null,
    val isChangedWithContext: ((ctx: NodeExecutionContext, inputs: NodeInputs) -> Any?)? = null,
) {
    constructor(
        classType: String,
        displayName: String,
        category: String,
        description: String,
        isOutputNode: Boolean,
        inputIsList: Boolean,
        inputs: List<InputSpec>,
        outputs: List<OutputSpec>,
        source: String,
        isChanged: ((inputs: NodeInputs) -> Any?)?,
        checkLazyStatus: ((inputs: NodeInputs, needed: List<String>) -> List<String>)?,
        validateInputs: ((inputs: NodeInputs) -> String?)?,
        execute: suspend (ctx: NodeExecutionContext, inputs: NodeInputs) -> NodeResult,
    ) : this(
        classType, displayName, category, description, isOutputNode, inputIsList, inputs, outputs,
        source, isChanged, checkLazyStatus, validateInputs, execute,
        false, false, false, false, emptyList(), emptyMap(), null, null,
    )

    fun toObjectInfoJson(): JsonObject = buildJsonObject {
        put("input", buildJsonObject {
            put("required", buildJsonObject {
                inputs.filter { it.required }.forEach { put(it.name, it.toObjectInfoJson()) }
            })
            val opt = inputs.filter { !it.required }
            if (opt.isNotEmpty()) {
                put("optional", buildJsonObject {
                    opt.forEach { put(it.name, it.toObjectInfoJson()) }
                })
            }
            if (hiddenInputs.isNotEmpty()) {
                put("hidden", buildJsonObject {
                    hiddenInputs.forEach { (k, v) -> put(k, v) }
                })
            }
        })
        put("input_order", buildJsonObject {
            put("required", buildJsonArray { inputs.filter { it.required }.forEach { add(it.name) } })
            val opt = inputs.filter { !it.required }
            if (opt.isNotEmpty()) {
                put("optional", buildJsonArray { opt.forEach { add(it.name) } })
            }
        })
        put("output", buildJsonArray { outputs.forEach { add(it.type) } })
        put("output_is_list", buildJsonArray { outputs.forEach { add(it.isList) } })
        put("output_name", buildJsonArray { outputs.forEach { add(it.name) } })
        if (outputs.any { it.tooltip != null }) {
            put("output_tooltips", buildJsonArray { outputs.forEach { add(it.tooltip ?: "") } })
        }
        if (outputs.any { it.matchGroup != null }) {
            put("output_match_types", buildJsonArray {
                outputs.forEach { mg -> if (mg.matchGroup != null) add(mg.matchGroup) else add(JsonNull) }
            })
        }
        put("name", classType)
        put("display_name", displayName)
        put("description", description)
        put("category", category)
        put("output_node", isOutputNode)
        if (inputIsList) put("input_is_list", true)
        if (notIdempotent) put("not_idempotent", true)
        if (acceptAllInputs) put("accept_all_inputs", true)
        if (deprecated) put("deprecated", true)
        if (experimental) put("experimental", true)
        if (searchAliases.isNotEmpty()) {
            put("search_aliases", buildJsonArray { searchAliases.forEach { add(it) } })
        }
    }

    /** Returns widget inputs (non-link, non-autogrow inputs that aren't forceInput) in declaration order. */
    fun widgetInputs(): List<InputSpec> =
        inputs.filter { it !is InputSpec.Link && it !is InputSpec.Autogrow && !it.forceInput }

    /** Returns pure link inputs in declaration order. */
    fun linkInputs(): List<InputSpec.Link> = inputs.filterIsInstance<InputSpec.Link>()
}

/** DSL builder for conditional sub-inputs of a ComfyUI V3 [InputSpec.DynamicCombo]. */
class DynamicComboBuilder {
    internal val options = LinkedHashMap<String, List<InputSpec>>()

    fun option(key: String, configure: NodeBuilder.() -> Unit = {}) {
        val sub = NodeBuilder("__dynamic_combo_$key").apply(configure)
        options[key] = sub.snapshotInputs()
    }
}

/**
 * Idiomatic Kotlin DSL builder for declaring nodes cleanly in Kotlin or `.quirky.kts` scripts.
 */
class NodeBuilder(private val classType: String) {
    var displayName: String = classType
    var category: String = "custom"
    var description: String = ""
    var isOutputNode: Boolean = false
    var inputIsList: Boolean = false
    var notIdempotent: Boolean = false
    var acceptAllInputs: Boolean = false
    var deprecated: Boolean = false
    var experimental: Boolean = false
    var searchAliases: MutableList<String> = mutableListOf()
    var source: String = "builtin"

    private val inputs = mutableListOf<InputSpec>()
    private val outputs = mutableListOf<OutputSpec>()
    private val hiddenInputs = LinkedHashMap<String, String>()
    private var isChangedFn: ((NodeInputs) -> Any?)? = null
    private var isChangedWithContextFn: ((NodeExecutionContext, NodeInputs) -> Any?)? = null
    private var checkLazyStatusFn: ((NodeInputs, List<String>) -> List<String>)? = null
    private var validateInputsFn: ((NodeInputs) -> String?)? = null
    private var validateInputsWithTypesFn: ((NodeInputs, Map<String, String>) -> String?)? = null
    private var executor: (suspend (NodeExecutionContext, NodeInputs) -> NodeResult)? = null

    internal fun snapshotInputs(): List<InputSpec> = inputs.toList()

    fun inputSpec(spec: InputSpec) {
        inputs.add(spec)
    }

    fun input(name: String, type: String, required: Boolean = true, tooltip: String? = null) {
        inputs.add(InputSpec.Link(name, type, required, tooltip, lazy = false))
    }

    fun input(name: String, type: String, required: Boolean = true, tooltip: String? = null, lazy: Boolean) {
        inputs.add(InputSpec.Link(name, type, required, tooltip, lazy = lazy))
    }

    /** ComfyUI V3 MultiType link input accepting any of [types] (e.g. `listOf("IMAGE", "MASK")`). */
    fun multiInput(
        name: String,
        types: List<String>,
        required: Boolean = true,
        tooltip: String? = null,
        lazy: Boolean = false,
    ) {
        val primary = types.firstOrNull() ?: "*"
        inputs.add(InputSpec.Link(name, primary, required, tooltip, lazy = lazy, allowedTypes = types))
    }

    /** ComfyUI V3 MatchType link input that unifies its concrete type across matching inputs/outputs in [matchGroup]. */
    fun matchInput(
        name: String,
        matchGroup: String,
        baseType: String = "*",
        required: Boolean = true,
        tooltip: String? = null,
        lazy: Boolean = false,
    ) {
        inputs.add(InputSpec.Link(name, baseType, required, tooltip, lazy = lazy, matchGroup = matchGroup))
    }

    /** ComfyUI V3 Autogrow variadic input template (e.g. `image_0`, `image_1`, ...). */
    fun autogrowInput(
        name: String,
        valueType: String = "*",
        prefix: String = "${name}_",
        min: Int = 1,
        max: Int = 16,
        required: Boolean = false,
        tooltip: String? = null,
        lazy: Boolean = false,
    ) {
        inputs.add(InputSpec.Autogrow(name, valueType, prefix, min, max, required, tooltip, lazy))
    }

    /** ComfyUI V3 DynamicCombo whose choice dynamically enables nested sub-inputs. */
    fun dynamicComboInput(
        name: String,
        default: String? = null,
        required: Boolean = true,
        tooltip: String? = null,
        configure: DynamicComboBuilder.() -> Unit,
    ) {
        val builder = DynamicComboBuilder().apply(configure)
        val effDefault = default ?: builder.options.keys.firstOrNull()
        inputs.add(InputSpec.DynamicCombo(name, builder.options.toMap(), effDefault, required, tooltip))
    }

    /** Declares a ComfyUI hidden input (`PROMPT`, `EXTRA_PNGINFO`, `UNIQUE_ID`, `DYNPROMPT`) in `/object_info`. */
    fun hiddenInput(name: String, hidden: HiddenInput) {
        hiddenInputs[name] = hidden.wireName
    }

    fun intInput(
        name: String,
        default: Long = 0L,
        min: Long = 0L,
        max: Long = Long.MAX_VALUE / 2,
        step: Long = 1L,
        controlAfterGenerate: Boolean = false,
        required: Boolean = true,
        tooltip: String? = null,
    ) {
        inputs.add(InputSpec.IntInput(name, default, min, max, step, controlAfterGenerate, required, tooltip))
    }

    fun floatInput(
        name: String,
        default: Double = 0.0,
        min: Double = 0.0,
        max: Double = 100.0,
        step: Double = 0.01,
        round: Double? = null,
        required: Boolean = true,
        tooltip: String? = null,
    ) {
        inputs.add(InputSpec.FloatInput(name, default, min, max, step, round, required, tooltip))
    }

    fun stringInput(
        name: String,
        default: String = "",
        multiline: Boolean = false,
        dynamicPrompts: Boolean = false,
        required: Boolean = true,
        tooltip: String? = null,
    ) {
        inputs.add(InputSpec.StringInput(name, default, multiline, dynamicPrompts, required, tooltip))
    }

    fun boolInput(
        name: String,
        default: Boolean = false,
        required: Boolean = true,
        tooltip: String? = null,
    ) {
        inputs.add(InputSpec.BoolInput(name, default, required, tooltip))
    }

    fun comboInput(
        name: String,
        options: List<String>,
        default: String? = options.firstOrNull(),
        required: Boolean = true,
        tooltip: String? = null,
    ) {
        inputs.add(InputSpec.ComboInput(name, { options }, default, required, tooltip))
    }

    fun comboInput(
        name: String,
        default: String? = null,
        required: Boolean = true,
        tooltip: String? = null,
        optionsProvider: () -> List<String>,
    ) {
        inputs.add(InputSpec.ComboInput(name, optionsProvider, default, required, tooltip))
    }

    /**
     * Attaches V1/V3 widget/slot metadata (`forceInput`, `defaultInput`, `display`, `placeholder`,
     * `labelOn`/`labelOff`, `imageUpload`, `audioUpload`, `advanced`) to an already-declared input.
     */
    fun inputMeta(
        name: String,
        forceInput: Boolean? = null,
        defaultInput: Boolean? = null,
        display: String? = null,
        placeholder: String? = null,
        labelOn: String? = null,
        labelOff: String? = null,
        imageUpload: Boolean? = null,
        audioUpload: Boolean? = null,
        advanced: Boolean? = null,
    ) {
        val idx = inputs.indexOfLast { it.name == name }
        if (idx < 0) return
        inputs[idx] = when (val cur = inputs[idx]) {
            is InputSpec.IntInput -> cur.copy(
                display = display ?: cur.display,
                forceInput = forceInput ?: cur.forceInput,
                defaultInput = defaultInput ?: cur.defaultInput,
                advanced = advanced ?: cur.advanced,
            )
            is InputSpec.FloatInput -> cur.copy(
                display = display ?: cur.display,
                forceInput = forceInput ?: cur.forceInput,
                defaultInput = defaultInput ?: cur.defaultInput,
                advanced = advanced ?: cur.advanced,
            )
            is InputSpec.StringInput -> cur.copy(
                placeholder = placeholder ?: cur.placeholder,
                forceInput = forceInput ?: cur.forceInput,
                defaultInput = defaultInput ?: cur.defaultInput,
                advanced = advanced ?: cur.advanced,
            )
            is InputSpec.BoolInput -> cur.copy(
                labelOn = labelOn ?: cur.labelOn,
                labelOff = labelOff ?: cur.labelOff,
                forceInput = forceInput ?: cur.forceInput,
                defaultInput = defaultInput ?: cur.defaultInput,
                advanced = advanced ?: cur.advanced,
            )
            is InputSpec.ComboInput -> cur.copy(
                imageUpload = imageUpload ?: cur.imageUpload,
                audioUpload = audioUpload ?: cur.audioUpload,
                forceInput = forceInput ?: cur.forceInput,
                defaultInput = defaultInput ?: cur.defaultInput,
                advanced = advanced ?: cur.advanced,
            )
            is InputSpec.Link -> cur.copy(advanced = advanced ?: cur.advanced)
            else -> cur
        }
    }

    fun output(name: String, type: String = name, isList: Boolean = false) {
        outputs.add(OutputSpec(name, type, isList))
    }

    fun output(name: String, type: String, isList: Boolean, tooltip: String?, matchGroup: String?) {
        outputs.add(OutputSpec(name, type, isList, tooltip, matchGroup))
    }

    fun outputMeta(name: String, tooltip: String? = null, matchGroup: String? = null) {
        val idx = outputs.indexOfLast { it.name == name }
        if (idx < 0) return
        val cur = outputs[idx]
        outputs[idx] = cur.copy(
            tooltip = tooltip ?: cur.tooltip,
            matchGroup = matchGroup ?: cur.matchGroup,
        )
    }

    fun isChanged(block: (NodeInputs) -> Any?) {
        isChangedFn = block
    }

    fun isChangedWithContext(block: (NodeExecutionContext, NodeInputs) -> Any?) {
        isChangedWithContextFn = block
    }

    fun checkLazyStatus(block: (NodeInputs, List<String>) -> List<String>) {
        checkLazyStatusFn = block
    }

    fun validateInputs(block: (NodeInputs) -> String?) {
        validateInputsFn = block
    }

    fun validateInputsWithTypes(block: (NodeInputs, Map<String, String>) -> String?) {
        validateInputsWithTypesFn = block
    }

    fun execute(block: suspend NodeExecutionContext.(NodeInputs) -> NodeResult) {
        executor = { ctx, inp -> ctx.block(inp) }
    }

    fun build(): NodeDefinition = NodeDefinition(
        classType = classType,
        displayName = displayName,
        category = category,
        description = description,
        isOutputNode = isOutputNode,
        inputIsList = inputIsList,
        inputs = inputs.toList(),
        outputs = outputs.toList(),
        source = source,
        isChanged = isChangedFn,
        checkLazyStatus = checkLazyStatusFn,
        validateInputs = validateInputsFn,
        execute = executor ?: error("Node '$classType' must define an execute { ... } block"),
        notIdempotent = notIdempotent,
        acceptAllInputs = acceptAllInputs,
        deprecated = deprecated,
        experimental = experimental,
        searchAliases = searchAliases.toList(),
        hiddenInputs = hiddenInputs.toMap(),
        validateInputsWithTypes = validateInputsWithTypesFn,
        isChangedWithContext = isChangedWithContextFn,
    )
}

fun quirkyNode(classType: String, configure: NodeBuilder.() -> Unit): NodeDefinition =
    NodeBuilder(classType).apply(configure).build()

/**
 * Thread-safe registry of all available nodes (built-in + `.quirky.kts` scripts + `.jar` plugins).
 */
class NodeRegistry {
    private val nodes = ConcurrentHashMap<String, NodeDefinition>()

    fun register(node: NodeDefinition) {
        nodes[node.classType] = node
    }

    fun registerAll(defs: Iterable<NodeDefinition>) {
        defs.forEach { register(it) }
    }

    fun unregisterBySource(source: String) {
        nodes.entries.removeIf { it.value.source == source }
    }

    operator fun get(classType: String): NodeDefinition? = nodes[classType]

    fun all(): List<NodeDefinition> = nodes.values.sortedBy { it.classType }

    fun toObjectInfoJson(): JsonObject = buildJsonObject {
        for (node in all()) {
            put(node.classType, node.toObjectInfoJson())
        }
    }
}
