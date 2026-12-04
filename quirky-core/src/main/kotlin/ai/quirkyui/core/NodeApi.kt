package ai.quirkyui.core

import kotlinx.serialization.json.*
import java.awt.image.BufferedImage
import java.util.concurrent.ConcurrentHashMap

/**
 * Specification for a node input parameter (matching ComfyUI's `/object_info` schema).
 */
sealed class InputSpec {
    abstract val name: String
    abstract val type: String
    abstract val required: Boolean
    abstract val tooltip: String?

    abstract fun toObjectInfoJson(): JsonArray

    data class Link(
        override val name: String,
        override val type: String,
        override val required: Boolean = true,
        override val tooltip: String? = null,
        val lazy: Boolean = false,
    ) : InputSpec() {
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add(type)
            if (tooltip != null || lazy) {
                add(buildJsonObject {
                    if (tooltip != null) put("tooltip", tooltip)
                    if (lazy) put("lazy", true)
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
    ) : InputSpec() {
        override val type: String = "INT"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("INT")
            add(buildJsonObject {
                put("default", default)
                put("min", min)
                put("max", max)
                put("step", step)
                if (controlAfterGenerate) put("control_after_generate", true)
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
    ) : InputSpec() {
        override val type: String = "FLOAT"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("FLOAT")
            add(buildJsonObject {
                put("default", default)
                put("min", min)
                put("max", max)
                put("step", step)
                if (round != null) put("round", round)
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
    ) : InputSpec() {
        override val type: String = "STRING"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("STRING")
            add(buildJsonObject {
                put("default", default)
                if (multiline) put("multiline", true)
                if (dynamicPrompts) put("dynamicPrompts", true)
                if (tooltip != null) put("tooltip", tooltip)
            })
        }
    }

    data class BoolInput(
        override val name: String,
        val default: Boolean = false,
        override val required: Boolean = true,
        override val tooltip: String? = null,
    ) : InputSpec() {
        override val type: String = "BOOLEAN"
        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            add("BOOLEAN")
            add(buildJsonObject {
                put("default", default)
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
    ) : InputSpec() {
        override val type: String = "COMBO"
        val options: List<String> get() = optionsProvider()

        override fun toObjectInfoJson(): JsonArray = buildJsonArray {
            val opts = optionsProvider()
            add(buildJsonArray { opts.forEach { add(it) } })
            if (default != null || tooltip != null) {
                add(buildJsonObject {
                    if (default != null) put("default", default)
                    if (tooltip != null) put("tooltip", tooltip)
                })
            }
        }
    }
}

data class OutputSpec(
    val name: String,
    val type: String,
    val isList: Boolean = false,
)

class NodeExecutionContext(
    val promptId: String,
    val nodeId: String,
    val promptJson: String? = null,
    val workflowJson: String? = null,
    private val checkCancelledFn: () -> Unit = {},
    private val progressFn: (step: Int, total: Int, preview: BufferedImage?) -> Unit = { _, _, _ -> },
) {
    fun checkCancelled() = checkCancelledFn()
    fun reportProgress(step: Int, total: Int, preview: BufferedImage? = null) = progressFn(step, total, preview)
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
 * Definition of an executable ComfyUI-compatible node (used by both built-in nodes and `.quirky.kts` custom nodes).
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
) {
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
        put("name", classType)
        put("display_name", displayName)
        put("description", description)
        put("category", category)
        put("output_node", isOutputNode)
        if (inputIsList) put("input_is_list", true)
    }

    /** Returns widget inputs (non-link primitive/combo inputs) in declaration order. */
    fun widgetInputs(): List<InputSpec> = inputs.filter { it !is InputSpec.Link }

    /** Returns pure link inputs in declaration order. */
    fun linkInputs(): List<InputSpec.Link> = inputs.filterIsInstance<InputSpec.Link>()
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
    var source: String = "builtin"

    private val inputs = mutableListOf<InputSpec>()
    private val outputs = mutableListOf<OutputSpec>()
    private var isChangedFn: ((NodeInputs) -> Any?)? = null
    private var checkLazyStatusFn: ((NodeInputs, List<String>) -> List<String>)? = null
    private var validateInputsFn: ((NodeInputs) -> String?)? = null
    private var executor: (suspend (NodeExecutionContext, NodeInputs) -> NodeResult)? = null

    fun input(name: String, type: String, required: Boolean = true, tooltip: String? = null) {
        inputs.add(InputSpec.Link(name, type, required, tooltip, lazy = false))
    }

    fun input(name: String, type: String, required: Boolean = true, tooltip: String? = null, lazy: Boolean) {
        inputs.add(InputSpec.Link(name, type, required, tooltip, lazy = lazy))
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

    fun output(name: String, type: String = name, isList: Boolean = false) {
        outputs.add(OutputSpec(name, type, isList))
    }

    fun isChanged(block: (NodeInputs) -> Any?) {
        isChangedFn = block
    }

    fun checkLazyStatus(block: (NodeInputs, List<String>) -> List<String>) {
        checkLazyStatusFn = block
    }

    fun validateInputs(block: (NodeInputs) -> String?) {
        validateInputsFn = block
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
