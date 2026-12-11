package ai.quirkyui.core

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.*

@Serializable
data class SubgraphIoSlot(
    val id: String = "",
    val name: String,
    val type: String = "*",
    val linkIds: List<Int> = emptyList(),
    val label: String? = null,
)

@Serializable
data class SubgraphBoundaryNode(
    val id: Int,
    val bounding: List<Float> = listOf(0f, 0f, 140f, 120f),
)

@Serializable
data class SubgraphDefinition(
    val id: String,
    val name: String = "Subgraph",
    val inputs: List<SubgraphIoSlot> = emptyList(),
    val outputs: List<SubgraphIoSlot> = emptyList(),
    val nodes: List<LiteGraphNode> = emptyList(),
    val links: List<JsonElement> = emptyList(),
    val groups: List<LiteGraphGroup> = emptyList(),
    val inputNode: SubgraphBoundaryNode = SubgraphBoundaryNode(-10, listOf(0f, 0f, 140f, 120f)),
    val outputNode: SubgraphBoundaryNode = SubgraphBoundaryNode(-20, listOf(700f, 0f, 140f, 120f)),
)

@Serializable
data class WorkflowDefinitions(
    val subgraphs: List<SubgraphDefinition> = emptyList(),
)

/**
 * Nodes 1.0 (LiteGraph.js) serialized workflow JSON schema — 100% compatible with ComfyUI `.json` workflows
 * (including `definitions.subgraphs`).
 */
@Serializable
data class LiteGraphWorkflow(
    @SerialName("last_node_id") val lastNodeId: Int = 0,
    @SerialName("last_link_id") val lastLinkId: Int = 0,
    val nodes: List<LiteGraphNode> = emptyList(),
    val links: List<JsonElement> = emptyList(),
    val groups: List<LiteGraphGroup> = emptyList(),
    val config: JsonObject = JsonObject(emptyMap()),
    val extra: JsonObject = JsonObject(emptyMap()),
    val version: Double = 0.4,
    val definitions: WorkflowDefinitions? = null,
)

@Serializable
data class LiteGraphNode(
    val id: Int,
    val type: String,
    val pos: JsonElement = buildJsonArray { add(0.0); add(0.0) },
    val size: JsonElement = buildJsonArray { add(220.0); add(100.0) },
    val flags: JsonObject = JsonObject(emptyMap()),
    val order: Int = 0,
    val mode: Int = 0, // 0=active, 2=muted/never, 4=bypassed
    val inputs: List<LiteGraphInputSlot> = emptyList(),
    val outputs: List<LiteGraphOutputSlot> = emptyList(),
    val title: String? = null,
    val properties: JsonObject = JsonObject(emptyMap()),
    @SerialName("widgets_values") val widgetsValues: JsonElement? = null,
    @SerialName("widgets_values_named") val widgetsValuesNamed: JsonObject? = null,
    val color: String? = null,
    val bgcolor: String? = null,
) {
    fun posXY(): Pair<Float, Float> = extractXY(pos, 0f, 0f)
    fun sizeWH(): Pair<Float, Float> = extractXY(size, 220f, 100f)
    val isCollapsed: Boolean get() = flags["collapsed"]?.jsonPrimitive?.booleanOrNull == true

    companion object {
        fun extractXY(el: JsonElement, defX: Float, defY: Float): Pair<Float, Float> = when (el) {
            is JsonArray -> {
                val x = el.getOrNull(0)?.jsonPrimitive?.floatOrNull ?: defX
                val y = el.getOrNull(1)?.jsonPrimitive?.floatOrNull ?: defY
                x to y
            }
            is JsonObject -> {
                val x = (el["0"] ?: el["x"])?.jsonPrimitive?.floatOrNull ?: defX
                val y = (el["1"] ?: el["y"])?.jsonPrimitive?.floatOrNull ?: defY
                x to y
            }
            else -> defX to defY
        }
    }
}

@Serializable
data class LiteGraphInputSlot(
    val name: String,
    val type: JsonElement = JsonPrimitive("*"),
    val link: Int? = null,
    val widget: JsonObject? = null,
    @SerialName("slot_index") val slotIndex: Int? = null,
    val label: String? = null,
) {
    fun typeString(): String = when (type) {
        is JsonPrimitive -> type.content
        is JsonArray -> type.firstOrNull()?.jsonPrimitive?.content ?: "*"
        else -> "*"
    }
}

@Serializable
data class LiteGraphOutputSlot(
    val name: String,
    val type: JsonElement = JsonPrimitive("*"),
    val links: List<Int>? = null,
    @SerialName("slot_index") val slotIndex: Int? = null,
) {
    fun typeString(): String = when (type) {
        is JsonPrimitive -> type.content
        is JsonArray -> type.firstOrNull()?.jsonPrimitive?.content ?: "*"
        else -> "*"
    }
}

@Serializable
data class LiteGraphLink(
    val id: Int,
    val originId: Int,
    val originSlot: Int,
    val targetId: Int,
    val targetSlot: Int,
    val type: String = "*",
) {
    fun toJsonArray(): JsonArray = buildJsonArray {
        add(id)
        add(originId)
        add(originSlot)
        add(targetId)
        add(targetSlot)
        add(type)
    }

    fun toJsonObject(): JsonObject = buildJsonObject {
        put("id", id)
        put("origin_id", originId)
        put("origin_slot", originSlot)
        put("target_id", targetId)
        put("target_slot", targetSlot)
        put("type", type)
    }

    companion object {
        fun fromJsonArray(arr: JsonArray): LiteGraphLink? {
            if (arr.size < 5) return null
            return LiteGraphLink(
                id = arr[0].jsonPrimitive.intOrNull ?: return null,
                originId = arr[1].jsonPrimitive.intOrNull ?: return null,
                originSlot = arr[2].jsonPrimitive.intOrNull ?: return null,
                targetId = arr[3].jsonPrimitive.intOrNull ?: return null,
                targetSlot = arr[4].jsonPrimitive.intOrNull ?: return null,
                type = arr.getOrNull(5)?.jsonPrimitive?.contentOrNull ?: "*",
            )
        }

        fun fromJsonObject(obj: JsonObject): LiteGraphLink? {
            return LiteGraphLink(
                id = obj["id"]?.jsonPrimitive?.intOrNull ?: return null,
                originId = obj["origin_id"]?.jsonPrimitive?.intOrNull ?: return null,
                originSlot = obj["origin_slot"]?.jsonPrimitive?.intOrNull ?: return null,
                targetId = obj["target_id"]?.jsonPrimitive?.intOrNull ?: return null,
                targetSlot = obj["target_slot"]?.jsonPrimitive?.intOrNull ?: return null,
                type = obj["type"]?.jsonPrimitive?.contentOrNull ?: "*",
            )
        }

        fun fromJsonElement(el: JsonElement): LiteGraphLink? = when (el) {
            is JsonArray -> fromJsonArray(el)
            is JsonObject -> fromJsonObject(el)
            else -> null
        }
    }
}

@Serializable
data class LiteGraphGroup(
    val id: Int = 0,
    val title: String = "Group",
    val bounding: List<Float> = listOf(0f, 0f, 400f, 300f),
    val color: String = "#3f789e",
    @SerialName("font_size") val fontSize: Int = 24,
)

/**
 * Executable API Prompt Graph (the JSON sent to `POST /prompt`).
 */
@Serializable
data class PromptNode(
    @SerialName("class_type") val classType: String,
    val inputs: Map<String, JsonElement> = emptyMap(),
)

typealias PromptGraph = Map<String, PromptNode>

object WorkflowJson {
    val json = Json {
        ignoreUnknownKeys = true
        prettyPrint = true
        encodeDefaults = true
        isLenient = true
    }

    fun parseWorkflow(text: String): LiteGraphWorkflow = json.decodeFromString(text)
    fun encodeWorkflow(wf: LiteGraphWorkflow): String = json.encodeToString(wf)
    fun parsePrompt(text: String): PromptGraph = json.decodeFromString(text)
    fun encodePrompt(prompt: PromptGraph): String = json.encodeToString(prompt)

    /**
     * Lightweight widget spec descriptor used by [toPromptGraph] so both backend [NodeRegistry]
     * and remote UI `/object_info` schemas can flatten workflows + nested subgraphs identically.
     */
    data class WidgetSpecInfo(
        val name: String,
        val required: Boolean = true,
        val controlAfterGenerate: Boolean = false,
        val defaultJson: JsonElement? = null,
        val dynamicOptions: Map<String, List<WidgetSpecInfo>> = emptyMap(),
    )

    private fun specToWidgetInfo(spec: InputSpec): WidgetSpecInfo {
        val defaultVal: JsonElement? = when (spec) {
            is InputSpec.IntInput -> JsonPrimitive(spec.default)
            is InputSpec.FloatInput -> JsonPrimitive(spec.default)
            is InputSpec.StringInput -> JsonPrimitive(spec.default)
            is InputSpec.BoolInput -> JsonPrimitive(spec.default)
            is InputSpec.ComboInput -> (spec.default ?: spec.options.firstOrNull())?.let(::JsonPrimitive)
            is InputSpec.DynamicCombo -> (spec.default ?: spec.options.keys.firstOrNull())?.let(::JsonPrimitive)
            is InputSpec.Link, is InputSpec.Autogrow -> null
        }
        val dynOpts = if (spec is InputSpec.DynamicCombo) {
            spec.options.mapValues { (_, subs) ->
                subs.filter { it !is InputSpec.Link && it !is InputSpec.Autogrow }.map(::specToWidgetInfo)
            }
        } else emptyMap()
        return WidgetSpecInfo(
            name = spec.name,
            required = spec.required,
            controlAfterGenerate = (spec is InputSpec.IntInput && spec.controlAfterGenerate),
            defaultJson = defaultVal,
            dynamicOptions = dynOpts,
        )
    }

    /**
     * Compiles a Nodes 1.0 LiteGraph workflow (including nested [SubgraphDefinition]s) into an
     * executable ComfyUI API PromptGraph.
     */
    fun toPromptGraph(workflow: LiteGraphWorkflow, registry: NodeRegistry): PromptGraph {
        return toPromptGraph(workflow) { classType ->
            registry[classType]?.widgetInputs()?.map(::specToWidgetInfo)
        }
    }

    val DEFAULT_VIRTUAL_OMIT_TYPES: Set<String> = setOf("Note", "MarkdownNote")
    val DEFAULT_VIRTUAL_PASSTHROUGH_TYPES: Set<String> = setOf("Reroute")
    val SUBGRAPH_WIDGET_TYPES: Set<String> = setOf("STRING", "INT", "FLOAT", "BOOLEAN", "COMBO")

    fun extractSubgraphWidgetValues(sgNode: LiteGraphNode, sgDef: SubgraphDefinition): Map<String, JsonElement> {
        val result = LinkedHashMap<String, JsonElement>()
        val named = sgNode.widgetsValuesNamed
        if (named != null && named.isNotEmpty()) {
            for ((k, v) in named) result[k] = v
            return result
        }
        val raw = sgNode.widgetsValues ?: return result
        if (raw is JsonObject) {
            for ((k, v) in raw) result[k] = v
            return result
        }
        if (raw is JsonArray) {
            val widgetSlots = sgDef.inputs.filter { it.type.uppercase() in SUBGRAPH_WIDGET_TYPES }
            widgetSlots.forEachIndexed { idx, slot ->
                if (idx < raw.size) result[slot.name] = raw[idx]
            }
        }
        return result
    }

    fun toPromptGraph(
        workflow: LiteGraphWorkflow,
        virtualOmitTypes: Set<String> = DEFAULT_VIRTUAL_OMIT_TYPES,
        virtualPassthroughTypes: Set<String> = DEFAULT_VIRTUAL_PASSTHROUGH_TYPES,
        widgetSpecsFor: (classType: String) -> List<WidgetSpecInfo>?,
    ): PromptGraph {
        val subgraphsById = workflow.definitions?.subgraphs?.associateBy { it.id } ?: emptyMap()
        val result = LinkedHashMap<String, PromptNode>()

        fun compileGraph(
            nodes: List<LiteGraphNode>,
            rawLinks: List<JsonElement>,
            idPrefix: String,
            inputNodeId: Int?,
            parentInputResolver: (slotIndex: Int) -> Pair<String, Int>?,
            parentWidgetValueResolver: (slotIndex: Int) -> JsonElement?,
            depth: Int,
        ): (outputNodeId: Int, outputSlot: Int) -> Pair<String, Int>? {
            if (depth > 16) error("Subgraph nesting depth exceeded 16 (possible cycle)")
            val nodeById = nodes.associateBy { it.id }
            val linkById = rawLinks.mapNotNull { LiteGraphLink.fromJsonElement(it) }.associateBy { it.id }

            // Cache compiled subgraph output resolvers keyed by subgraph instance node ID
            val subgraphOutputResolvers = mutableMapOf<Int, (Int) -> Pair<String, Int>?>()

            lateinit var resolveLinkOrigin: (linkId: Int, visited: MutableSet<String>) -> Pair<String, Int>?

            fun ensureSubgraphCompiled(sgNode: LiteGraphNode, sgDef: SubgraphDefinition): (Int) -> Pair<String, Int>? {
                subgraphOutputResolvers[sgNode.id]?.let { return it }
                val childPrefix = "$idPrefix${sgNode.id}:"
                val sgWidgetVals = extractSubgraphWidgetValues(sgNode, sgDef)
                val childOutResolver = compileGraph(
                    nodes = sgDef.nodes,
                    rawLinks = sgDef.links,
                    idPrefix = childPrefix,
                    inputNodeId = sgDef.inputNode.id,
                    parentInputResolver = { inSlot ->
                        val sgSlotName = sgDef.inputs.getOrNull(inSlot)?.name
                        val parentSlot = sgSlotName?.let { name -> sgNode.inputs.firstOrNull { it.name == name } }
                            ?: sgNode.inputs.getOrNull(inSlot)
                        parentSlot?.link?.let { lid -> resolveLinkOrigin(lid, mutableSetOf()) }
                    },
                    parentWidgetValueResolver = { inSlot ->
                        val sgSlotName = sgDef.inputs.getOrNull(inSlot)?.name
                        sgSlotName?.let { sgWidgetVals[it] }
                    },
                    depth = depth + 1,
                )
                val outBySlot: (Int) -> Pair<String, Int>? = { outSlot ->
                    childOutResolver(sgDef.outputNode.id, outSlot)
                }
                subgraphOutputResolvers[sgNode.id] = outBySlot
                return outBySlot
            }

            resolveLinkOrigin = fun(linkId: Int, visited: MutableSet<String>): Pair<String, Int>? {
                val link = linkById[linkId] ?: return null
                val visitKey = "$idPrefix${link.originId}:${link.originSlot}"
                if (!visited.add(visitKey)) return null

                // Link coming from this subgraph's Input boundary node -> trace into parent graph!
                if (inputNodeId != null && link.originId == inputNodeId) {
                    return parentInputResolver(link.originSlot)
                }

                val originNode = nodeById[link.originId] ?: return null
                if (originNode.mode == 2) return null // Muted

                // Virtual passthrough (e.g. Reroute) or Bypass (mode == 4): pass through first matching input link
                if (originNode.type in virtualPassthroughTypes || originNode.mode == 4) {
                    val outType = originNode.outputs.getOrNull(link.originSlot)?.typeString()
                    val matchingIn = originNode.inputs.firstOrNull { inp ->
                        inp.link != null && (outType == null || outType == "*" || inp.typeString() == outType)
                    } ?: originNode.inputs.firstOrNull { it.link != null }
                    return matchingIn?.link?.let { resolveLinkOrigin(it, visited) }
                }

                // Subgraph instance node -> trace to the producer connected to its internal Output boundary!
                val sgDef = subgraphsById[originNode.type]
                if (sgDef != null) {
                    val outResolver = ensureSubgraphCompiled(originNode, sgDef)
                    return outResolver(link.originSlot)
                }

                return "$idPrefix${link.originId}" to link.originSlot
            }

            for (node in nodes) {
                if (node.mode == 2 || node.mode == 4) continue
                if (node.type in virtualOmitTypes || node.type in virtualPassthroughTypes) continue
                if (node.type == "SubgraphInput" || node.type == "SubgraphOutput") continue

                val sgDef = subgraphsById[node.type]
                if (sgDef != null) {
                    // Ensure side-effect / output nodes inside the subgraph (e.g. SaveImage) are always compiled
                    ensureSubgraphCompiled(node, sgDef)
                    continue
                }

                val widgetSpecs = widgetSpecsFor(node.type)
                val inputsMap = LinkedHashMap<String, JsonElement>()

                // 1. Collect linked inputs
                val linkedNames = mutableSetOf<String>()
                for (slot in node.inputs) {
                    val lid = slot.link ?: continue
                    val resolved = resolveLinkOrigin(lid, mutableSetOf())
                    if (resolved != null) {
                        inputsMap[slot.name] = buildJsonArray {
                            add(resolved.first)
                            add(resolved.second)
                        }
                        linkedNames.add(slot.name)
                    } else if (inputNodeId != null) {
                        val rawLink = linkById[lid]
                        if (rawLink != null && rawLink.originId == inputNodeId) {
                            val widgetOverride = parentWidgetValueResolver(rawLink.originSlot)
                            if (widgetOverride != null) {
                                inputsMap[slot.name] = widgetOverride
                                linkedNames.add(slot.name)
                            }
                        }
                    }
                }

                // 2. Map widgets_values onto non-linked widget inputs in declaration order (recursing into DynamicCombo)
                val rawWidgets = node.widgetsValues
                if (widgetSpecs != null && rawWidgets is JsonArray) {
                    var wIdx = 0
                    fun consumeSpecs(specs: List<WidgetSpecInfo>) {
                        for (spec in specs) {
                            if (wIdx >= rawWidgets.size) break
                            val value = rawWidgets[wIdx++]
                            if (spec.name !in linkedNames) {
                                inputsMap[spec.name] = value
                            }
                            if (spec.controlAfterGenerate && wIdx < rawWidgets.size) {
                                val maybeCtrl = rawWidgets[wIdx]
                                if (maybeCtrl is JsonPrimitive && maybeCtrl.isString &&
                                    maybeCtrl.content in setOf("fixed", "increment", "decrement", "randomize")
                                ) {
                                    wIdx++
                                }
                            }
                            if (spec.dynamicOptions.isNotEmpty()) {
                                val choice = (value as? JsonPrimitive)?.contentOrNull
                                val subSpecs = (choice?.let { spec.dynamicOptions[it] }
                                    ?: spec.dynamicOptions.values.firstOrNull()).orEmpty()
                                consumeSpecs(subSpecs)
                            }
                        }
                    }
                    consumeSpecs(widgetSpecs)
                } else if (rawWidgets is JsonObject) {
                    for ((k, v) in rawWidgets) {
                        if (k !in linkedNames) inputsMap[k] = v
                    }
                }

                // 3. Fill defaults for missing required widgets
                if (widgetSpecs != null) {
                    for (spec in widgetSpecs) {
                        if (spec.name !in inputsMap && spec.required && spec.defaultJson != null) {
                            inputsMap[spec.name] = spec.defaultJson
                        }
                    }
                }

                result["$idPrefix${node.id}"] = PromptNode(classType = node.type, inputs = inputsMap)
            }

            // Resolver for any internal boundary Output node (finds link targeting outputNodeId, slot)
            return { outputNodeId, outputSlot ->
                val incomingLink = linkById.values.firstOrNull {
                    it.targetId == outputNodeId && it.targetSlot == outputSlot
                }
                incomingLink?.let { resolveLinkOrigin(it.id, mutableSetOf()) }
            }
        }

        compileGraph(
            nodes = workflow.nodes,
            rawLinks = workflow.links,
            idPrefix = "",
            inputNodeId = null,
            parentInputResolver = { null },
            parentWidgetValueResolver = { null },
            depth = 0,
        )
        return result
    }
}
