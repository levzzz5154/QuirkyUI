package ai.komfyui.ui.state

import ai.komfyui.core.*
import ai.komfyui.ui.client.*
import ai.komfyui.ui.components.BboxDataCodec
import ai.komfyui.ui.components.UiBboxEditorData
import ai.komfyui.ui.components.UiBoxRegion
import ai.komfyui.ui.ext.*
import androidx.compose.runtime.*
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.toComposeImageBitmap
import androidx.compose.ui.unit.IntSize
import kotlinx.coroutines.*
import kotlinx.serialization.json.*
import org.jetbrains.skia.Image as SkiaImage
import java.io.File
import kotlin.math.max
import kotlin.math.min
import kotlin.random.Random

/**
 * Editable node state on the Nodes 1.0 LiteGraph canvas.
 */
class UiNode(
    val id: Int,
    val type: String,
    title: String,
    x: Float,
    y: Float,
    width: Float,
    height: Float,
    mode: Int = 0, // 0=normal, 2=muted, 4=bypassed
    collapsed: Boolean = false,
    color: String? = null,
    bgColor: String? = null,
    inputs: MutableList<UiSlot> = mutableListOf(),
    outputs: MutableList<UiSlot> = mutableListOf(),
    val widgets: MutableList<UiWidget> = mutableListOf(),
    initialProperties: Map<String, JsonElement> = emptyMap(),
) {
    val inputs: MutableList<UiSlot> = mutableStateListOf<UiSlot>().apply { addAll(inputs) }
    val outputs: MutableList<UiSlot> = mutableStateListOf<UiSlot>().apply { addAll(outputs) }
    /** Persistent LiteGraph node `properties` saved into and restored from workflow `.json` files. */
    val properties = mutableStateMapOf<String, JsonElement>().apply { putAll(initialProperties) }
    /** Reactive transient runtime state bag for custom [KomfyUiExtension] / [NodeUiRenderer] components. */
    val extState = mutableStateMapOf<String, Any?>()
    var title by mutableStateOf(title)
    var x by mutableStateOf(x)
    var y by mutableStateOf(y)
    var width by mutableStateOf(width)
    var height by mutableStateOf(height)
    var mode by mutableStateOf(mode)
    var collapsed by mutableStateOf(collapsed)
    var color by mutableStateOf(color)
    var bgColor by mutableStateOf(bgColor)
    var previewImages by mutableStateOf<List<ImageBitmap>>(emptyList())
    var previewImageRef by mutableStateOf<ImageRef?>(null)
    var originalUnmaskedImageValue by mutableStateOf<String?>(null)
    var livePreview by mutableStateOf<ImageBitmap?>(null)

    var bboxBackgroundBitmap: ImageBitmap?
        get() = extState["bbox.backgroundBitmap"] as? ImageBitmap
        set(value) {
            if (value == null) extState.remove("bbox.backgroundBitmap") else extState["bbox.backgroundBitmap"] = value
        }

    @Suppress("UNCHECKED_CAST")
    var bboxDims: Pair<Int, Int>?
        get() = extState["bbox.dims"] as? Pair<Int, Int>
        set(value) {
            if (value == null) extState.remove("bbox.dims") else extState["bbox.dims"] = value
        }
}

data class MaskEditorSession(
    val targetNodeId: Int,
    val sourceImage: java.awt.image.BufferedImage,
    val originalRef: ImageRef?,
    val isLoaderNode: Boolean,
    val displayTitle: String,
)

class UiSlot(
    name: String,
    type: String,
    linkId: Int? = null,
    val fromWidget: Boolean = false,
    val isAddPlaceholder: Boolean = false,
) {
    var name by mutableStateOf(name)
    var type by mutableStateOf(type)
    var linkId by mutableStateOf(linkId)
}

class UiWidget(
    val name: String,
    val type: String, // INT, FLOAT, STRING, BOOLEAN, COMBO
    value: String,
    options: List<String> = emptyList(),
    val min: Double? = null,
    val max: Double? = null,
    val step: Double? = null,
    val multiline: Boolean = false,
    val controlAfterGenerate: Boolean = false,
    controlMode: String = "randomize",
    convertedToInput: Boolean = false,
) {
    var value by mutableStateOf(value)
    var options by mutableStateOf(options)
    var controlMode by mutableStateOf(controlMode)
    var isConvertedToInput by mutableStateOf(convertedToInput)
}

data class DraggingLink(
    val fromNodeId: Int,
    val fromSlotIndex: Int,
    val isFromOutput: Boolean,
    val type: String,
    val currentWorldPos: Offset,
)

data class GraphContextMenuState(
    val screenPos: Offset,
    val worldPos: Offset,
    val targetNodeId: Int? = null,
)

/**
 * Complete reactive state holder for the KomfyUI Nodes 1.0 LiteGraph desktop frontend.
 */
enum class SidebarTab {
    NONE,
    WORKFLOWS,
    NODES,
    CUSTOM_NODES,
    QUEUE_HISTORY,
    SETTINGS,
}

data class GraphNavFrame(
    val label: String,
    val subgraphId: String?,
    val nodes: List<LiteGraphNode>,
    val links: List<JsonArray>,
    val groups: List<LiteGraphGroup>,
    val lastNodeId: Int,
    val lastLinkId: Int,
    val panX: Float,
    val panY: Float,
    val zoom: Float,
)

class GraphEditorState(
    val client: KomfyApiClient,
    val scope: CoroutineScope,
) {
    // Camera transform (screen = world * zoom + pan)
    var panX by mutableStateOf(80f)
    var panY by mutableStateOf(60f)
    var zoom by mutableStateOf(0.88f)

    // Graph model
    val nodes = mutableStateListOf<UiNode>()
    val links = mutableStateListOf<LiteGraphLink>()
    val groups = mutableStateListOf<LiteGraphGroup>()
    private var nextNodeId = 1
    private var nextLinkId = 1

    // Schemas fetched from `/object_info`
    var schemas by mutableStateOf<Map<String, RemoteNodeSchema>>(emptyMap())

    // Frontend node & custom UI extension registry (built-ins + custom_nodes/*.jar KomfyUiExtensions)
    val extensionManager = FrontendExtensionManager()
    val frontendExtensions: FrontendExtensionRegistry get() = extensionManager.registry

    init {
        extensionManager.loadBuiltins()
        runCatching { extensionManager.reloadExternalExtensions() }
    }

    // Interaction state
    val selectedNodeIds = mutableStateListOf<Int>()
    var draggingLink by mutableStateOf<DraggingLink?>(null)
    var pendingLinkConnection by mutableStateOf<DraggingLink?>(null)
    var marqueeStartWorld by mutableStateOf<Offset?>(null)
    var marqueeEndWorld by mutableStateOf<Offset?>(null)
    var showSearchBox by mutableStateOf(false)
    var searchSpawnWorldPos by mutableStateOf(Offset(200f, 200f))
    var searchAnchorScreenPos by mutableStateOf(Offset(260f, 160f))
    var lastPointerScreenPos by mutableStateOf(Offset(320f, 200f))
    var contextMenu by mutableStateOf<GraphContextMenuState?>(null)
    var isTextInputFocused by mutableStateOf(false)
    var requestCanvasFocus: () -> Unit = {}

    // External OS drag-and-drop state (images & workflow JSON files)
    var externalDragScreenPos by mutableStateOf<Offset?>(null)
    var externalDragTargetNodeId by mutableStateOf<Int?>(null)

    // Node clipboard (for Ctrl+C / Ctrl+X / Ctrl+V and context menu)
    private data class CopiedWidget(val name: String, val value: String, val controlMode: String)
    private data class CopiedNode(
        val oldId: Int,
        val type: String,
        val title: String,
        val color: String?,
        val bgColor: String?,
        val x: Float,
        val y: Float,
        val width: Float,
        val height: Float,
        val mode: Int,
        val collapsed: Boolean,
        val widgets: List<CopiedWidget>,
        val properties: Map<String, JsonElement> = emptyMap(),
    )
    private data class CopiedLink(
        val originOldId: Int,
        val originSlot: Int,
        val targetOldId: Int,
        val targetSlot: Int,
    )
    private data class NodeClipboard(
        val nodes: List<CopiedNode>,
        val links: List<CopiedLink>,
    )
    private var nodeClipboard by mutableStateOf<NodeClipboard?>(null)
    private var pasteOffsetStep = 1
    val hasClipboard: Boolean get() = nodeClipboard != null && nodeClipboard!!.nodes.isNotEmpty()

    // Execution & Server state
    var connected by mutableStateOf(false)
    var serverUrlInput by mutableStateOf(client.baseUrl)
    var systemStats by mutableStateOf(SystemStatsInfo())
    var queueRemaining by mutableStateOf(0)
    var batchCount by mutableStateOf(1)
    var runningNodeId by mutableStateOf<Int?>(null)
    var errorNodeId by mutableStateOf<Int?>(null)
    var isExecuting by mutableStateOf(false)
    var progressValue by mutableStateOf(0)
    var progressMax by mutableStateOf(0)
    var executionStartMs by mutableStateOf(0L)
    var progressStartMs by mutableStateOf(0L)
    var lastStepTimestampMs by mutableStateOf(0L)
    var smoothedSecPerIt by mutableStateOf<Double?>(null)
    private val stepTimingWindow = ArrayDeque<Pair<Int, Long>>()
    var statusMessage by mutableStateOf("Starting KomfyUI...")
    var lastError by mutableStateOf<String?>(null)

    // Drawers, Sidebar, Workflows, Settings & Lightbox
    var activeSidebarTab by mutableStateOf(SidebarTab.NONE)
    var showHistoryPanel: Boolean
        get() = activeSidebarTab == SidebarTab.QUEUE_HISTORY
        set(value) { activeSidebarTab = if (value) SidebarTab.QUEUE_HISTORY else SidebarTab.NONE }
    var historyItems by mutableStateOf<List<HistoryItemSummary>>(emptyList())
    val imageCache = mutableStateMapOf<String, ImageBitmap>()
    private val imageCacheOrder = ArrayDeque<String>()
    private val maxCachedImages = 32
    var lightboxBitmap by mutableStateOf<ImageBitmap?>(null)

    fun putCachedImage(key: String, bmp: ImageBitmap) {
        imageCache[key] = bmp
        imageCacheOrder.remove(key)
        imageCacheOrder.addLast(key)
        while (imageCacheOrder.size > maxCachedImages) {
            val oldest = imageCacheOrder.removeFirst()
            if (oldest != key) {
                imageCache.remove(oldest)
            }
        }
    }
    var maskEditorSession by mutableStateOf<MaskEditorSession?>(null)

    // In-UI Workflow manager, Custom Node Manager, Model Paths & Settings
    var currentWorkflowName by mutableStateOf("untitled.json")
    var savedWorkflows by mutableStateOf<List<SavedWorkflowEntry>>(emptyList())
    var showSaveAsDialog by mutableStateOf(false)
    var settings by mutableStateOf(KomfyRuntimeSettings.toDto())
    var customNodesInventory by mutableStateOf<CustomNodesInventoryDto?>(null)
    var customNodesBusy by mutableStateOf(false)
    var modelPathsStatus by mutableStateOf<ModelPathsStatusDto?>(null)
    var queuePanelOffset by mutableStateOf(Offset.Zero)

    // Subgraph definitions & navigation stack
    val subgraphs = mutableStateMapOf<String, SubgraphDefinition>()
    val subgraphStack = mutableStateListOf<GraphNavFrame>()
    var activeSubgraphId by mutableStateOf<String?>(null)
    var subgraphIoRevision by mutableStateOf(0)

    fun isSubgraphNode(node: UiNode): Boolean = node.type in subgraphs
    fun isBoundaryNode(node: UiNode): Boolean = node.type == "SubgraphInput" || node.type == "SubgraphOutput"
    fun activeSubgraph(): SubgraphDefinition? = activeSubgraphId?.let { subgraphs[it] }

    fun breadcrumbs(): List<String> = buildList {
        if (subgraphStack.isEmpty()) {
            add(currentWorkflowName.removeSuffix(".json"))
        } else {
            subgraphStack.forEach { add(it.label) }
            val activeName = activeSubgraphId?.let { subgraphs[it]?.name } ?: "Subgraph"
            add(activeName)
        }
    }

    private var wsJob: Job? = null

    fun start() {
        connectTo(client.baseUrl)
    }

    fun connectTo(url: String) {
        client.baseUrl = url.trim().trimEnd('/')
        serverUrlInput = client.baseUrl
        wsJob?.cancel()
        wsJob = scope.launch {
            client.connectWebSocketLoop { event -> handleServerEvent(event) }
        }
        scope.launch {
            delay(250)
            refreshFromServer(loadTemplateIfEmpty = true)
        }
    }

    suspend fun refreshFromServer(loadTemplateIfEmpty: Boolean = false) {
        runCatching {
            val fetched = client.fetchObjectInfo()
            schemas = fetched
            client.fetchSystemStats()?.let { systemStats = it }
            historyItems = client.fetchHistory()
            savedWorkflows = client.listWorkflows()
            client.fetchSettings()?.let {
                settings = it
                KomfyRuntimeSettings.apply(it, reloadFolders = false)
            }
            client.fetchCustomNodesInventory()?.let { customNodesInventory = it }
            client.fetchModelPathsStatus()?.let { modelPathsStatus = it }
            statusMessage = "Connected (${fetched.size} nodes)"
            if (loadTemplateIfEmpty && nodes.isEmpty()) {
                loadAnimaTemplate()
            }
        }.onFailure {
            statusMessage = "Connecting to ${client.baseUrl}..."
        }
    }

    private fun handleServerEvent(event: ServerEvent) {
        when (event) {
            is ServerEvent.Connected -> {
                connected = true
                scope.launch { refreshFromServer(loadTemplateIfEmpty = nodes.isEmpty()) }
            }
            is ServerEvent.Disconnected -> {
                connected = false
                statusMessage = "Disconnected: ${event.reason}"
            }
            is ServerEvent.QueueStatus -> {
                queueRemaining = event.remaining
            }
            is ServerEvent.ExecutionStart -> {
                isExecuting = true
                errorNodeId = null
                lastError = null
                progressValue = 0
                progressMax = 0
                val now = System.currentTimeMillis()
                executionStartMs = now
                progressStartMs = now
                lastStepTimestampMs = 0L
                smoothedSecPerIt = null
                stepTimingWindow.clear()
                statusMessage = "Running prompt..."
            }
            is ServerEvent.Executing -> {
                runningNodeId = resolveDisplayNodeId(event.nodeId)
                val now = System.currentTimeMillis()
                if (event.nodeId == null) {
                    isExecuting = false
                    progressValue = 0
                    progressMax = 0
                    smoothedSecPerIt = null
                    lastStepTimestampMs = 0L
                    stepTimingWindow.clear()
                    nodes.forEach { it.livePreview = null }
                } else {
                    if (!isExecuting) {
                        isExecuting = true
                        executionStartMs = now
                    }
                    progressValue = 0
                    progressMax = 0
                    progressStartMs = now
                    lastStepTimestampMs = 0L
                    smoothedSecPerIt = null
                    stepTimingWindow.clear()
                    val n = nodes.firstOrNull { it.id == runningNodeId }
                    statusMessage = "Executing: ${n?.title ?: event.nodeId}"
                }
            }
            is ServerEvent.Progress -> {
                val now = System.currentTimeMillis()
                if (!isExecuting) {
                    isExecuting = true
                    if (executionStartMs == 0L) executionStartMs = now
                }
                if (progressStartMs == 0L || event.max != progressMax || event.value < progressValue) {
                    progressStartMs = now
                    lastStepTimestampMs = now
                    smoothedSecPerIt = null
                    stepTimingWindow.clear()
                    stepTimingWindow.addLast(event.value to now)
                } else if (event.value > progressValue) {
                    stepTimingWindow.addLast(event.value to now)
                    while (stepTimingWindow.size > 7) stepTimingWindow.removeFirst()
                    // Use an even step span (>= 2) when available so alternating sync/async preview steps
                    // (FAST_EVERY_2) cancel out completely and it/s matches real wall-clock GPU throughput.
                    if (stepTimingWindow.size >= 2) {
                        val first = stepTimingWindow.first()
                        val rawSpan = event.value - first.first
                        val anchor = if (stepTimingWindow.size >= 3 && (rawSpan and 1) == 1) {
                            stepTimingWindow[1]
                        } else {
                            first
                        }
                        val spanSteps = (event.value - anchor.first).coerceAtLeast(1)
                        val dtSec = (now - anchor.second) / 1000.0
                        if (dtSec > 0.005) {
                            smoothedSecPerIt = dtSec / spanSteps.toDouble()
                        }
                    }
                    lastStepTimestampMs = now
                }
                progressValue = event.value
                progressMax = event.max
            }
            is ServerEvent.PreviewFrame -> {
                val target = nodes.firstOrNull { it.id == runningNodeId }
                    ?: nodes.firstOrNull { it.type.contains("Sampler") }
                target?.livePreview = event.bitmap
            }
            is ServerEvent.Executed -> {
                val nid = resolveDisplayNodeId(event.nodeId)
                if (nid != null && event.images.isNotEmpty()) {
                    scope.launch {
                        val bmps = event.images.mapNotNull { ref ->
                            val key = "${ref.type}/${ref.subfolder}/${ref.filename}"
                            imageCache[key] ?: client.fetchImage(ref)?.also { putCachedImage(key, it) }
                        }
                        nodes.firstOrNull { it.id == nid }?.let { node ->
                            node.previewImages = bmps
                            node.previewImageRef = event.images.lastOrNull()
                            node.height = max(node.height, computeNodeMinHeight(node))
                        }
                        historyItems = client.fetchHistory()
                    }
                }
                // Dispatch custom backend -> frontend `ui` payload to any registered NodeUiRenderer
                val rawOut = event.rawOutput
                if (nid != null && rawOut != null) {
                    val target = nodes.firstOrNull { it.id == nid }
                    if (target != null) {
                        frontendExtensions.rendererFor(target.type)?.onExecuted(target, rawOut, this)
                    }
                }
            }
            is ServerEvent.ExecutionSuccess -> {
                isExecuting = false
                runningNodeId = null
                progressValue = 0
                progressMax = 0
                smoothedSecPerIt = null
                stepTimingWindow.clear()
                statusMessage = "Done!"
                scope.launch {
                    client.fetchSystemStats()?.let { systemStats = it }
                    historyItems = client.fetchHistory()
                }
            }
            is ServerEvent.ExecutionError -> {
                isExecuting = false
                runningNodeId = null
                progressValue = 0
                progressMax = 0
                smoothedSecPerIt = null
                stepTimingWindow.clear()
                errorNodeId = resolveDisplayNodeId(event.nodeId)
                lastError = "${event.nodeType ?: "Node"}: ${event.message}"
                statusMessage = "Error: ${event.message}"
            }
        }
    }

    // ---- Coordinate Conversion ----

    fun screenToWorld(screen: Offset): Offset = Offset((screen.x - panX) / zoom, (screen.y - panY) / zoom)
    fun worldToScreen(world: Offset): Offset = Offset(world.x * zoom + panX, world.y * zoom + panY)

    fun zoomAt(screenPivot: Offset, factor: Float) {
        val worldBefore = screenToWorld(screenPivot)
        zoom = (zoom * factor).coerceIn(0.2f, 2.5f)
        panX = screenPivot.x - worldBefore.x * zoom
        panY = screenPivot.y - worldBefore.y * zoom
    }

    fun fitView(viewportW: Float, viewportH: Float) {
        if (nodes.isEmpty()) {
            panX = 80f; panY = 60f; zoom = 0.9f
            return
        }
        val minX = nodes.minOf { it.x } - 60f
        val minY = nodes.minOf { it.y } - 60f
        val maxX = nodes.maxOf { it.x + it.width } + 60f
        val maxY = nodes.maxOf { it.y + (if (it.collapsed) 30f else it.height) } + 60f
        val graphW = max(200f, maxX - minX)
        val graphH = max(200f, maxY - minY)
        val fitZoom = min((viewportW - 120f) / graphW, (viewportH - 120f) / graphH).coerceIn(0.25f, 1.25f)
        zoom = fitZoom
        panX = (viewportW - graphW * fitZoom) * 0.5f - minX * fitZoom
        panY = (viewportH - graphH * fitZoom) * 0.5f - minY * fitZoom
    }

    // ---- Graph Mutation ----

    fun addNode(classType: String, worldX: Float, worldY: Float, presetWidgets: Map<String, String> = emptyMap()): UiNode {
        val schema = schemas[classType]
        val virtualSpec = frontendExtensions.virtualNode(classType)
        val renderer = frontendExtensions.rendererFor(classType)
        val id = nextNodeId++
        val inputs = mutableListOf<UiSlot>()
        val outputs = mutableListOf<UiSlot>()
        val widgets = mutableListOf<UiWidget>()

        if (schema != null) {
            schema.linkInputs().forEach { inputs.add(UiSlot(it.name, it.type)) }
            schema.outputs.forEach { outputs.add(UiSlot(it.name, it.type)) }
            schema.widgetInputs().forEach { w ->
                val defVal = presetWidgets[w.name] ?: when {
                    classType == "SaveImage" && w.name == "filename_prefix" && settings.defaultFilenamePrefix.isNotBlank() ->
                        settings.defaultFilenamePrefix
                    w.type == "COMBO" -> w.defaultValue?.jsonPrimitive?.contentOrNull ?: w.comboOptions.firstOrNull() ?: ""
                    w.defaultValue is JsonPrimitive -> w.defaultValue.content
                    w.type == "INT" -> "0"
                    w.type == "FLOAT" -> "1.0"
                    w.type == "BOOLEAN" -> "false"
                    else -> ""
                }
                widgets.add(
                    UiWidget(
                        name = w.name,
                        type = w.type,
                        value = defVal,
                        options = w.comboOptions,
                        min = w.min,
                        max = w.max,
                        step = w.step,
                        multiline = w.multiline,
                        controlAfterGenerate = w.controlAfterGenerate,
                        controlMode = settings.defaultSeedControl,
                    )
                )
            }
        } else if (virtualSpec != null) {
            virtualSpec.inputs.forEach { inputs.add(UiSlot(it.name, it.type)) }
            virtualSpec.outputs.forEach { outputs.add(UiSlot(it.name, it.type)) }
            virtualSpec.widgets.forEach { w ->
                widgets.add(
                    UiWidget(
                        name = w.name,
                        type = w.type,
                        value = presetWidgets[w.name] ?: w.defaultValue,
                        options = w.options,
                        min = w.min,
                        max = w.max,
                        step = w.step,
                        multiline = w.multiline,
                    )
                )
            }
        } else if (classType in subgraphs) {
            val sg = subgraphs[classType]!!
            sg.inputs.forEach { inputs.add(UiSlot(it.name, it.type)) }
            sg.outputs.forEach { outputs.add(UiSlot(it.name, it.type)) }
        }

        val sgDef = subgraphs[classType]
        val width = renderer?.defaultWidth(classType)
            ?: virtualSpec?.defaultWidth
            ?: when {
                sgDef != null -> 250f
                widgets.any { it.multiline } -> 340f
                classType.contains("Loader") -> 330f
                classType == "SaveImage" || classType == "PreviewImage" -> 300f
                else -> 270f
            }
        val node = UiNode(
            id = id,
            type = classType,
            title = sgDef?.name ?: schema?.displayName ?: virtualSpec?.displayName ?: classType,
            x = worldX,
            y = worldY,
            width = width,
            height = 100f,
            color = virtualSpec?.defaultColor ?: if (sgDef != null) "#23394D" else null,
            bgColor = virtualSpec?.defaultBgColor,
            inputs = inputs,
            outputs = outputs,
            widgets = widgets,
            initialProperties = virtualSpec?.defaultProperties ?: emptyMap(),
        )
        renderer?.onNodeCreated(node, this)
        node.height = computeNodeMinHeight(node)
        nodes.add(node)
        return node
    }

    fun convertWidgetToInput(nodeId: Int, widgetName: String): Int? {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return null
        val widget = node.widgets.firstOrNull { it.name == widgetName } ?: return null
        val existingIdx = node.inputs.indexOfFirst { it.name == widgetName }
        if (existingIdx >= 0) {
            widget.isConvertedToInput = true
            return existingIdx
        }
        widget.isConvertedToInput = true
        node.inputs.add(UiSlot(name = widget.name, type = widget.type, linkId = null, fromWidget = true))
        node.height = max(node.height, computeNodeMinHeight(node))
        return node.inputs.lastIndex
    }

    fun convertInputToWidget(nodeId: Int, slotName: String): Boolean {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return false
        val idx = node.inputs.indexOfFirst { it.name == slotName && it.fromWidget }
        if (idx < 0) return false
        val slot = node.inputs[idx]
        slot.linkId?.let { lid -> links.removeAll { it.id == lid } }
        node.inputs.removeAt(idx)
        // Re-index any links targeting slots after removed index
        for (i in links.indices) {
            val l = links[i]
            if (l.targetId == nodeId && l.targetSlot > idx) {
                links[i] = l.copy(targetSlot = l.targetSlot - 1)
            }
        }
        node.widgets.firstOrNull { it.name == slotName }?.isConvertedToInput = false
        node.height = max(node.height, computeNodeMinHeight(node))
        return true
    }

    fun computeNodeMinHeight(node: UiNode): Float {
        if (node.collapsed) return 30f
        val renderer = frontendExtensions.rendererFor(node.type)
        val hiddenWidgets = renderer?.hiddenWidgetNames(node).orEmpty()
        val slotRows = max(node.inputs.size, node.outputs.size)
        var h = 30f + 3f + slotRows * 24f
        val visibleWidgets = node.widgets.filter { w ->
            !w.isConvertedToInput && w.name !in hiddenWidgets
        }
        if (visibleWidgets.isNotEmpty()) {
            h += 8f // 4f top + 4f bottom padding of widgets Column
            var rowCount = 0
            for (w in visibleWidgets) {
                h += if (w.multiline) 90f else 23f
                rowCount++
                if (w.controlAfterGenerate) {
                    h += 23f
                    rowCount++
                }
            }
            if (rowCount > 1) h += (rowCount - 1) * 4f
        }
        val customBodyH = renderer?.extraBodyHeight(node, this) ?: 0f
        if (customBodyH > 0f) {
            h += customBodyH
        }
        val suppressDefaultPreview = renderer?.suppressesDefaultPreview(node) == true
        if (!suppressDefaultPreview && (node.previewImages.isNotEmpty() || node.livePreview != null || node.type == "SaveImage" || node.type == "PreviewImage")) {
            h += 200f
        }
        return max(58f, h + 3f)
    }

    fun isCompatibleSlotType(a: String, b: String): Boolean =
        a == "*" || b == "*" || a.equals("ANY", ignoreCase = true) || b.equals("ANY", ignoreCase = true) || a.equals(b, ignoreCase = true)

    fun connect(originNodeId: Int, originSlot: Int, targetNodeId: Int, targetSlot: Int): Boolean {
        if (originNodeId == targetNodeId) return false
        val origin = nodes.firstOrNull { it.id == originNodeId } ?: return false
        val target = nodes.firstOrNull { it.id == targetNodeId } ?: return false
        var actualOriginSlot = originSlot
        var actualTargetSlot = targetSlot
        var outSlot = origin.outputs.getOrNull(actualOriginSlot) ?: return false
        var inSlot = target.inputs.getOrNull(actualTargetSlot) ?: return false

        // Dragging to/from SubgraphInput's "+ Add Input" placeholder automatically creates a typed input!
        if (origin.type == "SubgraphInput" && outSlot.isAddPlaceholder) {
            val newName = inSlot.name.ifBlank { inSlot.type }
            val createdIdx = addSubgraphInput(name = newName, type = inSlot.type)
            if (createdIdx < 0) return false
            actualOriginSlot = createdIdx
            outSlot = origin.outputs.getOrNull(actualOriginSlot) ?: return false
        }
        // Dragging to/from SubgraphOutput's "+ Add Output" placeholder automatically creates a typed output!
        if (target.type == "SubgraphOutput" && inSlot.isAddPlaceholder) {
            val newName = outSlot.name.ifBlank { outSlot.type }
            val createdIdx = addSubgraphOutput(name = newName, type = outSlot.type)
            if (createdIdx < 0) return false
            actualTargetSlot = createdIdx
            inSlot = target.inputs.getOrNull(actualTargetSlot) ?: return false
        }

        if (!isCompatibleSlotType(outSlot.type, inSlot.type)) {
            statusMessage = "Type mismatch: ${outSlot.type} -> ${inSlot.type}"
            return false
        }

        // If connecting to a manually added wildcard "*" boundary slot, adopt the concrete type automatically
        if (origin.type == "SubgraphInput" && outSlot.type == "*" && inSlot.type != "*") {
            changeSubgraphInputType(actualOriginSlot, inSlot.type)
            if (outSlot.name.startsWith("input_")) {
                renameSubgraphInput(actualOriginSlot, inSlot.name.ifBlank { inSlot.type })
            }
            outSlot = origin.outputs.getOrNull(actualOriginSlot) ?: outSlot
        }
        if (target.type == "SubgraphOutput" && inSlot.type == "*" && outSlot.type != "*") {
            changeSubgraphOutputType(actualTargetSlot, outSlot.type)
            if (inSlot.name.startsWith("output_")) {
                renameSubgraphOutput(actualTargetSlot, outSlot.name.ifBlank { outSlot.type })
            }
            inSlot = target.inputs.getOrNull(actualTargetSlot) ?: inSlot
        }

        // Remove any existing link into the same target slot
        inSlot.linkId?.let { oldId -> links.removeAll { it.id == oldId } }

        val linkType = if (outSlot.type != "*" && !outSlot.type.equals("ANY", ignoreCase = true)) outSlot.type else inSlot.type
        val link = LiteGraphLink(nextLinkId++, originNodeId, actualOriginSlot, targetNodeId, actualTargetSlot, linkType)
        links.add(link)
        inSlot.linkId = link.id
        frontendExtensions.rendererFor(origin.type)?.onLinksChanged(origin, this)
        frontendExtensions.rendererFor(target.type)?.onLinksChanged(target, this)
        if (activeSubgraphId != null) commitActiveSubgraph()
        return true
    }

    fun disconnectInput(nodeId: Int, slotIndex: Int) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        val slot = node.inputs.getOrNull(slotIndex) ?: return
        val lid = slot.linkId ?: return
        val removed = links.firstOrNull { it.id == lid }
        links.removeAll { it.id == lid }
        slot.linkId = null
        frontendExtensions.rendererFor(node.type)?.onLinksChanged(node, this)
        removed?.let { l ->
            nodes.firstOrNull { it.id == l.originId }?.let { orig ->
                frontendExtensions.rendererFor(orig.type)?.onLinksChanged(orig, this)
            }
        }
    }

    fun deleteSelectedNodes() {
        val toDelete = selectedNodeIds.filter { sid ->
            val n = nodes.firstOrNull { it.id == sid }
            n != null && !isBoundaryNode(n)
        }.toSet()
        if (toDelete.isEmpty()) return
        val affectedLinkObjs = links.filter { it.originId in toDelete || it.targetId in toDelete }
        val removedLinks = affectedLinkObjs.map { it.id }.toSet()
        val affectedNeighborIds = affectedLinkObjs.flatMap { listOf(it.originId, it.targetId) }.filter { it !in toDelete }.toSet()
        links.removeAll { it.id in removedLinks }
        nodes.forEach { n ->
            n.inputs.forEach { if (it.linkId in removedLinks) it.linkId = null }
        }
        nodes.removeAll { it.id in toDelete }
        selectedNodeIds.clear()
        for (nid in affectedNeighborIds) {
            nodes.firstOrNull { it.id == nid }?.let { neighbor ->
                frontendExtensions.rendererFor(neighbor.type)?.onLinksChanged(neighbor, this)
            }
        }
    }

    fun copySelectedNodes(): Int {
        val selIds = selectedNodeIds.toSet()
        if (selIds.isEmpty()) return 0
        val copiedNodes = nodes.filter { it.id in selIds }.map { n ->
            CopiedNode(
                oldId = n.id,
                type = n.type,
                title = n.title,
                color = n.color,
                bgColor = n.bgColor,
                x = n.x,
                y = n.y,
                width = n.width,
                height = n.height,
                mode = n.mode,
                collapsed = n.collapsed,
                widgets = n.widgets.map { CopiedWidget(it.name, it.value, it.controlMode) },
                properties = n.properties.toMap(),
            )
        }
        if (copiedNodes.isEmpty()) return 0
        val copiedLinks = links
            .filter { it.originId in selIds && it.targetId in selIds }
            .map { CopiedLink(it.originId, it.originSlot, it.targetId, it.targetSlot) }
        nodeClipboard = NodeClipboard(copiedNodes, copiedLinks)
        pasteOffsetStep = 1
        statusMessage = "Copied ${copiedNodes.size} node(s)"
        return copiedNodes.size
    }

    fun cutSelectedNodes(): Int {
        val count = copySelectedNodes()
        if (count > 0) {
            deleteSelectedNodes()
            statusMessage = "Cut $count node(s)"
        }
        return count
    }

    fun pasteClipboard(targetWorldPos: Offset? = null): Int {
        val clip = nodeClipboard ?: return 0
        if (clip.nodes.isEmpty()) return 0

        val minX = clip.nodes.minOf { it.x }
        val minY = clip.nodes.minOf { it.y }
        val offsetX: Float
        val offsetY: Float
        if (targetWorldPos != null) {
            offsetX = targetWorldPos.x - minX
            offsetY = targetWorldPos.y - minY
        } else {
            val delta = 36f * pasteOffsetStep
            pasteOffsetStep++
            offsetX = delta
            offsetY = delta
        }

        val idMap = mutableMapOf<Int, Int>()
        val createdIds = mutableListOf<Int>()
        for (cn in clip.nodes) {
            val presets = cn.widgets.associate { it.name to it.value }
            val created = addNode(cn.type, cn.x + offsetX, cn.y + offsetY, presets)
            created.title = cn.title
            created.color = cn.color
            created.bgColor = cn.bgColor
            created.properties.clear()
            created.properties.putAll(cn.properties)
            created.width = cn.width
            created.height = max(cn.height, computeNodeMinHeight(created))
            created.mode = cn.mode
            created.collapsed = cn.collapsed
            val controlMap = cn.widgets.associate { it.name to it.controlMode }
            for (w in created.widgets) {
                controlMap[w.name]?.let { w.controlMode = it }
            }
            idMap[cn.oldId] = created.id
            createdIds.add(created.id)
        }

        for (cl in clip.links) {
            val newOrigin = idMap[cl.originOldId] ?: continue
            val newTarget = idMap[cl.targetOldId] ?: continue
            connect(newOrigin, cl.originSlot, newTarget, cl.targetSlot)
        }

        selectedNodeIds.clear()
        selectedNodeIds.addAll(createdIds)
        statusMessage = "Pasted ${createdIds.size} node(s)"
        return createdIds.size
    }

    fun cloneSelectedNodes() {
        val prev = nodeClipboard
        val prevStep = pasteOffsetStep
        if (copySelectedNodes() > 0) {
            pasteClipboard(targetWorldPos = null)
        }
        nodeClipboard = prev
        pasteOffsetStep = prevStep
    }

    fun toggleBypassSelected() {
        for (id in selectedNodeIds) {
            nodes.firstOrNull { it.id == id }?.let { n ->
                n.mode = if (n.mode == 4) 0 else 4
            }
        }
    }

    fun toggleMuteSelected() {
        for (id in selectedNodeIds) {
            nodes.firstOrNull { it.id == id }?.let { n ->
                n.mode = if (n.mode == 2) 0 else 2
            }
        }
    }

    fun toggleCollapseNode(nodeId: Int) {
        nodes.firstOrNull { it.id == nodeId }?.let { it.collapsed = !it.collapsed }
    }

    fun addGroupAroundSelection() {
        val targetNodes = if (selectedNodeIds.isNotEmpty()) {
            nodes.filter { it.id in selectedNodeIds }
        } else nodes.toList()
        if (targetNodes.isEmpty()) return
        val minX = targetNodes.minOf { it.x } - 30f
        val minY = targetNodes.minOf { it.y } - 55f
        val maxX = targetNodes.maxOf { it.x + it.width } + 30f
        val maxY = targetNodes.maxOf { it.y + it.height } + 30f
        groups.add(
            LiteGraphGroup(
                id = (groups.maxOfOrNull { it.id } ?: 0) + 1,
                title = "Group ${groups.size + 1}",
                bounding = listOf(minX, minY, maxX - minX, maxY - minY),
                color = "#3f789e",
            )
        )
    }

    // ---- Subgraphs: Convert, Open/Edit, Breadcrumbs, Unpack ----

    private fun resolveDisplayNodeId(rawNodeId: String?): Int? {
        if (rawNodeId.isNullOrBlank()) return null
        if (activeSubgraphId == null) {
            return rawNodeId.substringBefore(':').toIntOrNull()
        }
        return rawNodeId.substringAfterLast(':').toIntOrNull()
    }

    fun convertSelectionToSubgraph(name: String? = null): UiNode? {
        val selIds = selectedNodeIds.filter { sid ->
            val n = nodes.firstOrNull { it.id == sid }
            n != null && !isBoundaryNode(n)
        }.toSet()
        if (selIds.isEmpty()) {
            statusMessage = "Select 1+ nodes first to convert to a subgraph"
            return null
        }

        val selNodes = nodes.filter { it.id in selIds }
        val sgId = "sg-" + java.util.UUID.randomUUID().toString().take(8)
        val sgName = name?.takeIf { it.isNotBlank() } ?: "Subgraph ${subgraphs.size + 1}"

        val inputNodeId = -10
        val outputNodeId = -20

        val externalIncoming = links.filter { it.originId !in selIds && it.targetId in selIds }
        val externalOutgoing = links.filter { it.originId in selIds && it.targetId !in selIds }
        val internalLinks = links.filter { it.originId in selIds && it.targetId in selIds }

        // Deduplicate external inputs by (originId, originSlot)
        val sgInputs = mutableListOf<SubgraphIoSlot>()
        val incomingSlotMap = LinkedHashMap<Pair<Int, Int>, Int>()
        val sgLinks = mutableListOf<LiteGraphLink>()
        var sgNextLinkId = (links.maxOfOrNull { it.id } ?: 0) + 1

        // Map original node input links -> rewritten inner link IDs
        val rewrittenTargetLinks = mutableMapOf<Pair<Int, Int>, Int>()
        for (l in internalLinks) {
            sgLinks.add(l)
            rewrittenTargetLinks[l.targetId to l.targetSlot] = l.id
        }

        val outerIncomingToReconnect = mutableListOf<Triple<Int, Int, Int>>() // (originId, originSlot, sgInSlotIdx)
        for (l in externalIncoming) {
            val key = l.originId to l.originSlot
            val sgInIdx = incomingSlotMap.getOrPut(key) {
                val targetNode = selNodes.firstOrNull { it.id == l.targetId }
                val targetSlot = targetNode?.inputs?.getOrNull(l.targetSlot)
                val slotName = targetSlot?.name?.ifBlank { l.type } ?: l.type
                val idx = sgInputs.size
                sgInputs.add(SubgraphIoSlot(id = "in_$idx", name = slotName, type = l.type))
                outerIncomingToReconnect.add(Triple(l.originId, l.originSlot, idx))
                idx
            }
            val innerLinkId = sgNextLinkId++
            sgLinks.add(LiteGraphLink(innerLinkId, inputNodeId, sgInIdx, l.targetId, l.targetSlot, l.type))
            rewrittenTargetLinks[l.targetId to l.targetSlot] = innerLinkId
        }

        // Deduplicate external outputs by (originId, originSlot)
        val sgOutputs = mutableListOf<SubgraphIoSlot>()
        val outgoingSlotMap = LinkedHashMap<Pair<Int, Int>, Int>()
        val outerOutgoingToReconnect = mutableListOf<Triple<Int, Int, Int>>() // (sgOutSlotIdx, targetId, targetSlot)
        for (l in externalOutgoing) {
            val key = l.originId to l.originSlot
            val sgOutIdx = outgoingSlotMap.getOrPut(key) {
                val originNode = selNodes.firstOrNull { it.id == l.originId }
                val originSlot = originNode?.outputs?.getOrNull(l.originSlot)
                val slotName = originSlot?.name?.ifBlank { l.type } ?: l.type
                val idx = sgOutputs.size
                sgOutputs.add(SubgraphIoSlot(id = "out_$idx", name = slotName, type = l.type))
                val innerLinkId = sgNextLinkId++
                sgLinks.add(LiteGraphLink(innerLinkId, l.originId, l.originSlot, outputNodeId, idx, l.type))
                idx
            }
            outerOutgoingToReconnect.add(Triple(sgOutIdx, l.targetId, l.targetSlot))
        }

        // Normalize inner node positions around origin
        val minX = selNodes.minOf { it.x }
        val minY = selNodes.minOf { it.y }
        val maxX = selNodes.maxOf { it.x + it.width }
        val centerX = (minX + maxX) * 0.5f - 125f
        val centerY = minY

        val innerLgNodes = selNodes.mapIndexed { idx, n ->
            val lg = uiNodeToLiteGraph(n, idx, sgLinks)
            val fixedInputs = lg.inputs.mapIndexed { sIdx, s ->
                s.copy(link = rewrittenTargetLinks[n.id to sIdx])
            }
            lg.copy(
                pos = buildJsonArray { add((n.x - minX + 310f).toDouble()); add((n.y - minY + 60f).toDouble()) },
                inputs = fixedInputs,
            )
        }
        val innerSpanW = (maxX - minX).coerceAtLeast(360f)
        val sgDef = SubgraphDefinition(
            id = sgId,
            name = sgName,
            inputs = sgInputs,
            outputs = sgOutputs,
            nodes = innerLgNodes,
            links = sgLinks.map { it.toJsonArray() },
            inputNode = SubgraphBoundaryNode(inputNodeId, listOf(20f, 80f, 248f, max(96f, 44f + (sgInputs.size + 1) * 24f))),
            outputNode = SubgraphBoundaryNode(outputNodeId, listOf(innerSpanW + 390f, 80f, 248f, max(96f, 44f + (sgOutputs.size + 1) * 24f))),
        )
        subgraphs[sgId] = sgDef

        // Replace selected nodes in parent canvas with single subgraph wrapper node
        val removedLinkIds = (externalIncoming + externalOutgoing + internalLinks).map { it.id }.toSet()
        links.removeAll { it.id in removedLinkIds }
        nodes.forEach { n -> n.inputs.forEach { if (it.linkId in removedLinkIds) it.linkId = null } }
        nodes.removeAll { it.id in selIds }

        val sgNode = addNode(sgId, centerX, centerY)
        sgNode.title = sgName
        for ((origId, origSlot, sgInIdx) in outerIncomingToReconnect) {
            connect(origId, origSlot, sgNode.id, sgInIdx)
        }
        for ((sgOutIdx, targetId, targetSlot) in outerOutgoingToReconnect) {
            connect(sgNode.id, sgOutIdx, targetId, targetSlot)
        }

        selectedNodeIds.clear()
        selectedNodeIds.add(sgNode.id)
        statusMessage = "Created subgraph '$sgName' (${selNodes.size} nodes, ${sgInputs.size} in / ${sgOutputs.size} out)"
        return sgNode
    }

    fun openSubgraph(subgraphId: String, viewportW: Float = 1280f, viewportH: Float = 760f) {
        val sg = subgraphs[subgraphId] ?: return
        val currentLabel = if (activeSubgraphId == null) {
            currentWorkflowName.removeSuffix(".json")
        } else {
            subgraphs[activeSubgraphId]?.name ?: "Subgraph"
        }
        if (activeSubgraphId != null) {
            commitActiveSubgraph()
        }
        val frameNodes = nodes.filter { !isBoundaryNode(it) }.mapIndexed { i, n -> uiNodeToLiteGraph(n, i, links) }
        subgraphStack.add(
            GraphNavFrame(
                label = currentLabel,
                subgraphId = activeSubgraphId,
                nodes = frameNodes,
                links = links.map { it.toJsonArray() },
                groups = groups.toList(),
                lastNodeId = nextNodeId - 1,
                lastLinkId = nextLinkId - 1,
                panX = panX,
                panY = panY,
                zoom = zoom,
            )
        )
        loadSubgraphIntoCanvas(sg)
        activeSubgraphId = subgraphId
        fitView(viewportW, viewportH)
        statusMessage = "Editing subgraph '${sg.name}' (click breadcrumb to return)"
    }

    private fun loadSubgraphIntoCanvas(sg: SubgraphDefinition) {
        loadCanvasElements(sg.nodes, sg.links, sg.groups)

        // Add Subgraph Input & Output boundary nodes (each with a live "+ Add Input/Output" wildcard slot!)
        val inB = sg.inputNode.bounding
        val inOutputs = sg.inputs.map { UiSlot(it.name, it.type) }.toMutableList().apply {
            add(UiSlot("+ Add Input", "*", isAddPlaceholder = true))
        }
        val inNode = UiNode(
            id = sg.inputNode.id,
            type = "SubgraphInput",
            title = "Subgraph Inputs",
            x = inB.getOrElse(0) { 20f },
            y = inB.getOrElse(1) { 80f },
            width = max(248f, inB.getOrElse(2) { 248f }),
            height = 100f,
            color = "#1E4B5E",
            outputs = inOutputs,
        )
        inNode.height = computeNodeMinHeight(inNode)
        nodes.add(0, inNode)

        val outB = sg.outputNode.bounding
        val outInputs = sg.outputs.mapIndexed { idx, s ->
            val incoming = links.firstOrNull { it.targetId == sg.outputNode.id && it.targetSlot == idx }
            UiSlot(s.name, s.type, incoming?.id)
        }.toMutableList().apply {
            add(UiSlot("+ Add Output", "*", isAddPlaceholder = true))
        }
        val outNode = UiNode(
            id = sg.outputNode.id,
            type = "SubgraphOutput",
            title = "Subgraph Outputs",
            x = outB.getOrElse(0) { 700f },
            y = outB.getOrElse(1) { 80f },
            width = max(248f, outB.getOrElse(2) { 248f }),
            height = 100f,
            color = "#4B2A5E",
            inputs = outInputs,
        )
        outNode.height = computeNodeMinHeight(outNode)
        nodes.add(outNode)
    }

    private fun uniqueSlotName(base: String, existing: List<String>): String {
        val clean = base.trim().ifBlank { "slot" }
        if (clean !in existing) return clean
        var n = 2
        while ("${clean}_$n" in existing) n++
        return "${clean}_$n"
    }

    /**
     * Synchronizes every parent `GraphNavFrame` in `subgraphStack` (and other nested subgraph defs)
     * whenever the active subgraph's name or input/output slot list changes, preserving all external wires!
     */
    private fun syncSubgraphInstancesInParents(
        sgDef: SubgraphDefinition,
        inputIndexMap: ((Int) -> Int?)? = null,
        outputIndexMap: ((Int) -> Int?)? = null,
    ) {
        fun transformGraph(
            lgNodes: List<LiteGraphNode>,
            rawLinks: List<JsonArray>,
        ): Pair<List<LiteGraphNode>, List<JsonArray>> {
            val instanceIds = lgNodes.filter { it.type == sgDef.id }.map { it.id }.toSet()
            if (instanceIds.isEmpty()) return lgNodes to rawLinks

            val parsed = rawLinks.mapNotNull { LiteGraphLink.fromJsonArray(it) }
            val keptLinks = mutableListOf<LiteGraphLink>()
            for (l in parsed) {
                var newOrigSlot = l.originSlot
                var newTargSlot = l.targetSlot
                if (l.originId in instanceIds && outputIndexMap != null) {
                    val mapped = outputIndexMap(l.originSlot) ?: continue
                    newOrigSlot = mapped
                }
                if (l.targetId in instanceIds && inputIndexMap != null) {
                    val mapped = inputIndexMap(l.targetSlot) ?: continue
                    newTargSlot = mapped
                }
                keptLinks.add(l.copy(originSlot = newOrigSlot, targetSlot = newTargSlot))
            }

            val updatedNodes = lgNodes.map { node ->
                if (node.id !in instanceIds) return@map node
                val newInputs = sgDef.inputs.mapIndexed { idx, slot ->
                    val incoming = keptLinks.firstOrNull { it.targetId == node.id && it.targetSlot == idx }
                    LiteGraphInputSlot(
                        name = slot.name,
                        type = JsonPrimitive(slot.type),
                        link = incoming?.id,
                        slotIndex = idx,
                    )
                }
                val newOutputs = sgDef.outputs.mapIndexed { idx, slot ->
                    val outgoing = keptLinks.filter { it.originId == node.id && it.originSlot == idx }.map { it.id }
                    LiteGraphOutputSlot(
                        name = slot.name,
                        type = JsonPrimitive(slot.type),
                        links = outgoing,
                        slotIndex = idx,
                    )
                }
                val newMinH = max(58f, 44f + max(newInputs.size, newOutputs.size) * 24f + 8f)
                val (curW, curH) = node.sizeWH()
                node.copy(
                    title = sgDef.name,
                    inputs = newInputs,
                    outputs = newOutputs,
                    size = buildJsonArray { add(curW.toDouble()); add(max(curH, newMinH).toDouble()) },
                )
            }
            return updatedNodes to keptLinks.map { it.toJsonArray() }
        }

        for (i in subgraphStack.indices) {
            val frame = subgraphStack[i]
            val (uNodes, uLinks) = transformGraph(frame.nodes, frame.links)
            if (uNodes !== frame.nodes || uLinks !== frame.links) {
                subgraphStack[i] = frame.copy(nodes = uNodes, links = uLinks)
            }
        }
        for (otherId in subgraphs.keys.toList()) {
            if (otherId == sgDef.id) continue
            val other = subgraphs[otherId] ?: continue
            val (uNodes, uLinks) = transformGraph(other.nodes, other.links)
            if (uNodes !== other.nodes || uLinks !== other.links) {
                subgraphs[otherId] = other.copy(nodes = uNodes, links = uLinks)
            }
        }
    }

    fun renameActiveSubgraph(newName: String) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        val clean = newName.trim().ifBlank { return }
        val updated = existing.copy(name = clean)
        subgraphs[sgId] = updated
        syncSubgraphInstancesInParents(updated)
        subgraphIoRevision++
        statusMessage = "Renamed subgraph to '$clean'"
    }

    fun addSubgraphInput(name: String? = null, type: String = "*"): Int {
        val sgId = activeSubgraphId ?: return -1
        val existing = subgraphs[sgId] ?: return -1
        val inNode = nodes.firstOrNull { it.id == existing.inputNode.id } ?: return -1
        val slotName = uniqueSlotName(name ?: "input_${existing.inputs.size + 1}", existing.inputs.map { it.name })
        val newSlot = SubgraphIoSlot(id = "in_${java.util.UUID.randomUUID().toString().take(6)}", name = slotName, type = type)
        val insertIdx = existing.inputs.size

        // Insert right before the trailing "+ Add Input" placeholder
        val uiPos = inNode.outputs.indexOfFirst { it.isAddPlaceholder }.let { if (it >= 0) it else inNode.outputs.size }
        inNode.outputs.add(uiPos, UiSlot(slotName, type))
        inNode.height = max(inNode.height, computeNodeMinHeight(inNode))

        val updated = existing.copy(inputs = existing.inputs + newSlot)
        subgraphs[sgId] = updated
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!)
        subgraphIoRevision++
        statusMessage = "Added subgraph input '$slotName' ($type)"
        return insertIdx
    }

    fun addSubgraphOutput(name: String? = null, type: String = "*"): Int {
        val sgId = activeSubgraphId ?: return -1
        val existing = subgraphs[sgId] ?: return -1
        val outNode = nodes.firstOrNull { it.id == existing.outputNode.id } ?: return -1
        val slotName = uniqueSlotName(name ?: "output_${existing.outputs.size + 1}", existing.outputs.map { it.name })
        val newSlot = SubgraphIoSlot(id = "out_${java.util.UUID.randomUUID().toString().take(6)}", name = slotName, type = type)
        val insertIdx = existing.outputs.size

        val uiPos = outNode.inputs.indexOfFirst { it.isAddPlaceholder }.let { if (it >= 0) it else outNode.inputs.size }
        outNode.inputs.add(uiPos, UiSlot(slotName, type))
        outNode.height = max(outNode.height, computeNodeMinHeight(outNode))

        val updated = existing.copy(outputs = existing.outputs + newSlot)
        subgraphs[sgId] = updated
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!)
        subgraphIoRevision++
        statusMessage = "Added subgraph output '$slotName' ($type)"
        return insertIdx
    }

    fun renameSubgraphInput(index: Int, newName: String) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (index !in existing.inputs.indices) return
        val clean = newName.trim().ifBlank { return }
        val updatedInputs = existing.inputs.toMutableList().also { it[index] = it[index].copy(name = clean) }
        val inNode = nodes.firstOrNull { it.id == existing.inputNode.id }
        if (inNode != null && index in inNode.outputs.indices && !inNode.outputs[index].isAddPlaceholder) {
            val old = inNode.outputs[index]
            inNode.outputs[index] = UiSlot(clean, old.type, old.linkId, old.fromWidget, false)
        }
        val updated = existing.copy(inputs = updatedInputs)
        subgraphs[sgId] = updated
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!)
        subgraphIoRevision++
    }

    fun renameSubgraphOutput(index: Int, newName: String) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (index !in existing.outputs.indices) return
        val clean = newName.trim().ifBlank { return }
        val updatedOutputs = existing.outputs.toMutableList().also { it[index] = it[index].copy(name = clean) }
        val outNode = nodes.firstOrNull { it.id == existing.outputNode.id }
        if (outNode != null && index in outNode.inputs.indices && !outNode.inputs[index].isAddPlaceholder) {
            val old = outNode.inputs[index]
            outNode.inputs[index] = UiSlot(clean, old.type, old.linkId, old.fromWidget, false)
        }
        val updated = existing.copy(outputs = updatedOutputs)
        subgraphs[sgId] = updated
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!)
        subgraphIoRevision++
    }

    fun changeSubgraphInputType(index: Int, newType: String) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (index !in existing.inputs.indices) return
        val cleanType = newType.trim().ifBlank { "*" }
        val updatedInputs = existing.inputs.toMutableList().also { it[index] = it[index].copy(type = cleanType) }
        val inNode = nodes.firstOrNull { it.id == existing.inputNode.id }
        if (inNode != null && index in inNode.outputs.indices && !inNode.outputs[index].isAddPlaceholder) {
            val old = inNode.outputs[index]
            inNode.outputs[index] = UiSlot(old.name, cleanType, old.linkId, old.fromWidget, false)
        }
        val updated = existing.copy(inputs = updatedInputs)
        subgraphs[sgId] = updated
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!)
        subgraphIoRevision++
    }

    fun changeSubgraphOutputType(index: Int, newType: String) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (index !in existing.outputs.indices) return
        val cleanType = newType.trim().ifBlank { "*" }
        val updatedOutputs = existing.outputs.toMutableList().also { it[index] = it[index].copy(type = cleanType) }
        val outNode = nodes.firstOrNull { it.id == existing.outputNode.id }
        if (outNode != null && index in outNode.inputs.indices && !outNode.inputs[index].isAddPlaceholder) {
            val old = outNode.inputs[index]
            outNode.inputs[index] = UiSlot(old.name, cleanType, old.linkId, old.fromWidget, false)
        }
        val updated = existing.copy(outputs = updatedOutputs)
        subgraphs[sgId] = updated
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!)
        subgraphIoRevision++
    }

    fun moveSubgraphInput(fromIdx: Int, toIdx: Int) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (fromIdx !in existing.inputs.indices || toIdx !in existing.inputs.indices || fromIdx == toIdx) return
        val inNodeId = existing.inputNode.id
        val inNode = nodes.firstOrNull { it.id == inNodeId } ?: return

        val reordered = existing.inputs.toMutableList().also {
            val item = it.removeAt(fromIdx)
            it.add(toIdx, item)
        }
        val uiSlot = inNode.outputs.removeAt(fromIdx)
        inNode.outputs.add(toIdx, uiSlot)

        fun remap(idx: Int): Int = when {
            idx == fromIdx -> toIdx
            fromIdx < toIdx && idx in (fromIdx + 1)..toIdx -> idx - 1
            toIdx < fromIdx && idx in toIdx until fromIdx -> idx + 1
            else -> idx
        }

        for (i in links.indices) {
            val l = links[i]
            if (l.originId == inNodeId) {
                links[i] = l.copy(originSlot = remap(l.originSlot))
            }
        }

        subgraphs[sgId] = existing.copy(inputs = reordered)
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!, inputIndexMap = ::remap)
        subgraphIoRevision++
    }

    fun moveSubgraphOutput(fromIdx: Int, toIdx: Int) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (fromIdx !in existing.outputs.indices || toIdx !in existing.outputs.indices || fromIdx == toIdx) return
        val outNodeId = existing.outputNode.id
        val outNode = nodes.firstOrNull { it.id == outNodeId } ?: return

        val reordered = existing.outputs.toMutableList().also {
            val item = it.removeAt(fromIdx)
            it.add(toIdx, item)
        }
        val uiSlot = outNode.inputs.removeAt(fromIdx)
        outNode.inputs.add(toIdx, uiSlot)

        fun remap(idx: Int): Int = when {
            idx == fromIdx -> toIdx
            fromIdx < toIdx && idx in (fromIdx + 1)..toIdx -> idx - 1
            toIdx < fromIdx && idx in toIdx until fromIdx -> idx + 1
            else -> idx
        }

        for (i in links.indices) {
            val l = links[i]
            if (l.targetId == outNodeId) {
                links[i] = l.copy(targetSlot = remap(l.targetSlot))
            }
        }

        subgraphs[sgId] = existing.copy(outputs = reordered)
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(subgraphs[sgId]!!, outputIndexMap = ::remap)
        subgraphIoRevision++
    }

    fun removeSubgraphInput(index: Int) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (index !in existing.inputs.indices) return
        val inNodeId = existing.inputNode.id
        val inNode = nodes.firstOrNull { it.id == inNodeId } ?: return
        val removedName = existing.inputs[index].name

        // Remove inner links originating from this slot and shift higher originSlot indices down
        val removedLinkIds = links.filter { it.originId == inNodeId && it.originSlot == index }.map { it.id }.toSet()
        links.removeAll { it.id in removedLinkIds }
        nodes.forEach { n -> n.inputs.forEach { if (it.linkId in removedLinkIds) it.linkId = null } }
        for (i in links.indices) {
            val l = links[i]
            if (l.originId == inNodeId && l.originSlot > index) {
                links[i] = l.copy(originSlot = l.originSlot - 1)
            }
        }

        inNode.outputs.removeAt(index)
        inNode.height = computeNodeMinHeight(inNode)
        val remaining = existing.inputs.toMutableList().also { it.removeAt(index) }
        subgraphs[sgId] = existing.copy(inputs = remaining)
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(
            subgraphs[sgId]!!,
            inputIndexMap = { old -> when { old == index -> null; old > index -> old - 1; else -> old } },
        )
        subgraphIoRevision++
        statusMessage = "Removed subgraph input '$removedName'"
    }

    fun removeSubgraphOutput(index: Int) {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        if (index !in existing.outputs.indices) return
        val outNodeId = existing.outputNode.id
        val outNode = nodes.firstOrNull { it.id == outNodeId } ?: return
        val removedName = existing.outputs[index].name

        val removedLinkIds = links.filter { it.targetId == outNodeId && it.targetSlot == index }.map { it.id }.toSet()
        links.removeAll { it.id in removedLinkIds }
        for (i in links.indices) {
            val l = links[i]
            if (l.targetId == outNodeId && l.targetSlot > index) {
                links[i] = l.copy(targetSlot = l.targetSlot - 1)
            }
        }

        outNode.inputs.removeAt(index)
        outNode.height = computeNodeMinHeight(outNode)
        val remaining = existing.outputs.toMutableList().also { it.removeAt(index) }
        subgraphs[sgId] = existing.copy(outputs = remaining)
        commitActiveSubgraph()
        syncSubgraphInstancesInParents(
            subgraphs[sgId]!!,
            outputIndexMap = { old -> when { old == index -> null; old > index -> old - 1; else -> old } },
        )
        subgraphIoRevision++
        statusMessage = "Removed subgraph output '$removedName'"
    }

    /** One-click expose an inner node's widget (e.g. KSampler.steps / seed) as a Subgraph Input! */
    fun exposeWidgetToSubgraphInput(nodeId: Int, widgetName: String): Boolean {
        val sg = activeSubgraph() ?: return false
        val node = nodes.firstOrNull { it.id == nodeId } ?: return false
        if (isBoundaryNode(node)) return false
        convertWidgetToInput(nodeId, widgetName)
        val targetSlotIdx = node.inputs.indexOfLast { it.name == widgetName }
        if (targetSlotIdx < 0) return false
        val targetSlot = node.inputs[targetSlotIdx]
        val newInIdx = addSubgraphInput(name = widgetName, type = targetSlot.type)
        if (newInIdx < 0) return false
        return connect(sg.inputNode.id, newInIdx, nodeId, targetSlotIdx)
    }

    /** One-click expose an inner node's input slot as a Subgraph Input! */
    fun exposeInputToSubgraphInput(nodeId: Int, slotIndex: Int): Boolean {
        val sg = activeSubgraph() ?: return false
        val node = nodes.firstOrNull { it.id == nodeId } ?: return false
        val slot = node.inputs.getOrNull(slotIndex) ?: return false
        if (isBoundaryNode(node)) return false
        val newInIdx = addSubgraphInput(name = slot.name.ifBlank { slot.type }, type = slot.type)
        if (newInIdx < 0) return false
        return connect(sg.inputNode.id, newInIdx, nodeId, slotIndex)
    }

    /** One-click expose an inner node's output slot as a Subgraph Output! */
    fun exposeOutputToSubgraphOutput(nodeId: Int, slotIndex: Int): Boolean {
        val sg = activeSubgraph() ?: return false
        val node = nodes.firstOrNull { it.id == nodeId } ?: return false
        val slot = node.outputs.getOrNull(slotIndex) ?: return false
        if (isBoundaryNode(node)) return false
        val newOutIdx = addSubgraphOutput(name = slot.name.ifBlank { slot.type }, type = slot.type)
        if (newOutIdx < 0) return false
        return connect(nodeId, slotIndex, sg.outputNode.id, newOutIdx)
    }

    fun commitActiveSubgraph() {
        val sgId = activeSubgraphId ?: return
        val existing = subgraphs[sgId] ?: return
        val inNode = nodes.firstOrNull { it.id == existing.inputNode.id }
        val outNode = nodes.firstOrNull { it.id == existing.outputNode.id }
        val innerNodes = nodes.filter { !isBoundaryNode(it) }.mapIndexed { i, n -> uiNodeToLiteGraph(n, i, links) }
        val updated = existing.copy(
            nodes = innerNodes,
            links = links.map { it.toJsonArray() },
            groups = groups.toList(),
            inputNode = if (inNode != null) {
                SubgraphBoundaryNode(inNode.id, listOf(inNode.x, inNode.y, inNode.width, inNode.height))
            } else existing.inputNode,
            outputNode = if (outNode != null) {
                SubgraphBoundaryNode(outNode.id, listOf(outNode.x, outNode.y, outNode.width, outNode.height))
            } else existing.outputNode,
        )
        subgraphs[sgId] = updated
    }

    fun navigateToBreadcrumb(targetIndex: Int) {
        if (targetIndex < 0 || targetIndex >= subgraphStack.size) return
        commitActiveSubgraph()
        var targetFrame: GraphNavFrame? = null
        while (subgraphStack.size > targetIndex) {
            targetFrame = subgraphStack.removeAt(subgraphStack.lastIndex)
        }
        val frame = targetFrame ?: return
        activeSubgraphId = frame.subgraphId
        if (frame.subgraphId != null) {
            val sg = subgraphs[frame.subgraphId]
            if (sg != null) {
                loadSubgraphIntoCanvas(sg)
            } else {
                loadCanvasElements(frame.nodes, frame.links, frame.groups)
            }
        } else {
            loadCanvasElements(frame.nodes, frame.links, frame.groups)
        }
        nextNodeId = max(frame.lastNodeId, nodes.maxOfOrNull { it.id } ?: 0) + 1
        nextLinkId = max(frame.lastLinkId, links.maxOfOrNull { it.id } ?: 0) + 1
        panX = frame.panX
        panY = frame.panY
        zoom = frame.zoom
        statusMessage = if (activeSubgraphId == null) "Returned to root workflow" else "Editing subgraph '${frame.label}'"
    }

    fun unpackSubgraphNode(nodeId: Int): Boolean {
        val sgNode = nodes.firstOrNull { it.id == nodeId } ?: return false
        val sgDef = subgraphs[sgNode.type] ?: return false

        val extIncoming = links.filter { it.targetId == nodeId }
        val extOutgoing = links.filter { it.originId == nodeId }
        val innerLinks = sgDef.links.mapNotNull { LiteGraphLink.fromJsonArray(it) }

        val minInnerX = sgDef.nodes.minOfOrNull { it.posXY().first } ?: 0f
        val minInnerY = sgDef.nodes.minOfOrNull { it.posXY().second } ?: 0f

        val oldToNewId = mutableMapOf<Int, Int>()
        val createdIds = mutableListOf<Int>()
        for (lg in sgDef.nodes) {
            val (ix, iy) = lg.posXY()
            val newId = nextNodeId++
            val uiNode = liteGraphNodeToUiNode(lg.copy(id = newId), emptyList())
            uiNode.x = sgNode.x + (ix - minInnerX)
            uiNode.y = sgNode.y + (iy - minInnerY)
            uiNode.inputs.forEach { it.linkId = null }
            nodes.add(uiNode)
            oldToNewId[lg.id] = newId
            createdIds.add(newId)
        }

        // Remove subgraph wrapper node and its external links
        val removedLinkIds = (extIncoming + extOutgoing).map { it.id }.toSet()
        links.removeAll { it.id in removedLinkIds }
        nodes.forEach { n -> n.inputs.forEach { if (it.linkId in removedLinkIds) it.linkId = null } }
        nodes.removeAll { it.id == nodeId }

        // Recreate internal links
        for (il in innerLinks) {
            if (il.originId == sgDef.inputNode.id) {
                val extIn = extIncoming.firstOrNull { it.targetSlot == il.originSlot } ?: continue
                val newTarget = oldToNewId[il.targetId] ?: continue
                connect(extIn.originId, extIn.originSlot, newTarget, il.targetSlot)
            } else if (il.targetId == sgDef.outputNode.id) {
                val newOrigin = oldToNewId[il.originId] ?: continue
                for (extOut in extOutgoing.filter { it.originSlot == il.targetSlot }) {
                    connect(newOrigin, il.originSlot, extOut.targetId, extOut.targetSlot)
                }
            } else {
                val newOrigin = oldToNewId[il.originId] ?: continue
                val newTarget = oldToNewId[il.targetId] ?: continue
                connect(newOrigin, il.originSlot, newTarget, il.targetSlot)
            }
        }

        selectedNodeIds.clear()
        selectedNodeIds.addAll(createdIds)
        statusMessage = "Unpacked subgraph '${sgDef.name}' (${createdIds.size} nodes)"
        return true
    }

    // ---- Serialization: Nodes 1.0 LiteGraph JSON & Executable Prompt ----

    private fun uiNodeToLiteGraph(n: UiNode, order: Int, activeLinks: List<LiteGraphLink>): LiteGraphNode {
        val widgetVals = buildJsonArray {
            for (w in n.widgets) {
                when (w.type) {
                    "INT" -> add(w.value.toLongOrNull() ?: 0L)
                    "FLOAT" -> add(w.value.toDoubleOrNull() ?: 0.0)
                    "BOOLEAN" -> add(w.value.equals("true", ignoreCase = true))
                    else -> add(w.value)
                }
                if (w.controlAfterGenerate) add(w.controlMode)
            }
        }
        return LiteGraphNode(
            id = n.id,
            type = n.type,
            pos = buildJsonArray { add(n.x.toDouble()); add(n.y.toDouble()) },
            size = buildJsonArray { add(n.width.toDouble()); add(n.height.toDouble()) },
            flags = if (n.collapsed) buildJsonObject { put("collapsed", true) } else JsonObject(emptyMap()),
            order = order,
            mode = n.mode,
            inputs = n.inputs.mapIndexed { sIdx, s ->
                LiteGraphInputSlot(
                    name = s.name,
                    type = JsonPrimitive(s.type),
                    link = s.linkId,
                    widget = if (s.fromWidget) buildJsonObject { put("name", s.name) } else null,
                    slotIndex = sIdx,
                )
            },
            outputs = n.outputs.mapIndexed { sIdx, s ->
                val outLinks = activeLinks.filter { it.originId == n.id && it.originSlot == sIdx }.map { it.id }
                LiteGraphOutputSlot(s.name, JsonPrimitive(s.type), outLinks, slotIndex = sIdx)
            },
            title = n.title,
            properties = JsonObject(n.properties.toMap()),
            widgetsValues = widgetVals,
            color = n.color,
            bgcolor = n.bgColor,
        )
    }

    private fun liteGraphNodeToUiNode(lg: LiteGraphNode, parsedLinks: List<LiteGraphLink>): UiNode {
        val (px, py) = lg.posXY()
        val (sw, sh) = lg.sizeWH()
        val schema = schemas[lg.type]
        val virtualSpec = frontendExtensions.virtualNode(lg.type)
        val renderer = frontendExtensions.rendererFor(lg.type)
        val sgDef = subgraphs[lg.type]
        val inputs = lg.inputs.map {
            UiSlot(it.name, it.typeString(), it.link, fromWidget = it.widget != null)
        }.toMutableList()
        val outputs = lg.outputs.map { UiSlot(it.name, it.typeString()) }.toMutableList()

        val linkedWidgetNames = inputs.filter { it.fromWidget || it.linkId != null }.map { it.name }.toSet()

        val widgets = mutableListOf<UiWidget>()
        val rawVals = lg.widgetsValues
        if (sgDef != null) {
            if (inputs.isEmpty()) sgDef.inputs.forEach { inputs.add(UiSlot(it.name, it.type)) }
            if (outputs.isEmpty()) sgDef.outputs.forEach { outputs.add(UiSlot(it.name, it.type)) }
        } else if (schema != null) {
            if (inputs.isEmpty()) schema.linkInputs().forEach { inputs.add(UiSlot(it.name, it.type)) }
            if (outputs.isEmpty()) schema.outputs.forEach { outputs.add(UiSlot(it.name, it.type)) }

            var wi = 0
            val arr = rawVals as? JsonArray
            for (wDef in schema.widgetInputs()) {
                val v = when {
                    arr != null && wi < arr.size -> {
                        val el = arr[wi++]
                        (el as? JsonPrimitive)?.content ?: el.toString()
                    }
                    rawVals is JsonObject && wDef.name in rawVals -> {
                        (rawVals[wDef.name] as? JsonPrimitive)?.content ?: rawVals[wDef.name].toString()
                    }
                    else -> (wDef.defaultValue as? JsonPrimitive)?.content ?: wDef.comboOptions.firstOrNull() ?: ""
                }
                var ctrl = "randomize"
                if (wDef.controlAfterGenerate && arr != null && wi < arr.size) {
                    val maybeCtrl = (arr[wi] as? JsonPrimitive)?.contentOrNull
                    if (maybeCtrl in setOf("fixed", "increment", "decrement", "randomize")) {
                        ctrl = maybeCtrl!!
                        wi++
                    }
                }
                widgets.add(
                    UiWidget(
                        name = wDef.name,
                        type = wDef.type,
                        value = v,
                        options = wDef.comboOptions,
                        min = wDef.min,
                        max = wDef.max,
                        step = wDef.step,
                        multiline = wDef.multiline,
                        controlAfterGenerate = wDef.controlAfterGenerate,
                        controlMode = ctrl,
                        convertedToInput = wDef.name in linkedWidgetNames,
                    )
                )
            }
        } else if (virtualSpec != null) {
            if (inputs.isEmpty()) virtualSpec.inputs.forEach { inputs.add(UiSlot(it.name, it.type)) }
            if (outputs.isEmpty()) virtualSpec.outputs.forEach { outputs.add(UiSlot(it.name, it.type)) }
            val arr = rawVals as? JsonArray
            virtualSpec.widgets.forEachIndexed { idx, wSpec ->
                val v = when {
                    arr != null && idx < arr.size -> (arr[idx] as? JsonPrimitive)?.content ?: arr[idx].toString()
                    rawVals is JsonObject && wSpec.name in rawVals -> (rawVals[wSpec.name] as? JsonPrimitive)?.content ?: rawVals[wSpec.name].toString()
                    else -> wSpec.defaultValue
                }
                widgets.add(
                    UiWidget(
                        name = wSpec.name,
                        type = wSpec.type,
                        value = v,
                        options = wSpec.options,
                        min = wSpec.min,
                        max = wSpec.max,
                        step = wSpec.step,
                        multiline = wSpec.multiline,
                    )
                )
            }
        } else if (rawVals is JsonArray) {
            rawVals.forEachIndexed { idx, el ->
                widgets.add(UiWidget("arg_$idx", "STRING", (el as? JsonPrimitive)?.content ?: el.toString()))
            }
        }

        // Remove unlinked converted-widget slots that ComfyUI serialized as widget placeholders without active links
        // only if the widget is NOT converted; if a slot has a link, keep it!
        val schemaLinkNames = schema?.linkInputs()?.map { it.name }?.toSet() ?: emptySet()
        for (s in inputs) {
            if (s.fromWidget && s.linkId == null && s.name !in schemaLinkNames) {
                widgets.firstOrNull { it.name == s.name }?.isConvertedToInput = false
            }
        }
        inputs.removeAll { it.fromWidget && it.linkId == null && it.name !in schemaLinkNames }

        val mergedProps = LinkedHashMap<String, JsonElement>()
        virtualSpec?.defaultProperties?.let { mergedProps.putAll(it) }
        mergedProps.putAll(lg.properties)

        val minLoadedW = renderer?.minLoadedWidth(lg.type) ?: virtualSpec?.minWidth ?: 120f
        val uiNode = UiNode(
            id = lg.id,
            type = lg.type,
            title = lg.title ?: sgDef?.name ?: schema?.displayName ?: virtualSpec?.displayName ?: lg.type,
            x = px,
            y = py,
            width = max(minLoadedW, sw),
            height = max(58f, sh),
            mode = lg.mode,
            collapsed = lg.isCollapsed,
            color = lg.color ?: virtualSpec?.defaultColor ?: if (sgDef != null) "#23394D" else null,
            bgColor = lg.bgcolor ?: virtualSpec?.defaultBgColor,
            inputs = inputs,
            outputs = outputs,
            widgets = widgets,
            initialProperties = mergedProps,
        )
        renderer?.onNodeCreated(uiNode, this)
        uiNode.height = max(uiNode.height, computeNodeMinHeight(uiNode))
        return uiNode
    }

    private fun loadCanvasElements(
        lgNodes: List<LiteGraphNode>,
        rawLinks: List<JsonArray>,
        lgGroups: List<LiteGraphGroup>,
    ) {
        nodes.clear()
        links.clear()
        groups.clear()
        selectedNodeIds.clear()

        val parsedLinks = rawLinks.mapNotNull { LiteGraphLink.fromJsonArray(it) }
        links.addAll(parsedLinks)
        groups.addAll(lgGroups)
        for (lg in lgNodes) {
            nodes.add(liteGraphNodeToUiNode(lg, parsedLinks))
        }
        for (n in nodes) {
            frontendExtensions.rendererFor(n.type)?.onLinksChanged(n, this)
        }
        nextNodeId = (nodes.filter { it.id > 0 }.maxOfOrNull { it.id } ?: 0) + 1
        nextLinkId = (links.maxOfOrNull { it.id } ?: 0) + 1
    }

    fun exportLiteGraphWorkflow(): LiteGraphWorkflow {
        if (activeSubgraphId != null && subgraphStack.isNotEmpty()) {
            commitActiveSubgraph()
            val root = subgraphStack.first()
            return LiteGraphWorkflow(
                lastNodeId = root.lastNodeId,
                lastLinkId = root.lastLinkId,
                nodes = root.nodes,
                links = root.links,
                groups = root.groups,
                definitions = if (subgraphs.isEmpty()) null else WorkflowDefinitions(subgraphs.values.toList()),
            )
        }
        val lgNodes = nodes.filter { !isBoundaryNode(it) }.mapIndexed { idx, n -> uiNodeToLiteGraph(n, idx, links) }
        return LiteGraphWorkflow(
            lastNodeId = nextNodeId - 1,
            lastLinkId = nextLinkId - 1,
            nodes = lgNodes,
            links = links.map { it.toJsonArray() },
            groups = groups.toList(),
            definitions = if (subgraphs.isEmpty()) null else WorkflowDefinitions(subgraphs.values.toList()),
        )
    }

    fun loadLiteGraphWorkflow(wf: LiteGraphWorkflow) {
        subgraphStack.clear()
        activeSubgraphId = null
        subgraphs.clear()
        wf.definitions?.subgraphs?.forEach { subgraphs[it.id] = it }

        loadCanvasElements(wf.nodes, wf.links, wf.groups)
        nextNodeId = max(wf.lastNodeId, nodes.maxOfOrNull { it.id } ?: 0) + 1
        nextLinkId = max(wf.lastLinkId, links.maxOfOrNull { it.id } ?: 0) + 1
        statusMessage = "Loaded workflow (${nodes.size} nodes, ${links.size} links" +
            if (subgraphs.isNotEmpty()) ", ${subgraphs.size} subgraph(s))" else ")"
    }

    fun newBlankWorkflow() {
        subgraphStack.clear()
        activeSubgraphId = null
        subgraphs.clear()
        nodes.clear()
        links.clear()
        groups.clear()
        selectedNodeIds.clear()
        nextNodeId = 1
        nextLinkId = 1
        currentWorkflowName = "untitled.json"
        statusMessage = "Created blank workflow"
    }

    fun refreshWorkflows() {
        scope.launch { savedWorkflows = client.listWorkflows() }
    }

    fun saveCurrentWorkflow(name: String = currentWorkflowName) {
        val clean = if (name.endsWith(".json", true)) name else "$name.json"
        currentWorkflowName = clean
        val jsonText = WorkflowJson.encodeWorkflow(exportLiteGraphWorkflow())
        scope.launch {
            val ok = client.saveWorkflowJson(clean, jsonText)
            if (ok) {
                savedWorkflows = client.listWorkflows()
                statusMessage = "Saved workflow '$clean'"
            } else {
                // Fallback to local user/default/workflows if connected to vanilla ComfyUI
                val localDir = File(FolderPaths.komfyRootDir, "user/default/workflows").also { it.mkdirs() }
                File(localDir, clean).writeText(jsonText)
                statusMessage = "Saved '$clean' locally"
            }
        }
    }

    fun openSavedWorkflow(name: String, viewportW: Float = 1280f, viewportH: Float = 760f) {
        scope.launch {
            val text = client.loadWorkflowJson(name)
            if (text != null) {
                runCatching {
                    loadLiteGraphWorkflow(WorkflowJson.parseWorkflow(text))
                    currentWorkflowName = name
                    fitView(viewportW, viewportH)
                }.onFailure {
                    lastError = "Load failed: ${it.message}"
                    statusMessage = "Load failed: ${it.message}"
                }
            } else {
                statusMessage = "Could not load '$name'"
            }
        }
    }

    fun deleteSavedWorkflow(name: String) {
        scope.launch {
            if (client.deleteWorkflow(name)) {
                savedWorkflows = client.listWorkflows()
                statusMessage = "Deleted '$name'"
            }
        }
    }

    fun updateSettings(newSettings: KomfySettingsDto) {
        val prev = settings
        val pathsChanged = prev.modelRoots != newSettings.modelRoots ||
            prev.autoDetectLocalComfyUi != newSettings.autoDetectLocalComfyUi ||
            prev.outputDirOverride != newSettings.outputDirOverride ||
            prev.inputDirOverride != newSettings.inputDirOverride
        settings = newSettings
        KomfyRuntimeSettings.apply(newSettings, reloadFolders = false)
        scope.launch {
            client.saveSettings(newSettings)
            if (pathsChanged) {
                client.fetchModelPathsStatus()?.let { modelPathsStatus = it }
                runCatching { schemas = client.fetchObjectInfo() }
                statusMessage = "Updated model paths & rescanned models"
            }
        }
    }

    fun refreshCustomNodes() {
        scope.launch {
            client.fetchCustomNodesInventory()?.let { customNodesInventory = it }
        }
    }

    fun toggleCustomNodePack(id: String, enabled: Boolean) {
        scope.launch {
            customNodesBusy = true
            try {
                client.toggleCustomNodePack(id, enabled).onSuccess { inv ->
                    customNodesInventory = inv
                    runCatching { schemas = client.fetchObjectInfo() }
                    runCatching { extensionManager.reloadExternalExtensions() }
                    statusMessage = "${if (enabled) "Enabled" else "Disabled"} $id (${inv.totalRegisteredNodes} nodes)"
                }.onFailure { err ->
                    lastError = err.message
                    statusMessage = "Toggle failed: ${err.message}"
                }
            } finally {
                customNodesBusy = false
            }
        }
    }

    fun reloadCustomNodePack(id: String? = null) {
        scope.launch {
            customNodesBusy = true
            try {
                client.reloadCustomNodePack(id).onSuccess { inv ->
                    customNodesInventory = inv
                    runCatching { schemas = client.fetchObjectInfo() }
                    runCatching { extensionManager.reloadExternalExtensions() }
                    statusMessage = if (id == null) {
                        "Reloaded all custom nodes (${inv.totalRegisteredNodes} nodes)"
                    } else {
                        "Reloaded $id (${inv.totalRegisteredNodes} nodes)"
                    }
                }.onFailure { err ->
                    lastError = err.message
                    statusMessage = "Reload failed: ${err.message}"
                }
            } finally {
                customNodesBusy = false
            }
        }
    }

    fun createCustomNodeScript(name: String, onCreated: () -> Unit = {}) {
        scope.launch {
            customNodesBusy = true
            try {
                client.createCustomNodeScript(name).onSuccess { inv ->
                    customNodesInventory = inv
                    runCatching { schemas = client.fetchObjectInfo() }
                    statusMessage = "Created & loaded $name.komfy.kts"
                    onCreated()
                }.onFailure { err ->
                    lastError = err.message
                    statusMessage = "Create failed: ${err.message}"
                }
            } finally {
                customNodesBusy = false
            }
        }
    }

    fun installCustomNodeFile(file: File) {
        scope.launch {
            customNodesBusy = true
            try {
                client.installCustomNodeFile(file).onSuccess { inv ->
                    customNodesInventory = inv
                    runCatching { schemas = client.fetchObjectInfo() }
                    runCatching { extensionManager.reloadExternalExtensions() }
                    statusMessage = "Installed & loaded ${file.name} (${inv.totalRegisteredNodes} nodes)"
                }.onFailure { err ->
                    lastError = err.message
                    statusMessage = "Install failed: ${err.message}"
                }
            } finally {
                customNodesBusy = false
            }
        }
    }

    fun deleteCustomNodePack(id: String) {
        scope.launch {
            customNodesBusy = true
            try {
                client.deleteCustomNodePack(id).onSuccess { inv ->
                    customNodesInventory = inv
                    runCatching { schemas = client.fetchObjectInfo() }
                    runCatching { extensionManager.reloadExternalExtensions() }
                    statusMessage = "Deleted $id (${inv.totalRegisteredNodes} nodes)"
                }.onFailure { err ->
                    lastError = err.message
                    statusMessage = "Delete failed: ${err.message}"
                }
            } finally {
                customNodesBusy = false
            }
        }
    }

    fun refreshModelPaths() {
        scope.launch {
            client.fetchModelPathsStatus()?.let { modelPathsStatus = it }
        }
    }

    fun rescanModels() {
        scope.launch {
            client.rescanModels()?.let { st ->
                modelPathsStatus = st
                runCatching { schemas = client.fetchObjectInfo() }
                val total = st.folderCounts.values.sum()
                statusMessage = "Rescanned model folders ($total models indexed)"
            }
        }
    }

    fun isImageLoaderNode(node: UiNode): Boolean =
        node.type == "LoadImage" ||
            node.type == "LoadImageMask" ||
            node.widgets.any { it.name == "image" && it.type == "COMBO" }

    fun isImageDropTargetNode(node: UiNode): Boolean =
        isImageLoaderNode(node) || frontendExtensions.rendererFor(node.type)?.fileDropHint(node, this) != null

    fun externalDropHintForNode(node: UiNode?): String = when {
        node == null -> "Drop image to load workflow (or create Load Image)"
        else -> frontendExtensions.rendererFor(node.type)?.fileDropHint(node, this)
            ?: "Drop image into ${node.title}"
    }

    fun hitTestNodeWorld(world: Offset): UiNode? {
        for (n in nodes.asReversed()) {
            val h = if (n.collapsed) 30f else n.height
            if (world.x in n.x..(n.x + n.width) && world.y in n.y..(n.y + h)) {
                return n
            }
        }
        return null
    }

    fun updateExternalDragHover(screenPos: Offset?) {
        externalDragScreenPos = screenPos
        externalDragTargetNodeId = screenPos?.let { pos ->
            val hit = hitTestNodeWorld(screenToWorld(pos))
            if (hit != null && isImageDropTargetNode(hit)) hit.id else null
        }
    }

    fun parseAnnotatedImageRef(raw: String, defaultType: String = "input"): ImageRef {
        val trimmed = raw.trim()
        var pathPart = trimmed
        var type = defaultType
        val bracketIdx = trimmed.lastIndexOf('[')
        if (bracketIdx > 0 && trimmed.endsWith("]")) {
            type = trimmed.substring(bracketIdx + 1, trimmed.length - 1).trim().lowercase().ifBlank { defaultType }
            pathPart = trimmed.substring(0, bracketIdx).trim()
        }
        val normalized = pathPart.replace('\\', '/').trimStart('/')
        val slashIdx = normalized.lastIndexOf('/')
        return if (slashIdx >= 0) {
            ImageRef(
                filename = normalized.substring(slashIdx + 1),
                subfolder = normalized.substring(0, slashIdx),
                type = type,
            )
        } else {
            ImageRef(filename = normalized, subfolder = "", type = type)
        }
    }

    fun formatAnnotatedImageValue(ref: ImageRef): String {
        val rel = if (ref.subfolder.isNotBlank()) "${ref.subfolder}/${ref.filename}" else ref.filename
        return if (ref.subfolder.isNotBlank() || ref.type != "input") "$rel [${ref.type}]" else rel
    }

    fun resolveNodeImageRef(node: UiNode): ImageRef? {
        if (isImageLoaderNode(node)) {
            val v = node.widgets.firstOrNull { it.name == "image" }?.value
                ?: node.widgets.firstOrNull { it.type == "COMBO" }?.value
            if (!v.isNullOrBlank() && v != "none") {
                return parseAnnotatedImageRef(v, "input")
            }
        }
        return node.previewImageRef
    }

    fun hasEditableImage(node: UiNode): Boolean =
        isImageLoaderNode(node) || node.previewImages.isNotEmpty() || node.previewImageRef != null

    fun hasMaskApplied(node: UiNode): Boolean {
        val v = node.widgets.firstOrNull { it.name == "image" }?.value.orEmpty()
        return node.originalUnmaskedImageValue != null || v.contains("clipspace/", ignoreCase = true)
    }

    fun resolveNodeLocalImageFile(node: UiNode): File? {
        if (isImageLoaderNode(node)) {
            val v = node.widgets.firstOrNull { it.name == "image" }?.value.orEmpty()
            FolderPaths.resolveAnnotatedImageFile(v)?.let { return it }
        }
        val ref = resolveNodeImageRef(node) ?: return null
        val base = when (ref.type) {
            "temp" -> FolderPaths.tempDir
            "output" -> FolderPaths.outputDir
            else -> FolderPaths.inputDir
        }
        val dir = if (ref.subfolder.isNotBlank()) File(base, ref.subfolder) else base
        return File(dir, ref.filename).takeIf { it.isFile }
    }

    private suspend fun loadBufferedImageForNode(node: UiNode): java.awt.image.BufferedImage? {
        val ref = resolveNodeImageRef(node)
        val bytes: ByteArray? = (ref?.let { client.fetchImageBytes(it) })
            ?: resolveNodeLocalImageFile(node)?.takeIf { it.isFile }?.readBytes()
        if (bytes != null) {
            val decoded = runCatching { javax.imageio.ImageIO.read(bytes.inputStream()) }.getOrNull()
            if (decoded != null) {
                return toStraightArgb(decoded)
            }
        }
        return null
    }

    private fun toStraightArgb(src: java.awt.image.BufferedImage): java.awt.image.BufferedImage {
        if (src.type == java.awt.image.BufferedImage.TYPE_INT_ARGB && !src.isAlphaPremultiplied) return src
        val w = src.width
        val h = src.height
        val out = java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_INT_ARGB)
        for (y in 0 until h) {
            for (x in 0 until w) {
                out.setRGB(x, y, src.getRGB(x, y))
            }
        }
        return out
    }

    fun openMaskEditorForNode(nodeId: Int) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        scope.launch {
            val img = loadBufferedImageForNode(node)
            if (img == null) {
                statusMessage = "No image available to edit on ${node.title}"
                return@launch
            }
            val ref = resolveNodeImageRef(node)
            maskEditorSession = MaskEditorSession(
                targetNodeId = node.id,
                sourceImage = img,
                originalRef = ref,
                isLoaderNode = isImageLoaderNode(node),
                displayTitle = "${node.title} (#${node.id})",
            )
        }
    }

    fun saveMaskFromEditor(session: MaskEditorSession, mask: FloatArray) {
        scope.launch {
            val src = session.sourceImage
            val w = src.width
            val h = src.height
            val out = java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_INT_ARGB)
            var idx = 0
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val rgb = src.getRGB(x, y) and 0x00FFFFFF
                    val m = mask.getOrElse(idx++) { 0f }.coerceIn(0f, 1f)
                    val alpha = ((1f - m) * 255f).toInt().coerceIn(0, 255)
                    out.setRGB(x, y, (alpha shl 24) or rgb)
                }
            }
            val baos = java.io.ByteArrayOutputStream()
            javax.imageio.ImageIO.write(out, "png", baos)
            val pngBytes = baos.toByteArray()
            val filename = "clipspace-mask-${System.currentTimeMillis()}.png"

            val savedRef = client.uploadMaskBytes(
                filename = filename,
                pngBytes = pngBytes,
                originalRef = session.originalRef,
                subfolder = "clipspace",
                type = "input",
            ) ?: run {
                val dest = File(File(FolderPaths.inputDir, "clipspace").apply { mkdirs() }, filename)
                dest.writeBytes(pngBytes)
                ImageRef(filename = dest.name, subfolder = "clipspace", type = "input")
            }

            val annotated = formatAnnotatedImageValue(savedRef)
            val bmp = decodeBitmap(pngBytes)
            val cacheKey = "${savedRef.type}/${savedRef.subfolder}/${savedRef.filename}"
            if (bmp != null) putCachedImage(cacheKey, bmp)

            val targetNode = nodes.firstOrNull { it.id == session.targetNodeId }
            if (targetNode != null && session.isLoaderNode) {
                val imgWidget = targetNode.widgets.firstOrNull { it.name == "image" }
                    ?: targetNode.widgets.firstOrNull { it.type == "COMBO" }
                if (imgWidget != null) {
                    if (targetNode.originalUnmaskedImageValue == null && !imgWidget.value.contains("clipspace/")) {
                        targetNode.originalUnmaskedImageValue = imgWidget.value
                    }
                    if (annotated !in imgWidget.options) {
                        imgWidget.options = (imgWidget.options.filter { it != "none" } + annotated).distinct()
                    }
                    imgWidget.value = annotated
                }
                targetNode.previewImageRef = savedRef
                if (bmp != null) {
                    targetNode.previewImages = listOf(bmp)
                    targetNode.height = max(targetNode.height, computeNodeMinHeight(targetNode))
                }
                statusMessage = "Saved mask to ${targetNode.title} ($annotated)"
            } else {
                // Source was PreviewImage / SaveImage -> spawn a ready-to-use LoadImage right beside it!
                val spawnX = (targetNode?.x ?: 200f) + (targetNode?.width ?: 240f) + 50f
                val spawnY = targetNode?.y ?: 120f
                val created = addNode("LoadImage", spawnX, spawnY)
                applyUploadedImageToNode(created, annotated, bmp, savedRef)
                selectedNodeIds.clear()
                selectedNodeIds.add(created.id)
                statusMessage = "Created LoadImage with mask ($annotated)"
            }
            maskEditorSession = null
            requestCanvasFocus()
        }
    }

    fun clearMaskOnNode(nodeId: Int) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        if (!isImageLoaderNode(node)) return
        val imgWidget = node.widgets.firstOrNull { it.name == "image" } ?: return
        val origVal = node.originalUnmaskedImageValue
        if (!origVal.isNullOrBlank()) {
            node.originalUnmaskedImageValue = null
            imgWidget.value = origVal
            loadImagePreviewForNode(node, origVal)
            statusMessage = "Cleared mask on ${node.title} (restored $origVal)"
            return
        }
        // Fallback: flatten alpha to fully opaque and re-upload as a clean image
        scope.launch {
            val img = loadBufferedImageForNode(node) ?: return@launch
            val opaque = java.awt.image.BufferedImage(img.width, img.height, java.awt.image.BufferedImage.TYPE_INT_RGB)
            for (y in 0 until img.height) {
                for (x in 0 until img.width) {
                    opaque.setRGB(x, y, img.getRGB(x, y) and 0x00FFFFFF)
                }
            }
            val baos = java.io.ByteArrayOutputStream()
            javax.imageio.ImageIO.write(opaque, "png", baos)
            val bytes = baos.toByteArray()
            val name = uploadOrSaveInput("unmasked_${System.currentTimeMillis()}.png", bytes)
            applyUploadedImageToNode(node, name, decodeBitmap(bytes), ImageRef(name, "", "input"))
            statusMessage = "Cleared mask on ${node.title}"
        }
    }

    fun copyNodeImageToClipboard(nodeId: Int) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        scope.launch {
            val img = loadBufferedImageForNode(node)
            if (img == null) {
                statusMessage = "No image to copy on ${node.title}"
                return@launch
            }
            val ok = ai.komfyui.ui.overlays.copyImageToSystemClipboard(img)
            statusMessage = if (ok) "Copied image (${img.width}x${img.height}) to clipboard" else "Clipboard copy unavailable"
        }
    }

    fun pasteClipboardImageIntoNode(nodeId: Int) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        if (!isImageLoaderNode(node)) return
        scope.launch {
            val img = ai.komfyui.ui.overlays.readImageFromSystemClipboard()
            if (img == null) {
                statusMessage = "No image found in clipboard"
                return@launch
            }
            val baos = java.io.ByteArrayOutputStream()
            javax.imageio.ImageIO.write(img, "png", baos)
            val bytes = baos.toByteArray()
            val name = uploadOrSaveInput("pasted_${System.currentTimeMillis()}.png", bytes)
            node.originalUnmaskedImageValue = null
            applyUploadedImageToNode(node, name, decodeBitmap(bytes), ImageRef(name, "", "input"))
            statusMessage = "Pasted clipboard image into ${node.title}"
        }
    }

    fun uploadImageFileToNode(nodeId: Int, file: File) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        if (!isImageLoaderNode(node) || !file.isFile) return
        scope.launch {
            val bytes = file.readBytes()
            val uploadedName = uploadOrSaveInput(file.name, bytes)
            node.originalUnmaskedImageValue = null
            applyUploadedImageToNode(node, uploadedName, decodeBitmap(bytes), ImageRef(uploadedName, "", "input"))
            statusMessage = "Loaded '$uploadedName' into ${node.title}"
        }
    }

    fun saveNodeImageToFile(nodeId: Int, destFile: File) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        scope.launch {
            val img = loadBufferedImageForNode(node)
            if (img == null) {
                statusMessage = "No image to save on ${node.title}"
                return@launch
            }
            runCatching {
                destFile.parentFile?.mkdirs()
                javax.imageio.ImageIO.write(img, "png", destFile)
            }.onSuccess {
                statusMessage = "Saved image to ${destFile.name}"
            }.onFailure { err ->
                statusMessage = "Save image failed: ${err.message}"
            }
        }
    }

    fun sendNodeImageToLoadImage(nodeId: Int) {
        val node = nodes.firstOrNull { it.id == nodeId } ?: return
        scope.launch {
            val img = loadBufferedImageForNode(node)
            if (img == null) {
                statusMessage = "No image to send on ${node.title}"
                return@launch
            }
            val baos = java.io.ByteArrayOutputStream()
            javax.imageio.ImageIO.write(img, "png", baos)
            val bytes = baos.toByteArray()
            val baseName = resolveNodeImageRef(node)?.filename?.substringBeforeLast('.') ?: "image"
            val uploadedName = uploadOrSaveInput("${baseName}_input_${System.currentTimeMillis() % 10000}.png", bytes)
            val created = addNode("LoadImage", node.x + node.width + 50f, node.y)
            applyUploadedImageToNode(created, uploadedName, decodeBitmap(bytes), ImageRef(uploadedName, "", "input"))
            selectedNodeIds.clear()
            selectedNodeIds.add(created.id)
            statusMessage = "Sent image to new LoadImage ($uploadedName)"
        }
    }

    fun loadImagePreviewForNode(node: UiNode, filename: String) {
        if (filename.isBlank() || filename == "none") return
        val ref = parseAnnotatedImageRef(filename, "input")
        val key = "${ref.type}/${ref.subfolder}/${ref.filename}"
        node.previewImageRef = ref
        imageCache[key]?.let { cached ->
            node.previewImages = listOf(cached)
            node.height = max(node.height, computeNodeMinHeight(node))
            return
        }
        scope.launch {
            val bmp = client.fetchImage(ref) ?: runCatching {
                val local = FolderPaths.resolveAnnotatedImageFile(filename)
                    ?: File(FolderPaths.inputDir, filename).takeIf { it.isFile }
                    ?: File(filename)
                if (local.isFile) SkiaImage.makeFromEncoded(local.readBytes()).toComposeImageBitmap() else null
            }.getOrNull()
            if (bmp != null) {
                putCachedImage(key, bmp)
                node.previewImages = listOf(bmp)
                node.height = max(node.height, computeNodeMinHeight(node))
            }
        }
    }

    private fun decodeBitmap(bytes: ByteArray): ImageBitmap? =
        runCatching { SkiaImage.makeFromEncoded(bytes).toComposeImageBitmap() }.getOrNull()

    fun isImageFilename(name: String): Boolean = isImageExtension(name)

    private fun isImageExtension(name: String): Boolean {
        val ext = name.substringAfterLast('.', "").lowercase()
        return ext in setOf("png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff")
    }

    suspend fun uploadAndDecodeInputImage(filename: String, bytes: ByteArray): Pair<String, ImageBitmap?> {
        val bmp = decodeBitmap(bytes)
        val uploadedName = uploadOrSaveInput(filename, bytes)
        return uploadedName to bmp
    }

    fun applyUploadedImageToNode(
        node: UiNode,
        uploadedName: String,
        bmp: ImageBitmap?,
        ref: ImageRef = parseAnnotatedImageRef(uploadedName, "input"),
    ) {
        val imgWidget = node.widgets.firstOrNull { it.name == "image" }
            ?: node.widgets.firstOrNull { it.type == "COMBO" }
        if (imgWidget != null) {
            val nextOpts = imgWidget.options.filter { it != "none" && it != uploadedName } + uploadedName
            imgWidget.options = nextOpts.sorted()
            imgWidget.value = uploadedName
        }
        node.previewImageRef = ref
        if (bmp != null) {
            putCachedImage("${ref.type}/${ref.subfolder}/${ref.filename}", bmp)
            node.previewImages = listOf(bmp)
            node.height = max(node.height, computeNodeMinHeight(node))
        } else {
            loadImagePreviewForNode(node, uploadedName)
        }
    }

    private suspend fun uploadOrSaveInput(filename: String, bytes: ByteArray): String {
        val uploaded = client.uploadImageBytes(filename, bytes)
        if (!uploaded.isNullOrBlank()) return uploaded
        // Offline / local fallback directly into input dir
        val safeName = File(filename).name.ifBlank { "upload_${System.currentTimeMillis()}.png" }
        val dest = File(FolderPaths.inputDir, safeName)
        dest.parentFile?.mkdirs()
        dest.writeBytes(bytes)
        return dest.name
    }

    /**
     * Handles OS drag-and-drop of image files or workflow JSON files onto the canvas:
     * - Dropped on an image-loading node (`LoadImage` etc.): uploads & loads into that node.
     * - Dropped on `UC_CreateBoundingBoxes`: uploads, spawns a wired `LoadImage -> background` node & sets canvas bg.
     * - Dropped on empty space: loads embedded ComfyUI workflow if present; otherwise creates a `LoadImage` node.
     */
    fun handleExternalDropFiles(files: List<File>, dropScreenPos: Offset, viewportSize: IntSize) {
        updateExternalDragHover(null)
        val valid = files.filter { it.isFile }
        if (valid.isEmpty()) return

        val worldPos = screenToWorld(dropScreenPos)
        val hitNode = hitTestNodeWorld(worldPos)

        // 1. Workflow JSON file dropped directly onto canvas
        val jsonFile = valid.firstOrNull { it.extension.equals("json", ignoreCase = true) }
        if (jsonFile != null) {
            loadFromFile(jsonFile)
            fitView(viewportSize.width.toFloat(), viewportSize.height.toFloat())
            return
        }

        val imageFiles = valid.filter { isImageExtension(it.name) }
        if (imageFiles.isEmpty()) {
            statusMessage = "Unsupported dropped file: ${valid.first().name}"
            return
        }

        // 2. Dropped directly onto a node with a custom frontend file drop handler (e.g. BoundingBoxEditor)
        if (hitNode != null) {
            val renderer = frontendExtensions.rendererFor(hitNode.type)
            if (renderer != null && renderer.onFilesDropped(NodeFileDropContext(hitNode, this, valid, worldPos))) {
                return
            }
        }

        // 3. Dropped directly onto an image-loading node (e.g. LoadImage) -> load image into that node
        if (hitNode != null && isImageLoaderNode(hitNode)) {
            val file = imageFiles.first()
            scope.launch {
                val bytes = runCatching { file.readBytes() }.getOrNull() ?: return@launch
                val bmp = decodeBitmap(bytes)
                val uploadedName = uploadOrSaveInput(file.name, bytes)
                applyUploadedImageToNode(hitNode, uploadedName, bmp)
                selectedNodeIds.clear()
                selectedNodeIds.add(hitNode.id)
                statusMessage = "Loaded '$uploadedName' into ${hitNode.title}"
                client.fetchObjectInfo()?.let { schemas = it }
            }
            return
        }

        // 4. Dropped onto empty space (or non-image-loader node): check for embedded workflow first!
        if (imageFiles.size == 1) {
            val first = imageFiles.first()
            val embeddedWorkflow = ImageCodec.extractComfyWorkflowJson(first)
            if (!embeddedWorkflow.isNullOrBlank()) {
                val parsed = runCatching { WorkflowJson.parseWorkflow(embeddedWorkflow) }.getOrNull()
                if (parsed != null && parsed.nodes.isNotEmpty()) {
                    loadLiteGraphWorkflow(parsed)
                    currentWorkflowName = "${first.nameWithoutExtension}.json"
                    fitView(viewportSize.width.toFloat(), viewportSize.height.toFloat())
                    statusMessage = "Loaded workflow from ${first.name}"
                    return
                }
            }
        }

        // 5. Image has no embedded workflow -> upload & create LoadImage node(s) at the drop point!
        scope.launch {
            selectedNodeIds.clear()
            imageFiles.forEachIndexed { idx, file ->
                val bytes = runCatching { file.readBytes() }.getOrNull() ?: return@forEachIndexed
                val bmp = decodeBitmap(bytes)
                val uploadedName = uploadOrSaveInput(file.name, bytes)
                val loadNode = addNode("LoadImage", worldPos.x + idx * 36f, worldPos.y + idx * 36f)
                applyUploadedImageToNode(loadNode, uploadedName, bmp)
                selectedNodeIds.add(loadNode.id)
            }
            statusMessage = if (imageFiles.size == 1) {
                "Created Load Image for '${imageFiles.first().name}'"
            } else {
                "Created ${imageFiles.size} Load Image nodes"
            }
            client.fetchObjectInfo()?.let { schemas = it }
        }
    }

    /** Handles raw dragged image bytes (e.g. dragged directly from a web browser or screenshot tool). */
    fun handleExternalDropImageBytes(filename: String, bytes: ByteArray, dropScreenPos: Offset, viewportSize: IntSize) {
        updateExternalDragHover(null)
        val worldPos = screenToWorld(dropScreenPos)
        val hitNode = hitTestNodeWorld(worldPos)

        if (hitNode != null) {
            val renderer = frontendExtensions.rendererFor(hitNode.type)
            if (renderer != null && renderer.onImageBytesDropped(NodeImageBytesDropContext(hitNode, this, filename, bytes, worldPos))) {
                return
            }
        }

        val bmp = decodeBitmap(bytes)
        scope.launch {
            val uploadedName = uploadOrSaveInput(filename, bytes)
            when {
                hitNode != null && isImageLoaderNode(hitNode) -> {
                    applyUploadedImageToNode(hitNode, uploadedName, bmp)
                    selectedNodeIds.clear(); selectedNodeIds.add(hitNode.id)
                    statusMessage = "Loaded '$uploadedName' into ${hitNode.title}"
                }
                else -> {
                    val loadNode = addNode("LoadImage", worldPos.x, worldPos.y)
                    applyUploadedImageToNode(loadNode, uploadedName, bmp)
                    selectedNodeIds.clear(); selectedNodeIds.add(loadNode.id)
                    statusMessage = "Created Load Image for '$uploadedName'"
                }
            }
            client.fetchObjectInfo()?.let { schemas = it }
        }
    }

    fun loadFromFile(file: File) {
        try {
            if (file.extension.equals("png", ignoreCase = true)) {
                val meta = ImageCodec.readPngMetadata(file)
                val wfStr = meta["workflow"] ?: error("PNG file has no embedded ComfyUI 'workflow' metadata")
                loadLiteGraphWorkflow(WorkflowJson.parseWorkflow(wfStr))
            } else {
                loadLiteGraphWorkflow(WorkflowJson.parseWorkflow(file.readText()))
            }
            currentWorkflowName = file.nameWithoutExtension + ".json"
        } catch (e: Exception) {
            lastError = "Load failed: ${e.message}"
            statusMessage = "Load failed: ${e.message}"
        }
    }

    fun saveToFile(file: File) {
        try {
            file.writeText(WorkflowJson.encodeWorkflow(exportLiteGraphWorkflow()))
            currentWorkflowName = file.name
            statusMessage = "Saved ${file.name}"
        } catch (e: Exception) {
            lastError = "Save failed: ${e.message}"
        }
    }

    fun buildPromptGraph(): PromptGraph {
        val wf = exportLiteGraphWorkflow()
        return WorkflowJson.toPromptGraph(
            workflow = wf,
            virtualOmitTypes = frontendExtensions.virtualOmitTypes(),
            virtualPassthroughTypes = frontendExtensions.virtualPassthroughTypes(),
        ) { classType ->
            schemas[classType]?.widgetInputs()?.map { wDef ->
                WorkflowJson.WidgetSpecInfo(
                    name = wDef.name,
                    required = wDef.required,
                    controlAfterGenerate = wDef.controlAfterGenerate,
                    defaultJson = wDef.defaultValue ?: wDef.comboOptions.firstOrNull()?.let(::JsonPrimitive),
                )
            }
        }
    }

    fun queuePrompt() {
        scope.launch {
            if (settings.autoSaveOnQueue && currentWorkflowName != "untitled.json") {
                val jsonText = WorkflowJson.encodeWorkflow(exportLiteGraphWorkflow())
                client.saveWorkflowJson(currentWorkflowName, jsonText)
            }
            repeat(batchCount.coerceIn(1, 32)) {
                val prompt = buildPromptGraph()
                val wfEl = WorkflowJson.json.encodeToJsonElement(exportLiteGraphWorkflow())
                val res = client.queuePrompt(prompt, wfEl)
                res.onSuccess { pid ->
                    statusMessage = "Queued prompt ${pid.take(8)}"
                    applyControlAfterGenerate()
                }.onFailure { err ->
                    lastError = err.message
                    statusMessage = "Queue error: ${err.message}"
                }
            }
        }
    }

    private fun applyControlAfterGenerate() {
        for (n in nodes) {
            for (w in n.widgets) {
                if (!w.controlAfterGenerate) continue
                val cur = w.value.toLongOrNull() ?: 0L
                w.value = when (w.controlMode) {
                    "increment" -> (cur + 1L).toString()
                    "decrement" -> max(0L, cur - 1L).toString()
                    "randomize" -> Random.nextLong(1L, 999_999_999_999L).toString()
                    else -> w.value
                }
            }
        }
    }

    // ---- Ready-to-Run Workflow Templates (SDXL v-pred, Anima, KTS Custom Node) ----

    fun loadSdxlTemplate(includeColorGradeKts: Boolean = false) {
        subgraphStack.clear(); activeSubgraphId = null; subgraphs.clear()
        nodes.clear(); links.clear(); groups.clear(); selectedNodeIds.clear()
        nextNodeId = 1; nextLinkId = 1
        currentWorkflowName = if (includeColorGradeKts) "sdxl_kts.json" else "sdxl_vpred.json"

        val ckpts = schemas["CheckpointLoaderSimple"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val preferredCkpt = ckpts.firstOrNull { it.contains("NoobAI", true) }
            ?: ckpts.firstOrNull { it.contains("rouwei", true) }
            ?: ckpts.firstOrNull() ?: "NoobAI-XL-Vpred-v1.0.safetensors"

        val ckpt = addNode("CheckpointLoaderSimple", 40f, 180f, mapOf("ckpt_name" to preferredCkpt))
        val pos = addNode("CLIPTextEncode", 430f, 80f, mapOf("text" to "masterpiece, best quality, anime girl with silver hair in a sun-drenched flower meadow, clear blue sky, volumetric lighting"))
        pos.title = "CLIP Text Encode (Positive)"
        pos.color = "#233B28"
        val neg = addNode("CLIPTextEncode", 430f, 320f, mapOf("text" to "worst quality, lowres, blurry, bad anatomy, watermark"))
        neg.title = "CLIP Text Encode (Negative)"
        neg.color = "#3B2323"
        val latent = addNode("EmptyLatentImage", 430f, 560f, mapOf("width" to "1024", "height" to "1024", "batch_size" to "1"))
        val sampler = addNode(
            "KSampler", 830f, 160f,
            mapOf("seed" to "123456789", "steps" to "20", "cfg" to "5.5", "sampler_name" to "euler", "scheduler" to "normal", "denoise" to "1.0"),
        )
        val decode = addNode("VAEDecode", 1160f, 180f)

        connect(ckpt.id, 0, sampler.id, 0)
        connect(ckpt.id, 1, pos.id, 0)
        connect(ckpt.id, 1, neg.id, 0)
        connect(pos.id, 0, sampler.id, 1)
        connect(neg.id, 0, sampler.id, 2)
        connect(latent.id, 0, sampler.id, 3)
        connect(sampler.id, 0, decode.id, 0)
        connect(ckpt.id, 2, decode.id, 1)

        if (includeColorGradeKts && "KomfyColorGrade" in schemas) {
            val grade = addNode("KomfyColorGrade", 1480f, 180f, mapOf("brightness" to "1.05", "contrast" to "1.1", "gamma" to "1.0"))
            val save = addNode("SaveImage", 1800f, 160f, mapOf("filename_prefix" to "KomfyUI_SDXL_KTS"))
            connect(decode.id, 0, grade.id, 0)
            connect(grade.id, 0, save.id, 0)
        } else {
            val save = addNode("SaveImage", 1480f, 160f, mapOf("filename_prefix" to "KomfyUI_SDXL"))
            connect(decode.id, 0, save.id, 0)
        }
        statusMessage = "Loaded SDXL v-pred template"
    }

    fun loadAnimaTemplate() {
        subgraphStack.clear(); activeSubgraphId = null; subgraphs.clear()
        nodes.clear(); links.clear(); groups.clear(); selectedNodeIds.clear()
        nextNodeId = 1; nextLinkId = 1
        currentWorkflowName = "anima.json"

        val unets = schemas["UNETLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val clips = schemas["CLIPLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val vaes = schemas["VAELoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()

        val animaUnet = unets.firstOrNull { it.equals("anima-base-v1.0.safetensors", true) }
            ?: unets.firstOrNull { it.contains("anima", true) } ?: "anima-base-v1.0.safetensors"
        val qwenClip = clips.firstOrNull { it.contains("qwen_3_06b", true) }
            ?: clips.firstOrNull() ?: "qwen_3_06b_base.safetensors"
        val wanVae = vaes.firstOrNull { it.equals("wan_2.1_vae.safetensors", true) }
            ?: vaes.firstOrNull { it.contains("wan_2.1", true) } ?: "wan_2.1_vae.safetensors"

        val unet = addNode("UNETLoader", 30f, 60f, mapOf("unet_name" to animaUnet, "weight_dtype" to "default"))
        val shift = addNode("ModelSamplingAuraFlow", 410f, 60f, mapOf("shift" to "3.0"))
        val clip = addNode("CLIPLoader", 30f, 250f, mapOf("clip_name" to qwenClip, "type" to "anima", "device" to "default"))
        val vae = addNode("VAELoader", 30f, 470f, mapOf("vae_name" to wanVae))

        val pos = addNode(
            "CLIPTextEncode", 410f, 220f,
            mapOf("text" to "masterpiece, best quality, anime girl with fox ears sitting beside a crackling campfire under a starry milky way night sky, warm rim lighting"),
        )
        pos.title = "CLIP Text Encode (Positive)"
        pos.color = "#233B28"
        val neg = addNode("CLIPTextEncode", 410f, 450f, mapOf("text" to "worst quality, lowres, blurry, ugly, deformed"))
        neg.title = "CLIP Text Encode (Negative)"
        neg.color = "#3B2323"

        val latent = addNode("EmptyLatentImage", 410f, 670f, mapOf("width" to "1024", "height" to "1024", "batch_size" to "1"))
        val sampler = addNode(
            "KSampler", 820f, 180f,
            mapOf("seed" to "424242", "steps" to "20", "cfg" to "4.0", "sampler_name" to "euler", "scheduler" to "simple", "denoise" to "1.0"),
        )
        val decode = addNode("VAEDecode", 1180f, 220f)
        val save = addNode("SaveImage", 1500f, 190f, mapOf("filename_prefix" to "KomfyUI_Anima"))

        connect(unet.id, 0, shift.id, 0)
        connect(shift.id, 0, sampler.id, 0)
        connect(clip.id, 0, pos.id, 0)
        connect(clip.id, 0, neg.id, 0)
        connect(pos.id, 0, sampler.id, 1)
        connect(neg.id, 0, sampler.id, 2)
        connect(latent.id, 0, sampler.id, 3)
        connect(sampler.id, 0, decode.id, 0)
        connect(vae.id, 0, decode.id, 1)
        connect(decode.id, 0, save.id, 0)

        statusMessage = "Loaded Anima (Qwen3 + MiniTrainDiT + Wan 2.1 VAE) template"
    }

    fun loadMossImageTemplate() {
        subgraphStack.clear(); activeSubgraphId = null; subgraphs.clear()
        nodes.clear(); links.clear(); groups.clear(); selectedNodeIds.clear()
        nextNodeId = 1; nextLinkId = 1
        currentWorkflowName = "moss_image.json"

        val unets = schemas["UNETLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val clips = schemas["CLIPLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val vaes = schemas["VAELoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()

        val mossUnet = unets.firstOrNull { it.contains("moss_image", true) } ?: "moss_image_sft_int8_convrot.safetensors"
        val qwen35 = clips.firstOrNull { it.contains("qwen3.5_9b", true) } ?: "qwen3.5_9b_int8_convrot.safetensors"
        val flux2Vae = vaes.firstOrNull { it.contains("flux2-vae", true) } ?: "flux2-vae.safetensors"

        val unet = addNode("UNETLoader", 30f, 60f, mapOf("unet_name" to mossUnet, "weight_dtype" to "default"))
        val shift = addNode("ModelSamplingAuraFlow", 410f, 60f, mapOf("shift" to "5.0"))
        val clip = addNode("CLIPLoader", 30f, 250f, mapOf("clip_name" to qwen35, "type" to "moss_image", "device" to "default"))
        val vae = addNode("VAELoader", 30f, 470f, mapOf("vae_name" to flux2Vae))

        val pos = addNode(
            "CLIPTextEncode", 410f, 220f,
            mapOf("text" to "A cinematic photograph of a cozy futuristic rain-soaked Tokyo alleyway at night, glowing neon signs reflecting in puddles, warm ramen shop lantern light, crisp 8k detail"),
        )
        pos.title = "CLIP Text Encode (Positive)"
        pos.color = "#233B28"
        val neg = addNode("CLIPTextEncode", 410f, 450f, mapOf("text" to ""))
        neg.title = "CLIP Text Encode (Negative)"
        neg.color = "#3B2323"

        val latent = addNode("EmptyLatentImage", 410f, 670f, mapOf("width" to "1024", "height" to "1024", "batch_size" to "1"))
        val sampler = addNode(
            "KSampler", 820f, 180f,
            mapOf("seed" to "777777", "steps" to "20", "cfg" to "4.0", "sampler_name" to "euler", "scheduler" to "simple", "denoise" to "1.0"),
        )
        val decode = addNode("VAEDecode", 1180f, 220f)
        val save = addNode("SaveImage", 1500f, 190f, mapOf("filename_prefix" to "KomfyUI_MOSS"))

        connect(unet.id, 0, shift.id, 0)
        connect(shift.id, 0, sampler.id, 0)
        connect(clip.id, 0, pos.id, 0)
        connect(clip.id, 0, neg.id, 0)
        connect(pos.id, 0, sampler.id, 1)
        connect(neg.id, 0, sampler.id, 2)
        connect(latent.id, 0, sampler.id, 3)
        connect(sampler.id, 0, decode.id, 0)
        connect(vae.id, 0, decode.id, 1)
        connect(decode.id, 0, save.id, 0)

        statusMessage = "Loaded MOSS-Image (INT8-ConvRot + Qwen3.5-9B + Flux 2 VAE) template"
    }

    fun loadMossBboxTemplate() {
        subgraphStack.clear(); activeSubgraphId = null; subgraphs.clear()
        nodes.clear(); links.clear(); groups.clear(); selectedNodeIds.clear()
        nextNodeId = 1; nextLinkId = 1
        currentWorkflowName = "moss_image_bboxes.json"

        val unets = schemas["UNETLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val clips = schemas["CLIPLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val vaes = schemas["VAELoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()

        val mossUnet = unets.firstOrNull { it.contains("moss_image", true) } ?: "moss_image_sft_int8_convrot.safetensors"
        val qwen35 = clips.firstOrNull { it.contains("qwen3.5_9b", true) } ?: "qwen3.5_9b_int8_convrot.safetensors"
        val flux2Vae = vaes.firstOrNull { it.contains("flux2-vae", true) } ?: "flux2-vae.safetensors"

        val sampleBoxes = BboxDataCodec.serialize(
            UiBboxEditorData(
                summary = "A vivid anime illustration of a cozy sunlit cafe window seat with a cat and a glowing neon sign",
                boxes = listOf(
                    UiBoxRegion(
                        x = 0.08f, y = 0.14f, w = 0.42f, h = 0.72f,
                        type = "obj", label = "character",
                        desc = "silver-haired girl sitting by the window holding a warm latte cup",
                        palette = listOf("#ff6b6b"), outlineColor = "#ff6b6b",
                    ),
                    UiBoxRegion(
                        x = 0.56f, y = 0.48f, w = 0.34f, h = 0.38f,
                        type = "obj", label = "object",
                        desc = "sleepy orange tabby cat curled up on a wooden table",
                        palette = listOf("#ff9f43"), outlineColor = "#ff9f43",
                    ),
                    UiBoxRegion(
                        x = 0.58f, y = 0.10f, w = 0.32f, h = 0.18f,
                        type = "text", label = "text",
                        desc = "glowing warm neon cafe sign", text = "KOMFY",
                        palette = listOf("#4ecdc4"), outlineColor = "#4ecdc4",
                    ),
                ),
            )
        )

        val unet = addNode("UNETLoader", 20f, 40f, mapOf("unet_name" to mossUnet, "weight_dtype" to "default"))
        val shift = addNode("ModelSamplingAuraFlow", 20f, 180f, mapOf("shift" to "5.0"))
        val clip = addNode("CLIPLoader", 20f, 300f, mapOf("clip_name" to qwen35, "type" to "moss_image", "device" to "default"))
        val vae = addNode("VAELoader", 20f, 460f, mapOf("vae_name" to flux2Vae))

        val bbox = addNode(
            "UC_CreateBoundingBoxes", 390f, 40f,
            mapOf("width" to "1024", "height" to "1024", "input_coord_space" to "gemini_0_to_1000", "box_data" to sampleBoxes),
        )
        val pos = addNode("CLIPTextEncode", 1010f, 120f, mapOf("text" to ""))
        pos.title = "CLIP Text Encode (MOSS Layout)"
        pos.color = "#233B28"
        val textSlotIdx = convertWidgetToInput(pos.id, "text") ?: 1

        val neg = addNode("CLIPTextEncode", 1010f, 290f, mapOf("text" to ""))
        neg.title = "CLIP Text Encode (Negative)"
        neg.color = "#3B2323"

        val latent = addNode("EmptyLatentImage", 1010f, 510f, mapOf("width" to "1024", "height" to "1024", "batch_size" to "1"))
        val sampler = addNode(
            "KSampler", 1390f, 120f,
            mapOf("seed" to "424242", "steps" to "20", "cfg" to "3.5", "sampler_name" to "er_sde", "scheduler" to "simple", "denoise" to "1.0"),
        )
        val decode = addNode("VAEDecode", 1740f, 150f)
        val save = addNode("SaveImage", 2020f, 120f, mapOf("filename_prefix" to "KomfyUI_MOSS_BBox"))

        connect(unet.id, 0, shift.id, 0)
        connect(shift.id, 0, sampler.id, 0)
        connect(clip.id, 0, pos.id, 0)
        connect(bbox.id, 3, pos.id, textSlotIdx) // moss_prompt -> CLIPTextEncode.text
        connect(clip.id, 0, neg.id, 0)
        connect(pos.id, 0, sampler.id, 1)
        connect(neg.id, 0, sampler.id, 2)
        connect(latent.id, 0, sampler.id, 3)
        connect(sampler.id, 0, decode.id, 0)
        connect(vae.id, 0, decode.id, 1)
        connect(decode.id, 0, save.id, 0)

        statusMessage = "Loaded MOSS-Image + Bounding Box Editor (Silveroxides) template"
    }

    fun loadKrea2Template() {
        subgraphStack.clear(); activeSubgraphId = null; subgraphs.clear()
        nodes.clear(); links.clear(); groups.clear(); selectedNodeIds.clear()
        nextNodeId = 1; nextLinkId = 1
        currentWorkflowName = "krea2.json"

        val unets = schemas["UNETLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val clips = schemas["CLIPLoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()
        val vaes = schemas["VAELoader"]?.widgetInputs()?.firstOrNull()?.comboOptions ?: emptyList()

        val kreaUnet = unets.firstOrNull { it.contains("turbo-int8-convrot", true) }
            ?: unets.firstOrNull { it.contains("kroma", true) || it.contains("krea", true) }
            ?: "turbo-int8-convrot-simple.safetensors"
        val qwen3vl = clips.firstOrNull { it.contains("qwen3vl_4b", true) }
            ?: "qwen3vl_4b_int8_convrot.safetensors"
        val kreaVae = vaes.firstOrNull { it.contains("krea_2", true) }
            ?: vaes.firstOrNull { it.contains("wan_2.1_vae", true) }
            ?: "texture_fix_vae_for_qwen_image_1_and_krea_2_bf16.safetensors"

        val unet = addNode("UNETLoader", 30f, 50f, mapOf("unet_name" to kreaUnet, "weight_dtype" to "default"))
        val clip = addNode("CLIPLoader", 30f, 200f, mapOf("clip_name" to qwen3vl, "type" to "krea2", "device" to "default"))
        val vae = addNode("VAELoader", 30f, 380f, mapOf("vae_name" to kreaVae))

        val prompt = addNode(
            "CLIPTextEncode", 410f, 170f,
            mapOf("text" to "A photorealistic studio close-up of six clear glass jars filled with glossy paint in purple, green, blue, yellow, orange, and red lined up on a warm wooden desk in front of a chalkboard reading \"KREA 2 IN KOMFYUI\"."),
        )
        prompt.title = "CLIP Text Encode (Krea 2 Prompt)"
        prompt.color = "#233B28"

        val guider = addNode("BasicGuider", 800f, 70f)
        val noise = addNode("RandomNoise", 410f, 390f, mapOf("noise_seed" to "42"))
        val samplerSel = addNode("KSamplerSelect", 410f, 520f, mapOf("sampler_name" to "er_sde"))
        val sched = addNode("BasicScheduler", 410f, 640f, mapOf("scheduler" to "simple", "steps" to "10", "denoise" to "1.0"))
        val latent = addNode("EmptyLatentImage", 800f, 480f, mapOf("width" to "1024", "height" to "1024", "batch_size" to "1"))

        val advSampler = addNode("SamplerCustomAdvanced", 1120f, 180f)
        val decode = addNode("VAEDecode", 1450f, 200f)
        val save = addNode("SaveImage", 1740f, 170f, mapOf("filename_prefix" to "KomfyUI_Krea2"))

        connect(unet.id, 0, guider.id, 0)
        connect(prompt.id, 0, guider.id, 1)
        connect(clip.id, 0, prompt.id, 0)
        connect(unet.id, 0, sched.id, 0)

        connect(noise.id, 0, advSampler.id, 0)
        connect(guider.id, 0, advSampler.id, 1)
        connect(samplerSel.id, 0, advSampler.id, 2)
        connect(sched.id, 0, advSampler.id, 3)
        connect(latent.id, 0, advSampler.id, 4)

        connect(advSampler.id, 0, decode.id, 0)
        connect(vae.id, 0, decode.id, 1)
        connect(decode.id, 0, save.id, 0)

        statusMessage = "Loaded Krea 2 (SingleStreamDiT INT8-ConvRot + Qwen3-VL-4B + Wan 2.1 VAE) template"
    }
}
