package ai.quirkyui.ui.ext

import ai.quirkyui.core.LiteGraphWorkflow
import ai.quirkyui.core.PromptGraph
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.UiNode
import ai.quirkyui.ui.state.UiWidget
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.TextUnit
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import java.io.File

/**
 * Input or output slot declaration for a virtual (frontend-only) node.
 */
data class FrontendSlotSpec(
    val name: String,
    val type: String = "*",
)

/**
 * Widget declaration for a virtual (frontend-only) node.
 */
data class FrontendWidgetSpec(
    val name: String,
    val type: String = "STRING", // INT, FLOAT, STRING, BOOLEAN, COMBO
    val defaultValue: String = "",
    val options: List<String> = emptyList(),
    val min: Double? = null,
    val max: Double? = null,
    val step: Double? = null,
    val multiline: Boolean = false,
)

/**
 * How a virtual (frontend-only) node behaves when compiling the graph to an executable API prompt.
 */
enum class VirtualNodeCompileBehavior {
    /** Omitted from the executable prompt (e.g. Note, MarkdownNote, Fast Groups Bypasser). */
    OMIT,
    /** Transparently passes upstream links through to downstream nodes (e.g. Reroute). */
    PASSTHROUGH,
}

/**
 * Declarative specification for a frontend-only (virtual) node that exists solely in the graph UI
 * and does not require a backend `/object_info` definition.
 */
data class FrontendNodeSpec(
    val classType: String,
    val displayName: String = classType,
    val category: String = "utils",
    val description: String = "",
    val inputs: List<FrontendSlotSpec> = emptyList(),
    val outputs: List<FrontendSlotSpec> = emptyList(),
    val widgets: List<FrontendWidgetSpec> = emptyList(),
    val defaultWidth: Float = 240f,
    val minWidth: Float = 180f,
    val defaultColor: String? = null,
    val defaultBgColor: String? = null,
    val defaultProperties: Map<String, JsonElement> = emptyMap(),
    val addToCanvasContextMenu: Boolean = false,
    val contextMenuLabel: String? = null,
    val compileBehavior: VirtualNodeCompileBehavior = VirtualNodeCompileBehavior.OMIT,
)

/**
 * Idiomatic Kotlin DSL builder for declaring frontend-only virtual nodes (mirroring backend `quirkyNode`).
 */
class FrontendNodeBuilder(private val classType: String) {
    var displayName: String = classType
    var category: String = "utils"
    var description: String = ""
    var defaultWidth: Float = 240f
    var minWidth: Float = 180f
    var defaultColor: String? = null
    var defaultBgColor: String? = null
    var addToCanvasContextMenu: Boolean = false
    var contextMenuLabel: String? = null
    var compileBehavior: VirtualNodeCompileBehavior = VirtualNodeCompileBehavior.OMIT

    private val inputs = mutableListOf<FrontendSlotSpec>()
    private val outputs = mutableListOf<FrontendSlotSpec>()
    private val widgets = mutableListOf<FrontendWidgetSpec>()
    private val defaultProperties = LinkedHashMap<String, JsonElement>()

    fun input(name: String, type: String = "*") {
        inputs.add(FrontendSlotSpec(name, type))
    }

    fun output(name: String, type: String = "*") {
        outputs.add(FrontendSlotSpec(name, type))
    }

    fun stringWidget(name: String, default: String = "", multiline: Boolean = false) {
        widgets.add(FrontendWidgetSpec(name = name, type = "STRING", defaultValue = default, multiline = multiline))
    }

    fun boolWidget(name: String, default: Boolean = false) {
        widgets.add(FrontendWidgetSpec(name = name, type = "BOOLEAN", defaultValue = default.toString()))
    }

    fun intWidget(name: String, default: Long = 0L, min: Long? = null, max: Long? = null, step: Long = 1L) {
        widgets.add(
            FrontendWidgetSpec(
                name = name,
                type = "INT",
                defaultValue = default.toString(),
                min = min?.toDouble(),
                max = max?.toDouble(),
                step = step.toDouble(),
            )
        )
    }

    fun floatWidget(name: String, default: Double = 0.0, min: Double? = null, max: Double? = null, step: Double = 0.01) {
        widgets.add(
            FrontendWidgetSpec(
                name = name,
                type = "FLOAT",
                defaultValue = default.toString(),
                min = min,
                max = max,
                step = step,
            )
        )
    }

    fun comboWidget(name: String, options: List<String>, default: String = options.firstOrNull().orEmpty()) {
        widgets.add(FrontendWidgetSpec(name = name, type = "COMBO", defaultValue = default, options = options))
    }

    fun property(key: String, value: JsonElement) {
        defaultProperties[key] = value
    }

    fun build(): FrontendNodeSpec = FrontendNodeSpec(
        classType = classType,
        displayName = displayName,
        category = category,
        description = description,
        inputs = inputs.toList(),
        outputs = outputs.toList(),
        widgets = widgets.toList(),
        defaultWidth = defaultWidth,
        minWidth = minWidth,
        defaultColor = defaultColor,
        defaultBgColor = defaultBgColor,
        defaultProperties = defaultProperties.toMap(),
        addToCanvasContextMenu = addToCanvasContextMenu,
        contextMenuLabel = contextMenuLabel,
        compileBehavior = compileBehavior,
    )
}

fun frontendNode(classType: String, configure: FrontendNodeBuilder.() -> Unit): FrontendNodeSpec =
    FrontendNodeBuilder(classType).apply(configure).build()

/**
 * Custom right-click context menu action contributed by a [NodeUiRenderer].
 */
data class NodeContextAction(
    val label: String,
    val color: Color? = null,
    val onClick: () -> Unit,
)

/**
 * Render context passed to [NodeUiRenderer.RenderBody], with zoom-scaled world-unit helpers.
 */
data class NodeRenderContext(
    val node: UiNode,
    val state: GraphEditorState,
    val zoom: Float,
    val density: Density,
    val extraMultilineHeight: Float,
) {
    /** Converts world-space units into zoom-scaled [Dp] matching the LiteGraph canvas. */
    fun Float.wDp(): Dp = with(density) { this@wDp.toDp() }

    /** Converts world-space units into zoom-scaled [TextUnit] matching the LiteGraph canvas. */
    fun Float.wSp(): TextUnit = with(density) { this@wSp.toSp() }
}

/**
 * Payload passed to [NodeUiRenderer.onFilesDropped] when OS files are dropped onto a node.
 */
data class NodeFileDropContext(
    val node: UiNode,
    val state: GraphEditorState,
    val files: List<File>,
    val worldPos: Offset,
)

/**
 * Payload passed to [NodeUiRenderer.onImageBytesDropped] when raw image bytes (e.g. from browser) are dropped onto a node.
 */
data class NodeImageBytesDropContext(
    val node: UiNode,
    val state: GraphEditorState,
    val filename: String,
    val bytes: ByteArray,
    val worldPos: Offset,
)

/**
 * Custom Compose frontend UI and lifecycle hook handler for one or more node `classType`s.
 * Works identically for both backend-registered nodes and frontend-only [FrontendNodeSpec] virtual nodes.
 */
interface NodeUiRenderer {
    /** Exact `classType` names handled by this renderer. */
    val nodeTypes: Set<String>

    /** Optional legacy/alias `classType` names to hide from Add Node / Node Library search lists. */
    val hiddenFromSearchTypes: Set<String> get() = emptySet()

    /** Custom initial node width in world units (null = default sizing heuristic). */
    fun defaultWidth(classType: String): Float? = null

    /** Minimum allowed resize width in world units (null = default 180f). */
    fun minWidth(node: UiNode): Float? = null

    /** Minimum enforced width when deserializing a workflow node (null = default 120f). */
    fun minLoadedWidth(classType: String): Float? = null

    /** Widget names hidden from the standard inline widget list and widget-to-input conversion menu. */
    fun hiddenWidgetNames(node: UiNode): Set<String> = emptySet()

    /** Return true to suppress the default image thumbnail preview below the node body. */
    fun suppressesDefaultPreview(node: UiNode): Boolean = false

    /** Additional world-space height needed by [RenderBody] beyond standard slots and visible widgets. */
    fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float = 0f

    /** Custom interactive Compose UI rendered inside the node card below standard visible widgets. */
    @Composable
    fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {}

    /** Whether [RenderSearchPreview] renders custom content in the Add Node hover preview card. */
    val hasSearchPreview: Boolean get() = false

    /** Optional mini preview rendered inside the Add Node popup hover card. */
    @Composable
    fun RenderSearchPreview(classType: String, modifier: Modifier) {}

    /** Invoked right after a node is spawned or loaded from a workflow. */
    fun onNodeCreated(node: UiNode, state: GraphEditorState) {}

    /** Invoked whenever links connected to [node] are added or removed (e.g. type propagation, dynamic slots). */
    fun onLinksChanged(node: UiNode, state: GraphEditorState) {}

    /** Invoked when the server broadcasts an `executed` event for [node] containing a `ui` JSON payload. */
    fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {}

    /** Optional right-click context menu items appended for [node]. */
    fun contextMenuActions(node: UiNode, state: GraphEditorState): List<NodeContextAction> = emptyList()

    /** Optional hover banner text while dragging external OS files over [node]. Return null if not accepted. */
    fun fileDropHint(node: UiNode, state: GraphEditorState): String? = null

    /** Handle OS files dropped onto [node]. Return true if consumed. */
    fun onFilesDropped(ctx: NodeFileDropContext): Boolean = false

    /** Handle raw dropped image bytes onto [node]. Return true if consumed. */
    fun onImageBytesDropped(ctx: NodeImageBytesDropContext): Boolean = false
}

/**
 * Custom left-sidebar tab contributed by a [QuirkyUiExtension] (ComfyUI `registerSidebarTab` parity).
 */
data class CustomSidebarTabSpec(
    val id: String,
    val tooltip: String,
    val icon: ImageVector,
    val title: String = tooltip,
    val content: @Composable (state: GraphEditorState, viewportSize: IntSize) -> Unit,
)

/**
 * Custom toolbar/action button contributed by a [QuirkyUiExtension].
 */
data class CustomToolbarAction(
    val id: String,
    val label: String,
    val tooltip: String = label,
    val onClick: (state: GraphEditorState) -> Unit,
)

/**
 * Plugin-contributed setting rendered inside QuirkyUI's Settings drawer (ComfyUI `settings` extension parity).
 */
data class PluginSettingSpec(
    val id: String,
    val category: String = "Extensions",
    val label: String,
    val description: String = "",
    val type: String = "BOOLEAN", // BOOLEAN, STRING, INT, FLOAT, COMBO
    val defaultValue: String = "false",
    val options: List<String> = emptyList(),
    val onChanged: ((value: String, state: GraphEditorState) -> Unit)? = null,
)

/**
 * Global keyboard shortcut contributed by a [QuirkyUiExtension] (ComfyUI `commands`/`keybindings` parity).
 */
data class PluginHotkeySpec(
    val id: String,
    val key: Key,
    val ctrl: Boolean = false,
    val shift: Boolean = false,
    val alt: Boolean = false,
    val description: String = "",
    val handler: (state: GraphEditorState) -> Boolean,
)

/**
 * Reusable cross-node custom widget renderer (ComfyUI `addCustomWidget` parity).
 * Unlike [NodeUiRenderer], this can intercept specific widget types/names across *any* node class.
 */
interface CustomWidgetRenderer {
    val id: String
    fun matches(node: UiNode, widget: UiWidget): Boolean
    fun extraHeight(node: UiNode, widget: UiWidget): Float = 0f
    @Composable
    fun RenderWidget(node: UiNode, widget: UiWidget, ctx: NodeRenderContext, modifier: Modifier)
}

/**
 * SPI interface for QuirkyUI frontend extensions (native Compose equivalent of ComfyUI `app.registerExtension`).
 *
 * Custom node plugins packaged as JARs inside `custom_nodes/` can expose a frontend extension alongside
 * their backend `QuirkyPlugin` by registering the class name in:
 * `META-INF/services/ai.quirkyui.ui.ext.QuirkyUiExtension`
 */
interface QuirkyUiExtension {
    val id: String
    val name: String get() = id
    fun frontendNodes(): List<FrontendNodeSpec> = emptyList()
    fun nodeRenderers(): List<NodeUiRenderer> = emptyList()
    fun sidebarTabs(): List<CustomSidebarTabSpec> = emptyList()
    fun toolbarActions(): List<CustomToolbarAction> = emptyList()
    fun settings(): List<PluginSettingSpec> = emptyList()
    fun hotkeys(): List<PluginHotkeySpec> = emptyList()
    fun customWidgets(): List<CustomWidgetRenderer> = emptyList()
    fun onLoad(registry: FrontendExtensionRegistry) {}
    fun onUnload() {}

    // ---- Graph & Server Lifecycle Hooks (ComfyUI WebExtension parity) ----
    fun beforeConfigureGraph(workflow: LiteGraphWorkflow, state: GraphEditorState): LiteGraphWorkflow = workflow
    fun afterConfigureGraph(state: GraphEditorState) {}
    fun beforeQueuePrompt(prompt: PromptGraph, state: GraphEditorState): PromptGraph = prompt
    fun onNodeRemoved(node: UiNode, state: GraphEditorState) {}
    fun onWidgetChanged(node: UiNode, widget: UiWidget, oldValue: String, newValue: String, state: GraphEditorState) {}
    fun onCustomWsEvent(type: String, data: JsonObject, state: GraphEditorState) {}
}
