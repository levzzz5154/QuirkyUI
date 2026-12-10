package ai.quirkyui.ui.ext

import ai.quirkyui.ui.client.ImageRef
import ai.quirkyui.ui.components.BBOX_NODE_TYPES
import ai.quirkyui.ui.components.BboxDataCodec
import ai.quirkyui.ui.components.BoundingBoxEditorWidget
import ai.quirkyui.ui.components.computeBboxEditorWorldHeight
import ai.quirkyui.ui.components.resolveBboxCanvasDims
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.UiNode
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import kotlinx.serialization.json.*

/**
 * Built-in core frontend extensions registered automatically via the public [QuirkyUiExtension] API:
 * - [CoreFrontendNodesExtension]: `Reroute` (with live type propagation), `Note`, and `MarkdownNote`
 * - [BoundingBoxUiExtension]: interactive Skia Bounding Box Editor for `UC_CreateBoundingBoxes`
 */
object BuiltinFrontendExtensions {
    fun all(): List<QuirkyUiExtension> = listOf(
        CoreFrontendNodesExtension(),
        BoundingBoxUiExtension(),
    )
}

/**
 * Core LiteGraph virtual nodes (`Reroute`, `Note`, `MarkdownNote`) implemented purely on top of [QuirkyUiExtension].
 */
class CoreFrontendNodesExtension : QuirkyUiExtension {
    override val id: String = "quirky.core.frontend_nodes"
    override val name: String = "Core Frontend Nodes"

    override fun frontendNodes(): List<FrontendNodeSpec> = listOf(
        frontendNode("Reroute") {
            displayName = "Reroute"
            category = "utils"
            description = "Passes any wire cleanly through a routing waypoint with automatic slot type inference."
            input("", "*")
            output("", "*")
            defaultWidth = 90f
            minWidth = 70f
            addToCanvasContextMenu = true
            contextMenuLabel = "Add Reroute"
            compileBehavior = VirtualNodeCompileBehavior.PASSTHROUGH
        },
        frontendNode("Note") {
            displayName = "Note"
            category = "utils"
            description = "Sticky note annotation on the workflow canvas (ignored during execution)."
            stringWidget("text", default = "Note...", multiline = true)
            defaultWidth = 340f
            minWidth = 180f
            defaultColor = "#433820"
            defaultBgColor = "#2B2518"
            addToCanvasContextMenu = true
            contextMenuLabel = "Add Note"
            compileBehavior = VirtualNodeCompileBehavior.OMIT
        },
        frontendNode("MarkdownNote") {
            displayName = "Markdown Note"
            category = "utils"
            description = "Formatted workflow documentation note (ignored during execution)."
            stringWidget("text", default = "# Workflow Notes\nDescribe steps or tips here...", multiline = true)
            defaultWidth = 360f
            minWidth = 200f
            defaultColor = "#25364A"
            defaultBgColor = "#1B2430"
            compileBehavior = VirtualNodeCompileBehavior.OMIT
        },
    )

    override fun nodeRenderers(): List<NodeUiRenderer> = listOf(
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = setOf("Reroute")
            override fun defaultWidth(classType: String): Float = 90f
            override fun minWidth(node: UiNode): Float = 70f

            override fun onLinksChanged(node: UiNode, state: GraphEditorState) {
                // Propagate concrete wire type from incoming (or outgoing) link onto Reroute's slots
                val inSlot = node.inputs.firstOrNull() ?: return
                val outSlot = node.outputs.firstOrNull() ?: return
                val incomingType = inSlot.linkId?.let { lid ->
                    state.links.firstOrNull { it.id == lid }?.type
                }?.takeIf { it != "*" && !it.equals("ANY", ignoreCase = true) }
                val outgoingType = state.links.firstOrNull { it.originId == node.id && it.originSlot == 0 }?.type
                    ?.takeIf { it != "*" && !it.equals("ANY", ignoreCase = true) }
                val resolved = incomingType ?: outgoingType ?: "*"
                inSlot.type = resolved
                outSlot.type = resolved
            }
        },
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = setOf("PreviewAny", "ShowText|pysssss")
            override fun defaultWidth(classType: String): Float = 280f
            override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float = 76f

            override fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {
                val arr = uiPayload["text"] as? JsonArray ?: return
                val joined = arr.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }.joinToString("\n")
                node.extState["previewAny.text"] = joined
                node.height = maxOf(node.height, state.computeNodeMinHeight(node))
            }

            @Composable
            override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
                val text = (ctx.node.extState["previewAny.text"] as? String)
                    ?: "(run workflow to preview output)"
                Box(
                    modifier = modifier
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                        .heightIn(min = 64.dp, max = 160.dp)
                        .clip(RoundedCornerShape(5.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                        .padding(7.dp),
                ) {
                    Text(
                        text = text,
                        color = if (ctx.node.extState["previewAny.text"] != null) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                        fontSize = 11.sp,
                        lineHeight = 14.sp,
                    )
                }
            }
        },
    )
}

/**
 * Frontend UI extension for Silveroxides' `UC_CreateBoundingBoxes` / `CreateBoundingBoxesNodes1` / `CreateBoundingBoxes`.
 * Demonstrates custom Compose body rendering, hidden JSON widget, search popup preview, backend `ui` payload sync,
 * and drag-and-drop OS image handling through the public [QuirkyUiExtension] API.
 */
class BoundingBoxUiExtension : QuirkyUiExtension {
    override val id: String = "quirky.builtin.bbox_editor"
    override val name: String = "Bounding Box Editor UI"

    override fun nodeRenderers(): List<NodeUiRenderer> = listOf(
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = BBOX_NODE_TYPES
            override val hiddenFromSearchTypes: Set<String> = setOf("CreateBoundingBoxesNodes1")
            override val hasSearchPreview: Boolean = true

            override fun defaultWidth(classType: String): Float = 560f
            override fun minWidth(node: UiNode): Float = 360f
            override fun minLoadedWidth(classType: String): Float = 560f

            override fun hiddenWidgetNames(node: UiNode): Set<String> = setOf("box_data")

            override fun suppressesDefaultPreview(node: UiNode): Boolean = true

            override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float {
                val (cw, ch) = resolveBboxCanvasDims(node, state)
                val boxCount = BboxDataCodec.parse(node.widgets.firstOrNull { it.name == "box_data" }?.value, cw, ch).boxes.size
                return computeBboxEditorWorldHeight(node.width, boxCount)
            }

            @Composable
            override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
                BoundingBoxEditorWidget(
                    node = ctx.node,
                    state = ctx.state,
                    density = ctx.density,
                    modifier = modifier,
                )
            }

            @Composable
            override fun RenderSearchPreview(classType: String, modifier: Modifier) {
                Box(
                    modifier = modifier
                        .fillMaxWidth()
                        .padding(start = 7.dp, end = 7.dp, bottom = 7.dp)
                        .height(64.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(Color(0xFF17191D))
                        .border(1.dp, Color(0x33FFFFFF), RoundedCornerShape(4.dp)),
                ) {
                    Box(
                        modifier = Modifier
                            .offset(14.dp, 10.dp)
                            .size(64.dp, 44.dp)
                            .background(Color(0x28FF6B6B))
                            .border(1.2.dp, Color(0xFFFF6B6B)),
                    )
                    Box(
                        modifier = Modifier
                            .offset(96.dp, 22.dp)
                            .size(56.dp, 32.dp)
                            .background(Color(0x284ECDC4))
                            .border(1.2.dp, Color(0xFF4ECDC4)),
                    )
                    Text(
                        text = "Interactive BBox Canvas",
                        color = Color(0xAAFFFFFF),
                        fontSize = 8.5.sp,
                        modifier = Modifier.align(Alignment.BottomEnd).padding(4.dp),
                    )
                }
            }

            override fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {
                val bboxPayload = uiPayload["uc_bounding_boxes_editor"]?.jsonArray?.firstOrNull() as? JsonObject ?: return
                val dimsArr = bboxPayload["dims"] as? JsonArray
                if (dimsArr != null && dimsArr.size == 2) {
                    val dw = dimsArr[0].jsonPrimitive.intOrNull
                    val dh = dimsArr[1].jsonPrimitive.intOrNull
                    if (dw != null && dh != null) node.bboxDims = dw to dh
                }
                val bgObj = bboxPayload["background"] as? JsonObject
                if (bgObj != null) {
                    val fn = bgObj["filename"]?.jsonPrimitive?.contentOrNull
                    if (fn != null) {
                        val ref = ImageRef(
                            filename = fn,
                            subfolder = bgObj["subfolder"]?.jsonPrimitive?.contentOrNull ?: "",
                            type = bgObj["type"]?.jsonPrimitive?.contentOrNull ?: "temp",
                        )
                        state.scope.launch {
                            val key = "${ref.type}/${ref.subfolder}/${ref.filename}"
                            val bmp = state.imageCache[key] ?: state.client.fetchImage(ref)?.also { state.putCachedImage(key, it) }
                            node.bboxBackgroundBitmap = bmp
                        }
                    }
                } else {
                    node.bboxBackgroundBitmap = null
                }
                val inRegions = bboxPayload["input_regions"] as? JsonArray
                val upstreamChanged = bboxPayload["upstream_changed"]?.jsonPrimitive?.booleanOrNull == true
                val boxWidget = node.widgets.firstOrNull { it.name == "box_data" }
                if (inRegions != null && boxWidget != null) {
                    val (cw, ch) = resolveBboxCanvasDims(node, state)
                    val cur = BboxDataCodec.parse(boxWidget.value, cw, ch)
                    if (upstreamChanged || cur.boxes.isEmpty()) {
                        val parsedIn = BboxDataCodec.parse(Json.encodeToString(JsonArray.serializer(), inRegions), cw, ch)
                        boxWidget.value = BboxDataCodec.serialize(
                            cur.copy(boxes = parsedIn.boxes, lastIncoming = inRegions)
                        )
                    }
                }
            }

            override fun fileDropHint(node: UiNode, state: GraphEditorState): String =
                "Drop image as background for ${node.title}"

            override fun onFilesDropped(ctx: NodeFileDropContext): Boolean {
                val imageFile = ctx.files.firstOrNull { ctx.state.isImageFilename(it.name) } ?: return false
                ctx.state.scope.launch {
                    val bytes = runCatching { imageFile.readBytes() }.getOrNull() ?: return@launch
                    attachDroppedBackground(ctx.node, ctx.state, imageFile.name, bytes)
                }
                return true
            }

            override fun onImageBytesDropped(ctx: NodeImageBytesDropContext): Boolean {
                ctx.state.scope.launch {
                    attachDroppedBackground(ctx.node, ctx.state, ctx.filename, ctx.bytes)
                }
                return true
            }

            private suspend fun attachDroppedBackground(
                node: UiNode,
                state: GraphEditorState,
                filename: String,
                bytes: ByteArray,
            ) {
                val (uploadedName, bmp) = state.uploadAndDecodeInputImage(filename, bytes)
                val loadNode = state.addNode("LoadImage", node.x - 330f, node.y)
                state.applyUploadedImageToNode(loadNode, uploadedName, bmp)
                val bgSlot = node.inputs.indexOfFirst { it.name == "background" }
                if (bgSlot >= 0) state.connect(loadNode.id, 0, node.id, bgSlot)
                if (bmp != null) {
                    node.bboxBackgroundBitmap = bmp
                    node.bboxDims = bmp.width to bmp.height
                }
                state.statusMessage = "Loaded '$uploadedName' as background for ${node.title}"
                runCatching { state.client.fetchObjectInfo()?.let { state.schemas = it } }
            }
        },
    )
}
