package ai.quirkyui.plugins.rgthree

import ai.quirkyui.core.LiteGraphGroup
import ai.quirkyui.ui.client.ImageRef
import ai.quirkyui.ui.ext.*
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.UiNode
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Frontend UI extension for `rgthree-comfy` packaged directly inside `custom_nodes/rgthree.jar`
 * alongside [RgthreePlugin]:
 * - Virtual frontend-only nodes: `Fast Groups Bypasser (rgthree)` & `Fast Groups Muter (rgthree)`
 * - Live execution text readout for `Display Any (rgthree)` & `Display Int (rgthree)`
 * - Interactive draggable A/B split-slider comparison UI for `Image Comparer (rgthree)`
 */
class RgthreeUiExtension : QuirkyUiExtension {
    override val id: String = "rgthree-comfy.ui"
    override val name: String = "rgthree-comfy Frontend UI"

    override fun frontendNodes(): List<FrontendNodeSpec> = listOf(
        frontendNode("Fast Groups Bypasser (rgthree)") {
            displayName = "Fast Groups Bypasser (rgthree)"
            category = "rgthree"
            description = "Toggle Bypass (mode=4) on all nodes inside each workflow group with one click."
            stringWidget("match_title", default = "")
            defaultWidth = 260f
            minWidth = 210f
            defaultColor = "#2E2540"
            defaultBgColor = "#201B2B"
            compileBehavior = VirtualNodeCompileBehavior.OMIT
        },
        frontendNode("Fast Groups Muter (rgthree)") {
            displayName = "Fast Groups Muter (rgthree)"
            category = "rgthree"
            description = "Toggle Mute (mode=2) on all nodes inside each workflow group with one click."
            stringWidget("match_title", default = "")
            defaultWidth = 260f
            minWidth = 210f
            defaultColor = "#3B2328"
            defaultBgColor = "#281A1D"
            compileBehavior = VirtualNodeCompileBehavior.OMIT
        },
    )

    override fun nodeRenderers(): List<NodeUiRenderer> = listOf(
        FastGroupsToggleRenderer(
            classType = "Fast Groups Bypasser (rgthree)",
            inactiveMode = 4,
            inactiveLabel = "Bypassed",
            inactiveAccent = Color(0xFF9E5CF7),
            allOffLabel = "Bypass All",
        ),
        FastGroupsToggleRenderer(
            classType = "Fast Groups Muter (rgthree)",
            inactiveMode = 2,
            inactiveLabel = "Muted",
            inactiveAccent = Color(0xFFEF4444),
            allOffLabel = "Mute All",
        ),
        DisplayAnyRenderer(),
        ImageComparerRenderer(),
    )
}

private fun nodesInsideGroup(group: LiteGraphGroup, state: GraphEditorState): List<UiNode> {
    if (group.bounding.size < 4) return emptyList()
    val gx = group.bounding[0]
    val gy = group.bounding[1]
    val gw = group.bounding[2]
    val gh = group.bounding[3]
    return state.nodes.filter { n ->
        if (state.isBoundaryNode(n)) return@filter false
        val cx = n.x + n.width * 0.5f
        val cy = n.y + (if (n.collapsed) 15f else n.height * 0.5f)
        cx in gx..(gx + gw) && cy in gy..(gy + gh)
    }
}

private class FastGroupsToggleRenderer(
    private val classType: String,
    private val inactiveMode: Int,
    private val inactiveLabel: String,
    private val inactiveAccent: Color,
    private val allOffLabel: String,
) : NodeUiRenderer {
    override val nodeTypes: Set<String> = setOf(classType)
    override val hasSearchPreview: Boolean = true

    override fun defaultWidth(classType: String): Float = 260f
    override fun minWidth(node: UiNode): Float = 210f

    private fun matchingGroups(node: UiNode, state: GraphEditorState): List<LiteGraphGroup> {
        val filter = node.widgets.firstOrNull { it.name == "match_title" }?.value?.trim().orEmpty()
        return if (filter.isEmpty()) {
            state.groups.toList()
        } else {
            state.groups.filter { it.title.contains(filter, ignoreCase = true) }
        }
    }

    override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float {
        val count = matchingGroups(node, state).size
        val rows = max(1, count)
        return 26f + rows * 25f + 12f
    }

    override fun contextMenuActions(node: UiNode, state: GraphEditorState): List<NodeContextAction> = listOf(
        NodeContextAction("Enable All Groups", color = Color(0xFF22C55E)) {
            state.recordUndoable("Enable all groups") {
                for (g in matchingGroups(node, state)) {
                    nodesInsideGroup(g, state).forEach { it.mode = 0 }
                }
            }
        },
        NodeContextAction(allOffLabel, color = inactiveAccent) {
            state.recordUndoable(allOffLabel) {
                for (g in matchingGroups(node, state)) {
                    nodesInsideGroup(g, state).forEach { it.mode = inactiveMode }
                }
            }
        },
    )

    @Composable
    override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
        with(ctx) {
            val matched = matchingGroups(node, state)
            Column(
                verticalArrangement = Arrangement.spacedBy(3f.wDp()),
                modifier = modifier
                    .fillMaxWidth()
                    .padding(horizontal = 8f.wDp(), vertical = 4f.wDp()),
            ) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(4f.wDp()),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier
                            .weight(1f)
                            .height(20f.wDp())
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(Color(0xFF1F3326))
                            .border(0.75f.wDp(), Color(0xFF22C55E).copy(alpha = 0.55f), RoundedCornerShape(3f.wDp()))
                            .clickable {
                                state.recordUndoable("Enable all groups") {
                                    for (g in matched) nodesInsideGroup(g, state).forEach { it.mode = 0 }
                                }
                            },
                    ) {
                        Text("Enable All", color = Color(0xFF86EFAC), fontSize = 9f.wSp(), fontWeight = FontWeight.SemiBold)
                    }
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier
                            .weight(1f)
                            .height(20f.wDp())
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(inactiveAccent.copy(alpha = 0.16f))
                            .border(0.75f.wDp(), inactiveAccent.copy(alpha = 0.55f), RoundedCornerShape(3f.wDp()))
                            .clickable {
                                state.recordUndoable(allOffLabel) {
                                    for (g in matched) nodesInsideGroup(g, state).forEach { it.mode = inactiveMode }
                                }
                            },
                    ) {
                        Text(allOffLabel, color = inactiveAccent, fontSize = 9f.wSp(), fontWeight = FontWeight.SemiBold)
                    }
                }

                if (matched.isEmpty()) {
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(22f.wDp())
                            .clip(RoundedCornerShape(4f.wDp()))
                            .background(LiteGraphTheme.WidgetBg),
                    ) {
                        Text(
                            text = "No groups in workflow",
                            color = LiteGraphTheme.TextSecondary,
                            fontSize = 9.5f.wSp(),
                        )
                    }
                } else {
                    for (group in matched) {
                        val members = nodesInsideGroup(group, state)
                        val isActive = members.isEmpty() || members.any { it.mode == 0 }
                        val groupCol = LiteGraphTheme.parseHexColor(group.color, LiteGraphTheme.AccentBlue)
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(22f.wDp())
                                .clip(RoundedCornerShape(4f.wDp()))
                                .background(LiteGraphTheme.WidgetBg)
                                .border(
                                    0.75f.wDp(),
                                    if (isActive) groupCol.copy(alpha = 0.55f) else inactiveAccent.copy(alpha = 0.45f),
                                    RoundedCornerShape(4f.wDp()),
                                )
                                .clickable {
                                    state.recordUndoable("Toggle group '${group.title}'") {
                                        val nextMode = if (isActive) inactiveMode else 0
                                        members.forEach { it.mode = nextMode }
                                    }
                                }
                                .padding(horizontal = 6f.wDp()),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(7f.wDp())
                                    .clip(CircleShape)
                                    .background(groupCol),
                            )
                            Spacer(Modifier.width(5f.wDp()))
                            Text(
                                text = "${group.title} (${members.size})",
                                color = if (isActive) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                                fontSize = 9.5f.wSp(),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Box(
                                contentAlignment = Alignment.Center,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(8f.wDp()))
                                    .background(if (isActive) Color(0xFF16A34A) else inactiveAccent.copy(alpha = 0.35f))
                                    .padding(horizontal = 5f.wDp(), vertical = 1f.wDp()),
                            ) {
                                Text(
                                    text = if (isActive) "ON" else inactiveLabel.take(3).uppercase(),
                                    color = Color.White,
                                    fontSize = 8f.wSp(),
                                    fontWeight = FontWeight.Bold,
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    @Composable
    override fun RenderSearchPreview(classType: String, modifier: Modifier) {
        Column(
            verticalArrangement = Arrangement.spacedBy(3.dp),
            modifier = modifier.fillMaxWidth().padding(start = 7.dp, end = 7.dp, bottom = 7.dp),
        ) {
            for ((label, on) in listOf("Prompting" to true, "Refiner" to false)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(19.dp)
                        .clip(RoundedCornerShape(3.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .padding(horizontal = 6.dp),
                ) {
                    Text(label, color = LiteGraphTheme.TextPrimary, fontSize = 9.sp, modifier = Modifier.weight(1f))
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(6.dp))
                            .background(if (on) Color(0xFF16A34A) else inactiveAccent.copy(alpha = 0.45f))
                            .padding(horizontal = 5.dp, vertical = 1.dp),
                    ) {
                        Text(if (on) "ON" else "OFF", color = Color.White, fontSize = 7.5.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }
    }
}

private class DisplayAnyRenderer : NodeUiRenderer {
    override val nodeTypes: Set<String> = setOf("Display Any (rgthree)", "Display Int (rgthree)")
    override val hasSearchPreview: Boolean = true

    override fun defaultWidth(classType: String): Float = 280f
    override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float = 72f

    override fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {
        val textEl = uiPayload["text"]
        val text = when (textEl) {
            is JsonArray -> textEl.joinToString("\n") { (it as? kotlinx.serialization.json.JsonPrimitive)?.content ?: it.toString() }
            else -> textEl?.toString()
        } ?: return
        node.extState["rgthree.displayText"] = text
        node.height = max(node.height, state.computeNodeMinHeight(node))
    }

    @Composable
    override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
        with(ctx) {
            val text = (node.extState["rgthree.displayText"] as? String) ?: "(waiting for execution...)"
            val hasValue = node.extState["rgthree.displayText"] != null
            Box(
                modifier = modifier
                    .fillMaxWidth()
                    .heightIn(min = 58f.wDp())
                    .padding(horizontal = 8f.wDp(), vertical = 4f.wDp())
                    .clip(RoundedCornerShape(4f.wDp()))
                    .background(Color(0xFF161920))
                    .border(0.75f.wDp(), LiteGraphTheme.WidgetBorder, RoundedCornerShape(4f.wDp()))
                    .padding(6f.wDp()),
            ) {
                Text(
                    text = text,
                    color = if (hasValue) Color(0xFF93C5FD) else LiteGraphTheme.TextSecondary,
                    fontSize = 10f.wSp(),
                    lineHeight = 13f.wSp(),
                    fontFamily = FontFamily.Monospace,
                    maxLines = 8,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }

    @Composable
    override fun RenderSearchPreview(classType: String, modifier: Modifier) {
        Box(
            modifier = modifier
                .fillMaxWidth()
                .padding(start = 7.dp, end = 7.dp, bottom = 7.dp)
                .height(34.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(Color(0xFF161920))
                .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                .padding(5.dp),
        ) {
            Text("42 / live output text", color = Color(0xFF93C5FD), fontSize = 9.sp, fontFamily = FontFamily.Monospace)
        }
    }
}

private class ImageComparerRenderer : NodeUiRenderer {
    override val nodeTypes: Set<String> = setOf("Image Comparer (rgthree)")
    override val hasSearchPreview: Boolean = true

    override fun defaultWidth(classType: String): Float = 360f
    override fun minWidth(node: UiNode): Float = 240f
    override fun suppressesDefaultPreview(node: UiNode): Boolean = true
    override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float = 220f

    override fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {
        val arr = uiPayload["images"] as? JsonArray ?: return
        state.scope.launch {
            var bmpA: ImageBitmap? = null
            var bmpB: ImageBitmap? = null
            for (el in arr) {
                val obj = runCatching { el.jsonObject }.getOrNull() ?: continue
                val fn = obj["filename"]?.jsonPrimitive?.contentOrNull ?: continue
                val ref = ImageRef(
                    filename = fn,
                    subfolder = obj["subfolder"]?.jsonPrimitive?.contentOrNull ?: "",
                    type = obj["type"]?.jsonPrimitive?.contentOrNull ?: "temp",
                )
                val key = "${ref.type}/${ref.subfolder}/${ref.filename}"
                val bmp = state.imageCache[key] ?: state.client.fetchImage(ref)?.also { state.putCachedImage(key, it) }
                when (obj["is_rgthree_compare"]?.jsonPrimitive?.contentOrNull?.lowercase()) {
                    "a" -> bmpA = bmp
                    "b" -> bmpB = bmp
                    else -> if (bmpA == null) bmpA = bmp else bmpB = bmp
                }
            }
            node.extState["rgthree.compareA"] = bmpA
            node.extState["rgthree.compareB"] = bmpB
            node.height = max(node.height, state.computeNodeMinHeight(node))
        }
    }

    @Composable
    override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
        with(ctx) {
            val bmpA = node.extState["rgthree.compareA"] as? ImageBitmap
            val bmpB = node.extState["rgthree.compareB"] as? ImageBitmap
            var split by remember(node.id) { mutableStateOf(0.5f) }

            Box(
                contentAlignment = Alignment.Center,
                modifier = modifier
                    .fillMaxWidth()
                    .height(210f.wDp())
                    .padding(horizontal = 8f.wDp(), vertical = 4f.wDp())
                    .clip(RoundedCornerShape(4f.wDp()))
                    .background(Color(0xFF15171C))
                    .border(0.75f.wDp(), LiteGraphTheme.WidgetBorder, RoundedCornerShape(4f.wDp()))
                    .clipToBounds()
                    .pointerInput(node.id) {
                        detectTapGestures { offset ->
                            if (size.width > 0) split = (offset.x / size.width.toFloat()).coerceIn(0.02f, 0.98f)
                        }
                    }
                    .pointerInput(node.id) {
                        detectHorizontalDragGestures { change, _ ->
                            change.consume()
                            if (size.width > 0) split = (change.position.x / size.width.toFloat()).coerceIn(0.02f, 0.98f)
                        }
                    },
            ) {
                if (bmpA == null && bmpB == null) {
                    Text(
                        text = "Connect image_a & image_b, then queue",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 9.5f.wSp(),
                    )
                } else if (bmpA != null && bmpB == null) {
                    Image(bmpA, contentDescription = "Image A", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                } else if (bmpA == null && bmpB != null) {
                    Image(bmpB, contentDescription = "Image B", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                } else if (bmpA != null && bmpB != null) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val cw = size.width
                        val ch = size.height
                        val divX = cw * split
                        // Draw Image A (full)
                        val scaleA = minOf(cw / bmpA.width.toFloat(), ch / bmpA.height.toFloat())
                        val dwA = (bmpA.width * scaleA).roundToInt()
                        val dhA = (bmpA.height * scaleA).roundToInt()
                        val oxA = ((cw - dwA) * 0.5f).roundToInt()
                        val oyA = ((ch - dhA) * 0.5f).roundToInt()
                        drawImage(bmpA, dstOffset = IntOffset(oxA, oyA), dstSize = IntSize(dwA, dhA))

                        // Clip right side and draw Image B
                        clipRect(left = divX, top = 0f, right = cw, bottom = ch) {
                            val scaleB = minOf(cw / bmpB.width.toFloat(), ch / bmpB.height.toFloat())
                            val dwB = (bmpB.width * scaleB).roundToInt()
                            val dhB = (bmpB.height * scaleB).roundToInt()
                            val oxB = ((cw - dwB) * 0.5f).roundToInt()
                            val oyB = ((ch - dhB) * 0.5f).roundToInt()
                            drawImage(bmpB, dstOffset = IntOffset(oxB, oyB), dstSize = IntSize(dwB, dhB))
                        }

                        // Vertical divider line + drag knob
                        drawLine(Color.White, Offset(divX, 0f), Offset(divX, ch), strokeWidth = 2f)
                        drawCircle(Color(0xEE111827), radius = 8f, center = Offset(divX, ch * 0.5f))
                        drawCircle(Color.White, radius = 8f, center = Offset(divX, ch * 0.5f), style = androidx.compose.ui.graphics.drawscope.Stroke(1.5f))
                    }
                    // A / B corner badges
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(5f.wDp())
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(Color(0xAA0F172A))
                            .padding(horizontal = 5f.wDp(), vertical = 1.5f.wDp()),
                    ) {
                        Text("A", color = Color(0xFF38BDF8), fontSize = 8.5f.wSp(), fontWeight = FontWeight.Bold)
                    }
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(5f.wDp())
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(Color(0xAA0F172A))
                            .padding(horizontal = 5f.wDp(), vertical = 1.5f.wDp()),
                    ) {
                        Text("B", color = Color(0xFFF59E0B), fontSize = 8.5f.wSp(), fontWeight = FontWeight.Bold)
                    }
                }
            }
        }
    }

    @Composable
    override fun RenderSearchPreview(classType: String, modifier: Modifier) {
        Row(
            modifier = modifier
                .fillMaxWidth()
                .padding(start = 7.dp, end = 7.dp, bottom = 7.dp)
                .height(48.dp)
                .clip(RoundedCornerShape(4.dp))
                .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp)),
        ) {
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier.weight(1f).fillMaxHeight().background(Color(0xFF1E293B)),
            ) {
                Text("A", color = Color(0xFF38BDF8), fontSize = 11.sp, fontWeight = FontWeight.Bold)
            }
            Box(modifier = Modifier.width(2.dp).fillMaxHeight().background(Color.White))
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier.weight(1f).fillMaxHeight().background(Color(0xFF2B221A)),
            ) {
                Text("B", color = Color(0xFFF59E0B), fontSize = 11.sp, fontWeight = FontWeight.Bold)
            }
        }
    }
}
