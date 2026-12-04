package ai.quirkyui.ui.overlays

import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.key.*
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.serialization.json.JsonPrimitive
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Interactive bottom-right Skia canvas minimap (groups, links, nodes, viewport frame).
 * Clicking or dragging anywhere on the minimap immediately centers the camera there.
 */
@Composable
fun CanvasMinimapOverlay(
    state: GraphEditorState,
    viewportSize: IntSize,
    modifier: Modifier = Modifier,
) {
    if (!state.settings.showMinimap || (state.nodes.isEmpty() && state.groups.isEmpty())) return

    val mapW = 204.dp
    val mapH = 128.dp

    // Compute world bounds encompassing all nodes, groups, and current viewport
    val vpWorldTL = state.screenToWorld(Offset.Zero)
    val vpWorldBR = state.screenToWorld(Offset(viewportSize.width.toFloat(), viewportSize.height.toFloat()))

    var minX = vpWorldTL.x
    var minY = vpWorldTL.y
    var maxX = vpWorldBR.x
    var maxY = vpWorldBR.y
    for (n in state.nodes) {
        val h = if (n.collapsed) 30f else n.height
        minX = min(minX, n.x)
        minY = min(minY, n.y)
        maxX = max(maxX, n.x + n.width)
        maxY = max(maxY, n.y + h)
    }
    for (g in state.groups) {
        if (g.bounding.size >= 4) {
            minX = min(minX, g.bounding[0])
            minY = min(minY, g.bounding[1])
            maxX = max(maxX, g.bounding[0] + g.bounding[2])
            maxY = max(maxY, g.bounding[1] + g.bounding[3])
        }
    }
    val pad = 120f
    minX -= pad; minY -= pad; maxX += pad; maxY += pad
    val worldW = (maxX - minX).coerceAtLeast(400f)
    val worldH = (maxY - minY).coerceAtLeast(250f)

    fun panToMinimapPos(pos: Offset, canvasSize: IntSize) {
        if (canvasSize.width <= 0 || canvasSize.height <= 0) return
        val cw = canvasSize.width.toFloat()
        val ch = canvasSize.height.toFloat()
        val scale = min(cw / worldW, ch / worldH)
        val ox = (cw - worldW * scale) * 0.5f
        val oy = (ch - worldH * scale) * 0.5f
        val targetWorldX = minX + (pos.x - ox) / scale
        val targetWorldY = minY + (pos.y - oy) / scale
        state.panX = viewportSize.width * 0.5f - targetWorldX * state.zoom
        state.panY = viewportSize.height * 0.5f - targetWorldY * state.zoom
    }

    Box(
        modifier = modifier
            .size(mapW, mapH)
            .shadow(8.dp, RoundedCornerShape(7.dp))
            .clip(RoundedCornerShape(7.dp))
            .background(Color(0xE816181D))
            .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(7.dp)),
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .padding(4.dp)
                .pointerInput(minX, minY, worldW, worldH, viewportSize, state.zoom) {
                    detectTapGestures { offset -> panToMinimapPos(offset, size) }
                }
                .pointerInput(minX, minY, worldW, worldH, viewportSize, state.zoom) {
                    detectDragGestures { change, _ ->
                        change.consume()
                        panToMinimapPos(change.position, size)
                    }
                },
        ) {
            val scale = min(size.width / worldW, size.height / worldH)
            val ox = (size.width - worldW * scale) * 0.5f
            val oy = (size.height - worldH * scale) * 0.5f
            fun wx(x: Float) = ox + (x - minX) * scale
            fun wy(y: Float) = oy + (y - minY) * scale

            // 1. Groups
            for (g in state.groups) {
                if (g.bounding.size < 4) continue
                val col = LiteGraphTheme.parseHexColor(g.color, Color(0xFF3F789E))
                drawRoundRect(
                    color = col.copy(alpha = 0.24f),
                    topLeft = Offset(wx(g.bounding[0]), wy(g.bounding[1])),
                    size = Size(max(2f, g.bounding[2] * scale), max(2f, g.bounding[3] * scale)),
                    cornerRadius = CornerRadius(2f),
                )
            }

            // 2. Links
            val nodeById = state.nodes.associateBy { it.id }
            for (l in state.links) {
                val orig = nodeById[l.originId] ?: continue
                val tgt = nodeById[l.targetId] ?: continue
                val p0 = Offset(wx(orig.x + orig.width), wy(orig.y + (if (orig.collapsed) 15f else orig.height * 0.4f)))
                val p1 = Offset(wx(tgt.x), wy(tgt.y + (if (tgt.collapsed) 15f else tgt.height * 0.4f)))
                drawLine(LiteGraphTheme.slotColor(l.type).copy(alpha = 0.55f), p0, p1, strokeWidth = 1f)
            }

            // 3. Nodes
            for (n in state.nodes) {
                val h = if (n.collapsed) 30f else n.height
                val fill = when {
                    n.isMissingType || state.errorNodeId == n.id -> LiteGraphTheme.NodeErrorBorder
                    state.runningNodeId == n.id -> LiteGraphTheme.NodeExecutingBorder
                    n.id in state.selectedNodeIds -> LiteGraphTheme.AccentBlue
                    n.color != null -> LiteGraphTheme.parseHexColor(n.color, Color(0xFF4B5563))
                    else -> Color(0xFF565E6D)
                }
                drawRoundRect(
                    color = fill.copy(alpha = if (n.mode == 2) 0.4f else 0.92f),
                    topLeft = Offset(wx(n.x), wy(n.y)),
                    size = Size(max(3f, n.width * scale), max(2.5f, h * scale)),
                    cornerRadius = CornerRadius(1.5f),
                )
            }

            // 4. Current Viewport rectangle
            val vpX = wx(vpWorldTL.x)
            val vpY = wy(vpWorldTL.y)
            val vpW = (vpWorldBR.x - vpWorldTL.x) * scale
            val vpH = (vpWorldBR.y - vpWorldTL.y) * scale
            drawRect(
                color = LiteGraphTheme.AccentBlue.copy(alpha = 0.14f),
                topLeft = Offset(vpX, vpY),
                size = Size(vpW, vpH),
            )
            drawRect(
                color = LiteGraphTheme.AccentBlue.copy(alpha = 0.85f),
                topLeft = Offset(vpX, vpY),
                size = Size(vpW, vpH),
                style = Stroke(1.3f),
            )
        }
    }
}

/**
 * Compact multi-tab workflow strip at the top-left of the canvas.
 */
@Composable
fun WorkflowTabBarOverlay(
    state: GraphEditorState,
    modifier: Modifier = Modifier,
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(3.dp),
        modifier = modifier
            .shadow(6.dp, RoundedCornerShape(6.dp))
            .clip(RoundedCornerShape(6.dp))
            .background(Color(0xEE1B1D22))
            .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(6.dp))
            .padding(horizontal = 4.dp, vertical = 3.dp),
    ) {
        state.workflowTabs.forEachIndexed { idx, tab ->
            val active = idx == state.activeTabIndex
            val label = (if (active) state.currentWorkflowName else tab.name).removeSuffix(".json")
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
                modifier = Modifier
                    .clip(RoundedCornerShape(4.dp))
                    .background(if (active) LiteGraphTheme.AccentBlue.copy(alpha = 0.24f) else Color.Transparent)
                    .border(
                        width = 1.dp,
                        color = if (active) LiteGraphTheme.AccentBlue.copy(alpha = 0.7f) else Color.Transparent,
                        shape = RoundedCornerShape(4.dp),
                    )
                    .clickable { state.switchWorkflowTab(idx) }
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            ) {
                if (tab.dirty) {
                    Box(Modifier.size(5.dp).clip(CircleShape).background(Color(0xFFF59E0B)))
                }
                Text(
                    text = label,
                    color = if (active) Color.White else LiteGraphTheme.TextSecondary,
                    fontSize = 11.sp,
                    fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.widthIn(max = 135.dp),
                )
                if (state.workflowTabs.size > 1) {
                    Text(
                        text = "×",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 11.sp,
                        modifier = Modifier
                            .clickable { state.closeWorkflowTab(idx) }
                            .padding(horizontal = 2.dp),
                    )
                }
            }
        }
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .size(22.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(Color(0xFF262A33))
                .clickable { state.newWorkflowTab() },
        ) {
            Text("+", color = LiteGraphTheme.TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.Bold)
        }
    }
}

/**
 * Ctrl+F floating quick-find bar searching current canvas nodes by title, class type, or #id.
 */
@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun FindNodeInGraphOverlay(
    state: GraphEditorState,
    viewportSize: IntSize,
) {
    if (!state.showFindInGraph) return

    var query by remember { mutableStateOf("") }
    var selectedIdx by remember { mutableStateOf(0) }
    val focusRequester = remember { FocusRequester() }

    val matches = remember(query, state.nodes.size) {
        val q = query.trim().lowercase()
        state.nodes
            .filter { !state.isBoundaryNode(it) }
            .filter { n ->
                q.isEmpty() ||
                    n.title.lowercase().contains(q) ||
                    n.type.lowercase().contains(q) ||
                    "#${n.id}".contains(q) ||
                    n.id.toString() == q
            }
            .sortedBy { it.id }
            .take(30)
    }

    LaunchedEffect(Unit) {
        runCatching { focusRequester.requestFocus() }
    }
    LaunchedEffect(matches.size) {
        selectedIdx = selectedIdx.coerceIn(0, (matches.size - 1).coerceAtLeast(0))
    }

    fun close() {
        state.showFindInGraph = false
        state.isTextInputFocused = false
        state.requestCanvasFocus()
    }

    fun jumpTo(idx: Int) {
        val target = matches.getOrNull(idx) ?: return
        state.focusNodeOnCanvas(target.id, viewportSize.width.toFloat(), viewportSize.height.toFloat())
        close()
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) { close() },
    ) {
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .padding(top = 56.dp)
                .width(380.dp)
                .shadow(16.dp, RoundedCornerShape(8.dp))
                .clip(RoundedCornerShape(8.dp))
                .background(Color(0xF61B1D24))
                .border(1.dp, LiteGraphTheme.AccentBlue.copy(alpha = 0.7f), RoundedCornerShape(8.dp))
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = {},
                )
                .padding(8.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(5.dp))
                    .background(LiteGraphTheme.WidgetBg)
                    .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                    .padding(horizontal = 8.dp, vertical = 6.dp),
            ) {
                Text("Find:", color = LiteGraphTheme.AccentBlue, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
                Box(modifier = Modifier.weight(1f)) {
                    if (query.isEmpty()) {
                        Text(
                            "Search nodes by title, type, or #id...",
                            color = LiteGraphTheme.TextSecondary.copy(alpha = 0.65f),
                            fontSize = 11.5.sp,
                        )
                    }
                    BasicTextField(
                        value = query,
                        onValueChange = {
                            query = it
                            selectedIdx = 0
                        },
                        singleLine = true,
                        textStyle = TextStyle(color = Color.White, fontSize = 12.sp),
                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                        modifier = Modifier
                            .fillMaxWidth()
                            .focusRequester(focusRequester)
                            .onFocusChanged { state.isTextInputFocused = it.isFocused }
                            .onPreviewKeyEvent { ev ->
                                if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                                when (ev.key) {
                                    Key.Escape -> { close(); true }
                                    Key.Enter -> { jumpTo(selectedIdx); true }
                                    Key.DirectionDown -> {
                                        if (matches.isNotEmpty()) selectedIdx = (selectedIdx + 1) % matches.size
                                        true
                                    }
                                    Key.DirectionUp -> {
                                        if (matches.isNotEmpty()) selectedIdx = (selectedIdx - 1 + matches.size) % matches.size
                                        true
                                    }
                                    else -> false
                                }
                            },
                    )
                }
                Text("${matches.size}", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, fontFamily = FontFamily.Monospace)
            }

            if (matches.isNotEmpty()) {
                Spacer(Modifier.height(6.dp))
                LazyColumn(
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                    modifier = Modifier.fillMaxWidth().heightIn(max = 260.dp),
                ) {
                    itemsIndexed(matches, key = { _, n -> n.id }) { idx, node ->
                        val active = idx == selectedIdx
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(4.dp))
                                .background(if (active) LiteGraphTheme.AccentBlue.copy(alpha = 0.28f) else Color.Transparent)
                                .clickable { jumpTo(idx) }
                                .padding(horizontal = 8.dp, vertical = 5.dp),
                        ) {
                            Text(
                                "#${node.id}",
                                color = LiteGraphTheme.AccentBlue,
                                fontSize = 10.5.sp,
                                fontFamily = FontFamily.Monospace,
                                modifier = Modifier.width(34.dp),
                            )
                            Text(
                                node.title,
                                color = Color.White,
                                fontSize = 11.5.sp,
                                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                node.type,
                                color = LiteGraphTheme.TextSecondary,
                                fontSize = 10.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
            } else {
                Text(
                    "No matching nodes in current graph",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 11.sp,
                    modifier = Modifier.padding(top = 8.dp, start = 4.dp),
                )
            }
        }
    }
}

/**
 * Dismissible warning dialog shown when a loaded workflow references unregistered node types.
 */
@Composable
fun MissingNodesDialogOverlay(state: GraphEditorState) {
    if (!state.showMissingNodesDialog || state.missingNodeTypes.isEmpty()) return

    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0x99000000))
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) { state.showMissingNodesDialog = false },
    ) {
        Column(
            verticalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .width(440.dp)
                .shadow(18.dp, RoundedCornerShape(10.dp))
                .clip(RoundedCornerShape(10.dp))
                .background(LiteGraphTheme.PanelBg)
                .border(1.dp, LiteGraphTheme.NodeErrorBorder.copy(alpha = 0.7f), RoundedCornerShape(10.dp))
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = {},
                )
                .padding(16.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                Text(
                    "Missing Node Types (${state.missingNodeTypes.size})",
                    color = Color(0xFFFCA5A5),
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp,
                    modifier = Modifier.weight(1f),
                )
                Text(
                    "✕",
                    color = LiteGraphTheme.TextSecondary,
                    modifier = Modifier.clickable { state.showMissingNodesDialog = false }.padding(4.dp),
                )
            }
            Text(
                "When loading this workflow, the following node types were not found in the active backend or custom_nodes:",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 11.5.sp,
                lineHeight = 15.sp,
            )
            Column(
                verticalArrangement = Arrangement.spacedBy(4.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 220.dp)
                    .verticalScroll(rememberScrollState())
                    .clip(RoundedCornerShape(6.dp))
                    .background(Color(0xFF181A20))
                    .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(6.dp))
                    .padding(8.dp),
            ) {
                for (cls in state.missingNodeTypes) {
                    val count = state.nodes.count { it.type == cls }
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                        Box(Modifier.size(6.dp).clip(CircleShape).background(LiteGraphTheme.NodeErrorBorder))
                        Spacer(Modifier.width(8.dp))
                        Text(cls, color = Color.White, fontSize = 11.5.sp, fontFamily = FontFamily.Monospace, modifier = Modifier.weight(1f))
                        Text("×$count", color = LiteGraphTheme.TextSecondary, fontSize = 10.5.sp, fontFamily = FontFamily.Monospace)
                    }
                }
            }
            Row(horizontalArrangement = Arrangement.End, modifier = Modifier.fillMaxWidth()) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(5.dp))
                        .background(LiteGraphTheme.AccentBlue)
                        .clickable { state.showMissingNodesDialog = false }
                        .padding(horizontal = 14.dp, vertical = 6.dp),
                ) {
                    Text("Close", color = Color.White, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
                }
            }
        }
    }
}

/**
 * Modal key-value inspector & editor for LiteGraph `node.properties`.
 */
@Composable
fun NodePropertiesDialogOverlay(state: GraphEditorState) {
    val nodeId = state.inspectingNodePropertiesId ?: return
    val node = state.nodes.firstOrNull { it.id == nodeId }
    if (node == null) {
        state.inspectingNodePropertiesId = null
        return
    }

    var newKey by remember(nodeId) { mutableStateOf("") }
    var newVal by remember(nodeId) { mutableStateOf("") }

    fun close() {
        state.inspectingNodePropertiesId = null
        state.isTextInputFocused = false
        state.requestCanvasFocus()
    }

    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0x88000000))
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) { close() },
    ) {
        Column(
            verticalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .width(440.dp)
                .shadow(18.dp, RoundedCornerShape(10.dp))
                .clip(RoundedCornerShape(10.dp))
                .background(LiteGraphTheme.PanelBg)
                .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(10.dp))
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = {},
                )
                .padding(16.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Node Properties — ${node.title}", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 13.5.sp)
                    Text("${node.type} (#${node.id})", color = LiteGraphTheme.TextSecondary, fontSize = 10.5.sp, fontFamily = FontFamily.Monospace)
                }
                Text("✕", color = LiteGraphTheme.TextSecondary, modifier = Modifier.clickable { close() }.padding(4.dp))
            }

            HorizontalDivider(color = LiteGraphTheme.PanelBorder)

            Column(
                verticalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 240.dp)
                    .verticalScroll(rememberScrollState()),
            ) {
                if (node.properties.isEmpty()) {
                    Text("No custom properties set on this node.", color = LiteGraphTheme.TextSecondary, fontSize = 11.sp)
                } else {
                    for ((k, v) in node.properties.entries.sortedBy { it.key }) {
                        val strVal = (v as? JsonPrimitive)?.content ?: v.toString()
                        var draft by remember(nodeId, k, strVal) { mutableStateOf(strVal) }
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                k,
                                color = LiteGraphTheme.TextSecondary,
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.width(140.dp),
                            )
                            Box(
                                contentAlignment = Alignment.CenterStart,
                                modifier = Modifier
                                    .weight(1f)
                                    .height(26.dp)
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(LiteGraphTheme.WidgetBg)
                                    .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                                    .padding(horizontal = 6.dp),
                            ) {
                                BasicTextField(
                                    value = draft,
                                    onValueChange = { draft = it },
                                    singleLine = true,
                                    textStyle = TextStyle(color = Color.White, fontSize = 11.sp, fontFamily = FontFamily.Monospace),
                                    cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .onFocusChanged { fs ->
                                            state.isTextInputFocused = fs.isFocused
                                            if (!fs.isFocused && draft != strVal) {
                                                state.setNodeProperty(node.id, k, draft)
                                            }
                                        },
                                )
                            }
                            Text(
                                "✕",
                                color = LiteGraphTheme.AccentRed,
                                fontSize = 11.sp,
                                modifier = Modifier.clickable { state.removeNodeProperty(node.id, k) }.padding(4.dp),
                            )
                        }
                    }
                }
            }

            HorizontalDivider(color = LiteGraphTheme.PanelBorder)

            // Add new property row
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Box(
                    contentAlignment = Alignment.CenterStart,
                    modifier = Modifier
                        .weight(0.9f)
                        .height(27.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                        .padding(horizontal = 6.dp),
                ) {
                    if (newKey.isEmpty()) Text("key", color = LiteGraphTheme.TextSecondary.copy(alpha = 0.5f), fontSize = 10.5.sp)
                    BasicTextField(
                        value = newKey,
                        onValueChange = { newKey = it },
                        singleLine = true,
                        textStyle = TextStyle(color = Color.White, fontSize = 11.sp, fontFamily = FontFamily.Monospace),
                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                        modifier = Modifier.fillMaxWidth().onFocusChanged { state.isTextInputFocused = it.isFocused },
                    )
                }
                Box(
                    contentAlignment = Alignment.CenterStart,
                    modifier = Modifier
                        .weight(1.1f)
                        .height(27.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                        .padding(horizontal = 6.dp),
                ) {
                    if (newVal.isEmpty()) Text("value", color = LiteGraphTheme.TextSecondary.copy(alpha = 0.5f), fontSize = 10.5.sp)
                    BasicTextField(
                        value = newVal,
                        onValueChange = { newVal = it },
                        singleLine = true,
                        textStyle = TextStyle(color = Color.White, fontSize = 11.sp, fontFamily = FontFamily.Monospace),
                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                        modifier = Modifier.fillMaxWidth().onFocusChanged { state.isTextInputFocused = it.isFocused },
                    )
                }
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .background(LiteGraphTheme.AccentBlue)
                        .clickable {
                            if (newKey.isNotBlank()) {
                                state.setNodeProperty(node.id, newKey, newVal)
                                newKey = ""
                                newVal = ""
                            }
                        }
                        .padding(horizontal = 10.dp, vertical = 5.dp),
                ) {
                    Text("+ Add", color = Color.White, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
                }
            }
        }
    }
}

/**
 * Floating dark hover tooltip rendered near pointer when hovering slots or widgets with tooltips.
 */
@Composable
fun HoverTooltipOverlay(
    state: GraphEditorState,
    viewportSize: IntSize,
) {
    val text = state.hoveredTooltipText?.takeIf { it.isNotBlank() } ?: return
    val pos = state.hoveredTooltipScreenPos ?: state.lastPointerScreenPos
    val x = (pos.x + 14f).roundToInt().coerceIn(12, (viewportSize.width - 310).coerceAtLeast(12))
    val y = (pos.y + 18f).roundToInt().coerceIn(12, (viewportSize.height - 80).coerceAtLeast(12))

    Box(
        modifier = Modifier
            .offset { IntOffset(x, y) }
            .widthIn(max = 300.dp)
            .shadow(10.dp, RoundedCornerShape(5.dp))
            .clip(RoundedCornerShape(5.dp))
            .background(Color(0xF2151820))
            .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(5.dp))
            .padding(horizontal = 9.dp, vertical = 6.dp),
    ) {
        Text(
            text = text,
            color = LiteGraphTheme.TextPrimary,
            fontSize = 11.sp,
            lineHeight = 14.sp,
        )
    }
}
