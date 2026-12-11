package ai.quirkyui.ui.canvas

import ai.quirkyui.ui.components.LiteGraphOptionMenu
import ai.quirkyui.ui.ext.NodeRenderContext
import ai.quirkyui.ui.state.*
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.*
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.key.*
import androidx.compose.ui.input.pointer.*
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.*
import java.awt.Cursor
import kotlin.math.*

private const val HEADER_H = 30f
private const val SLOT_ROW_H = 24f
private const val SLOT_START_Y = HEADER_H + 15f
private const val SLOT_RADIUS = 5.5f

private val SUBGRAPH_SLOT_TYPES = listOf(
    "*", "MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "MASK",
    "CONTROL_NET", "GUIDER", "SAMPLER", "SIGMAS", "NOISE",
    "INT", "FLOAT", "STRING", "BOOLEAN",
)

fun inputSlotWorldPos(node: UiNode, slotIdx: Int): Offset =
    if (node.collapsed) Offset(node.x, node.y + HEADER_H * 0.5f)
    else Offset(node.x, node.y + SLOT_START_Y + slotIdx * SLOT_ROW_H)

fun outputSlotWorldPos(node: UiNode, slotIdx: Int): Offset =
    if (node.collapsed) Offset(node.x + node.width, node.y + HEADER_H * 0.5f)
    else Offset(node.x + node.width, node.y + SLOT_START_Y + slotIdx * SLOT_ROW_H)

/**
 * High-FPS Skia / Compose implementation of the classic ComfyUI Nodes 1.0 (LiteGraph.js) canvas.
 *
 * Features:
 * - Infinite pan & cursor-anchored scroll-wheel zoom
 * - LiteGraph dot/grid background, translucent Groups, and classic cubic Bezier splines
 * - Drag-to-connect & reconnect typed color-coded wires with live ghost spline
 * - Multi-select marquee box, node dragging, collapse/bypass/mute visual states
 * - Inline editable widgets (combo dropdowns, numeric drag-steppers, multiline prompt boxes, seed control)
 * - Live latent previews & output image thumbnails rendered directly inside nodes
 * - Double-click canvas -> Node Search Box; Right-click -> Context Menu
 */
@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun NodeGraphCanvas(
    state: GraphEditorState,
    onViewportChanged: (IntSize) -> Unit = {},
    modifier: Modifier = Modifier,
) {
    val density = LocalDensity.current
    val textMeasurer = rememberTextMeasurer()
    var lastTapTime by remember { mutableStateOf(0L) }
    var lastTapPos by remember { mutableStateOf(Offset.Zero) }
    var lastGroupHeaderTapId by remember { mutableStateOf<Int?>(null) }
    var lastGroupHeaderTapTime by remember { mutableStateOf(0L) }
    var panning by remember { mutableStateOf(false) }
    var marqueeActive by remember { mutableStateOf(false) }
    var marqueeAdditive by remember { mutableStateOf(false) }
    var cuttingLinks by remember { mutableStateOf(false) }
    var draggingGroupId by remember { mutableStateOf<Int?>(null) }
    var draggingGroupMoveNodes by remember { mutableStateOf(true) }
    var capturedGroupNodeIds by remember { mutableStateOf<Set<Int>>(emptySet()) }
    var resizingGroupId by remember { mutableStateOf<Int?>(null) }
    var hoveredGroupHeaderId by remember { mutableStateOf<Int?>(null) }
    var hoveredGroupResizeId by remember { mutableStateOf<Int?>(null) }
    var lastPressShiftHeld by remember { mutableStateOf(false) }
    var lastPressCtrlHeld by remember { mutableStateOf(false) }
    var lastPressAltHeld by remember { mutableStateOf(false) }
    val canvasFocusManager = LocalFocusManager.current

    val canvasPointerCursor = when {
        cuttingLinks -> PointerIcon(Cursor(Cursor.CROSSHAIR_CURSOR))
        resizingGroupId != null || hoveredGroupResizeId != null -> PointerIcon(Cursor(Cursor.SE_RESIZE_CURSOR))
        draggingGroupId != null || hoveredGroupHeaderId != null -> PointerIcon(Cursor(Cursor.MOVE_CURSOR))
        else -> PointerIcon.Default
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(LiteGraphTheme.CanvasBg)
            .pointerHoverIcon(canvasPointerCursor)
            .onSizeChanged { onViewportChanged(it) }
            // Scroll wheel zoom centered on pointer (skip if a scrollable widget consumed the event)
            .onPointerEvent(PointerEventType.Scroll) { event ->
                val change = event.changes.firstOrNull() ?: return@onPointerEvent
                if (change.isConsumed) return@onPointerEvent
                val dy = change.scrollDelta.y
                if (dy != 0f) {
                    val sens = state.settings.zoomSensitivity.coerceIn(1.03f, 1.40f)
                    val zoomIn = if (state.settings.invertZoomScroll) dy > 0f else dy < 0f
                    val factor = if (zoomIn) sens else 1f / sens
                    state.zoomAt(change.position, factor)
                }
            }
            // Right-click context menu + Double-click empty canvas -> Search Box + Group header/resize click
            .onPointerEvent(PointerEventType.Press) { event ->
                val change = event.changes.firstOrNull() ?: return@onPointerEvent
                val pos = change.position
                val world = state.screenToWorld(pos)
                lastPressShiftHeld = event.keyboardModifiers.isShiftPressed
                lastPressCtrlHeld = event.keyboardModifiers.isCtrlPressed
                lastPressAltHeld = event.keyboardModifiers.isAltPressed

                if (event.buttons.isSecondaryPressed) {
                    canvasFocusManager.clearFocus()
                    val hitNode = hitTestNode(state, world)
                    val hitLink = if (hitNode == null) hitTestLink(state, world) else null
                    val hitGroup = if (hitNode == null && hitLink == null) state.hitTestGroup(world) else null
                    if (hitGroup != null) {
                        state.selectedGroupId = hitGroup.id
                    }
                    state.contextMenu = GraphContextMenuState(
                        screenPos = pos,
                        worldPos = world,
                        targetNodeId = hitNode?.id,
                        targetGroupId = hitGroup?.id,
                        targetLinkId = hitLink?.id,
                    )
                    state.showSearchBox = false
                    state.pendingLinkConnection = null
                    return@onPointerEvent
                }

                // Dismiss menus on primary press
                if (state.contextMenu != null) state.contextMenu = null

                if (event.buttons.isPrimaryPressed && !event.buttons.isTertiaryPressed) {
                    val hitNode = hitTestNode(state, world)
                    if (hitNode != null) {
                        state.selectedGroupId = null
                        state.editingGroupTitleId = null
                    } else {
                        // Outer-margin generous slot grab: clicking slightly outside a node's left/right edge
                        // next to an input/output dot still grabs that slot cleanly.
                        val edgeSlot = hitTestSlotOuterMargin(state, world)
                        if (edgeSlot != null) {
                            canvasFocusManager.clearFocus()
                            state.requestCanvasFocus()
                            startDraggingFromSlot(state, edgeSlot.first, edgeSlot.second, edgeSlot.third)
                            return@onPointerEvent
                        }
                        val resizeHandleWorld = 22f / state.zoom.coerceIn(0.4f, 2.0f)
                        val hitResizeGroup = state.hitTestGroupResizeCorner(world, resizeHandleWorld)
                        if (hitResizeGroup != null) {
                            canvasFocusManager.clearFocus()
                            state.requestCanvasFocus()
                            state.selectedNodeIds.clear()
                            state.selectedGroupId = hitResizeGroup.id
                            state.editingGroupTitleId = null
                            return@onPointerEvent
                        }
                        val hitHeaderGroup = state.hitTestGroupHeader(world)
                        if (hitHeaderGroup != null) {
                            val now = System.currentTimeMillis()
                            state.selectedNodeIds.clear()
                            state.selectedGroupId = hitHeaderGroup.id
                            if (lastGroupHeaderTapId == hitHeaderGroup.id && now - lastGroupHeaderTapTime < 340L) {
                                state.editingGroupTitleId = hitHeaderGroup.id
                                lastGroupHeaderTapId = null
                                lastGroupHeaderTapTime = 0L
                            } else {
                                if (state.editingGroupTitleId != hitHeaderGroup.id) {
                                    state.editingGroupTitleId = null
                                    canvasFocusManager.clearFocus()
                                    state.requestCanvasFocus()
                                }
                                lastGroupHeaderTapId = hitHeaderGroup.id
                                lastGroupHeaderTapTime = now
                            }
                            return@onPointerEvent
                        }

                        // Empty space (or empty interior of a group)
                        canvasFocusManager.clearFocus()
                        state.requestCanvasFocus()
                        state.selectedGroupId = null
                        state.editingGroupTitleId = null
                        state.editingNodeTitleId = null
                        val now = System.currentTimeMillis()
                        if (now - lastTapTime < 320 && (pos - lastTapPos).getDistance() < 12f) {
                            state.pendingLinkConnection = null
                            state.searchAnchorScreenPos = pos
                            state.searchSpawnWorldPos = world
                            state.showSearchBox = true
                            lastTapTime = 0L
                        } else {
                            lastTapTime = now
                            lastTapPos = pos
                            if (!event.keyboardModifiers.isShiftPressed && !event.keyboardModifiers.isCtrlPressed && !event.keyboardModifiers.isAltPressed) {
                                state.selectedNodeIds.clear()
                            }
                        }
                    }
                }
            }
            // Canvas pan, Marquee select (Ctrl/Shift+drag), Wire Slicer (Alt+drag), Group header drag & resize
            .pointerInput(Unit) {
                detectDragGestures(
                    onDragStart = { start ->
                        val world = state.screenToWorld(start)
                        if (hitTestNode(state, world) == null && state.draggingLink == null && state.editingGroupTitleId == null && state.editingNodeTitleId == null) {
                            val resizeHandleWorld = 22f / state.zoom.coerceIn(0.4f, 2.0f)
                            val hitResize = state.hitTestGroupResizeCorner(world, resizeHandleWorld)
                            val hitHeader = if (hitResize == null) state.hitTestGroupHeader(world) else null
                            when {
                                lastPressAltHeld -> {
                                    cuttingLinks = true
                                    state.cutLineStartWorld = world
                                    state.cutLineEndWorld = world
                                    panning = false
                                    marqueeActive = false
                                    draggingGroupId = null
                                    resizingGroupId = null
                                }
                                hitResize != null -> {
                                    state.beginUndoBatch("Resize group")
                                    resizingGroupId = hitResize.id
                                    state.selectedGroupId = hitResize.id
                                    panning = false
                                    marqueeActive = false
                                    cuttingLinks = false
                                    draggingGroupId = null
                                }
                                hitHeader != null -> {
                                    state.beginUndoBatch("Move group")
                                    draggingGroupId = hitHeader.id
                                    state.selectedGroupId = hitHeader.id
                                    draggingGroupMoveNodes = !lastPressShiftHeld
                                    capturedGroupNodeIds = if (draggingGroupMoveNodes) {
                                        state.nodesInsideGroup(hitHeader.id).map { it.id }.toSet()
                                    } else emptySet()
                                    panning = false
                                    marqueeActive = false
                                    cuttingLinks = false
                                    resizingGroupId = null
                                }
                                lastPressCtrlHeld || lastPressShiftHeld -> {
                                    marqueeActive = true
                                    marqueeAdditive = lastPressShiftHeld
                                    state.marqueeStartWorld = world
                                    state.marqueeEndWorld = world
                                    panning = false
                                    cuttingLinks = false
                                    draggingGroupId = null
                                    resizingGroupId = null
                                }
                                else -> {
                                    panning = true
                                    marqueeActive = false
                                    cuttingLinks = false
                                    draggingGroupId = null
                                    resizingGroupId = null
                                }
                            }
                        }
                    },
                    onDrag = { change, dragAmount ->
                        val rGid = resizingGroupId
                        val dGid = draggingGroupId
                        when {
                            cuttingLinks -> {
                                state.cutLineEndWorld = state.screenToWorld(change.position)
                                change.consume()
                            }
                            rGid != null -> {
                                val g = state.groups.firstOrNull { it.id == rGid }
                                if (g != null && g.bounding.size >= 4) {
                                    state.resizeGroup(
                                        rGid,
                                        g.bounding[2] + dragAmount.x / state.zoom,
                                        g.bounding[3] + dragAmount.y / state.zoom,
                                    )
                                }
                                change.consume()
                            }
                            dGid != null -> {
                                state.moveGroup(
                                    groupId = dGid,
                                    dx = dragAmount.x / state.zoom,
                                    dy = dragAmount.y / state.zoom,
                                    moveNodes = draggingGroupMoveNodes,
                                    capturedNodeIds = capturedGroupNodeIds,
                                )
                                change.consume()
                            }
                            panning && state.draggingLink == null -> {
                                state.panX += dragAmount.x
                                state.panY += dragAmount.y
                                change.consume()
                            }
                            marqueeActive -> {
                                state.marqueeEndWorld = state.screenToWorld(change.position)
                                change.consume()
                            }
                        }
                    },
                    onDragEnd = {
                        if (cuttingLinks) {
                            val cs = state.cutLineStartWorld
                            val ce = state.cutLineEndWorld
                            if (cs != null && ce != null && (cs - ce).getDistance() > 4f) {
                                val hitIds = findLinksIntersectingSegment(state, cs, ce)
                                if (hitIds.isNotEmpty()) {
                                    state.disconnectLinksByIds(hitIds)
                                }
                            }
                        }
                        if (marqueeActive) {
                            val ms = state.marqueeStartWorld
                            val me = state.marqueeEndWorld
                            if (ms != null && me != null) {
                                applyMarqueeSelection(state, ms, me, additive = marqueeAdditive)
                            }
                        }
                        draggingGroupId?.let { gid ->
                            state.snapGroupToGrid(gid, moveNodes = draggingGroupMoveNodes, capturedNodeIds = capturedGroupNodeIds)
                            if (state.activeSubgraphId != null) state.commitActiveSubgraph()
                            state.endUndoBatch()
                        }
                        resizingGroupId?.let {
                            if (state.activeSubgraphId != null) state.commitActiveSubgraph()
                            state.endUndoBatch()
                        }
                        panning = false
                        marqueeActive = false
                        cuttingLinks = false
                        draggingGroupId = null
                        capturedGroupNodeIds = emptySet()
                        resizingGroupId = null
                        state.marqueeStartWorld = null
                        state.marqueeEndWorld = null
                        state.cutLineStartWorld = null
                        state.cutLineEndWorld = null
                    },
                    onDragCancel = {
                        if (draggingGroupId != null || resizingGroupId != null) {
                            state.endUndoBatch()
                        }
                        panning = false
                        marqueeActive = false
                        cuttingLinks = false
                        draggingGroupId = null
                        capturedGroupNodeIds = emptySet()
                        resizingGroupId = null
                        state.marqueeStartWorld = null
                        state.marqueeEndWorld = null
                        state.cutLineStartWorld = null
                        state.cutLineEndWorld = null
                    },
                )
            }
            // Live cursor tracking + group header/resize hover + drag-wire tracking across entire canvas
            .onPointerEvent(PointerEventType.Move) { event ->
                val pos = event.changes.firstOrNull()?.position ?: return@onPointerEvent
                state.lastPointerScreenPos = pos
                val world = state.screenToWorld(pos)
                val drag = state.draggingLink
                if (drag != null) {
                    hoveredGroupHeaderId = null
                    hoveredGroupResizeId = null
                    state.draggingLink = drag.copy(currentWorldPos = world)
                    return@onPointerEvent
                }
                if (hitTestNode(state, world) == null) {
                    val resizeHandleWorld = 22f / state.zoom.coerceIn(0.4f, 2.0f)
                    val hResize = state.hitTestGroupResizeCorner(world, resizeHandleWorld)
                    hoveredGroupResizeId = hResize?.id
                    hoveredGroupHeaderId = if (hResize == null) state.hitTestGroupHeader(world)?.id else null
                } else {
                    hoveredGroupResizeId = null
                    hoveredGroupHeaderId = null
                }
            }
            .onPointerEvent(PointerEventType.Release) { event ->
                val drag = state.draggingLink ?: return@onPointerEvent
                val pos = event.changes.firstOrNull()?.position ?: Offset.Zero
                val world = state.screenToWorld(pos)
                val connected = completeLinkDrop(state, drag, world)
                state.draggingLink = null
                state.endUndoBatch()
                if (!connected) {
                    val originNode = state.nodes.firstOrNull { it.id == drag.fromNodeId }
                    val startWorld = originNode?.let {
                        if (drag.isFromOutput) outputSlotWorldPos(it, drag.fromSlotIndex)
                        else inputSlotWorldPos(it, drag.fromSlotIndex)
                    }
                    val dragScreenDist = if (startWorld != null) {
                        (state.worldToScreen(startWorld) - pos).getDistance()
                    } else 100f
                    val droppedOnOtherNode = hitTestNode(state, world)?.let { it.id != drag.fromNodeId } == true
                    // Released wire in empty space -> open filtered Add Node menu & auto-connect!
                    if (dragScreenDist >= 14f && !droppedOnOtherNode) {
                        state.pendingLinkConnection = drag.copy(currentWorldPos = world)
                        state.searchAnchorScreenPos = pos
                        state.searchSpawnWorldPos = world
                        state.showSearchBox = true
                    }
                }
            }
    ) {
        val activeSnapTarget = state.draggingLink?.let { drag ->
            findLinkSnapTarget(state, drag, drag.currentWorldPos)
        }

        // 1. Skia Canvas layer: Grid + Groups + Links + Active Drag Wire + Marquee
        Canvas(modifier = Modifier.fillMaxSize()) {
            val linkStyle = ai.quirkyui.core.LinkRenderStyle.fromString(state.settings.linkStyle)
            if (state.settings.showGrid) {
                drawLiteGraphGrid(state.panX, state.panY, state.zoom, state.settings.gridSize.coerceIn(5, 100).toFloat())
            }
            drawGroups(state, textMeasurer, hoveredGroupHeaderId, hoveredGroupResizeId)
            drawLinks(state, linkStyle)
            (state.draggingLink ?: state.pendingLinkConnection)?.let { drag ->
                val startWorld = if (drag.isFromOutput) {
                    state.nodes.firstOrNull { it.id == drag.fromNodeId }?.let { outputSlotWorldPos(it, drag.fromSlotIndex) }
                } else {
                    state.nodes.firstOrNull { it.id == drag.fromNodeId }?.let { inputSlotWorldPos(it, drag.fromSlotIndex) }
                }
                if (startWorld != null) {
                    val p0 = state.worldToScreen(startWorld)
                    val snappedWorld = if (drag == state.draggingLink && activeSnapTarget != null) {
                        activeSnapTarget.worldPos
                    } else {
                        drag.currentWorldPos
                    }
                    val p1 = state.worldToScreen(snappedWorld)
                    val (from, to) = if (drag.isFromOutput) p0 to p1 else p1 to p0
                    val wireColor = LiteGraphTheme.slotColor(drag.type)
                    drawWire(from, to, wireColor, strokeWidth = 3.2f * state.zoom.coerceIn(0.6f, 1.8f), style = linkStyle)
                    if (drag == state.draggingLink && activeSnapTarget != null) {
                        val snapScreen = state.worldToScreen(activeSnapTarget.worldPos)
                        val r = 10f * state.zoom.coerceIn(0.65f, 1.6f)
                        drawCircle(color = wireColor.copy(alpha = 0.28f), radius = r * 1.55f, center = snapScreen)
                        drawCircle(color = wireColor, radius = r * 0.72f, center = snapScreen)
                        drawCircle(color = Color.White, radius = r * 0.72f, center = snapScreen, style = Stroke(width = 1.6f))
                    }
                }
            }
            // Marquee box if active
            val ms = state.marqueeStartWorld
            val me = state.marqueeEndWorld
            if (ms != null && me != null) {
                val a = state.worldToScreen(ms)
                val b = state.worldToScreen(me)
                val left = min(a.x, b.x); val top = min(a.y, b.y)
                val w = abs(a.x - b.x); val h = abs(a.y - b.y)
                drawRect(Color(0x333B82F6), Offset(left, top), Size(w, h))
                drawRect(LiteGraphTheme.AccentBlue, Offset(left, top), Size(w, h), style = Stroke(1.5f))
            }
            // Alt+drag wire slicer laser line
            val cs = state.cutLineStartWorld
            val ce = state.cutLineEndWorld
            if (cs != null && ce != null) {
                val p0 = state.worldToScreen(cs)
                val p1 = state.worldToScreen(ce)
                drawLine(
                    color = Color(0xFFEF4444),
                    start = p0,
                    end = p1,
                    strokeWidth = 2.4f,
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 6f), 0f),
                )
                drawCircle(Color(0xFFEF4444), radius = 4f, center = p0)
                drawCircle(Color(0xFFEF4444), radius = 4f, center = p1)
            }
        }

        // 2. Interactive LiteGraph Nodes positioned in world->screen coordinates
        for (node in state.nodes) {
            key(node.id) {
                LiteGraphNodeView(
                    node = node,
                    state = state,
                    density = density,
                    snapTarget = activeSnapTarget,
                )
            }
        }

        // 3. Inline Group Title Editor overlay (activated via double-click on group header or Rename Group menu)
        state.editingGroupTitleId?.let { editId ->
            val editGroup = state.groups.firstOrNull { it.id == editId }
            if (editGroup != null && editGroup.bounding.size >= 4) {
                GroupInlineTitleEditor(
                    group = editGroup,
                    state = state,
                    density = density,
                )
            }
        }

        // 4. Inline Node Title Editor overlay (activated via double-click on node header, F2, or Rename Node menu)
        state.editingNodeTitleId?.let { editNodeId ->
            val editNode = state.nodes.firstOrNull { it.id == editNodeId }
            if (editNode != null) {
                NodeInlineTitleEditor(
                    node = editNode,
                    state = state,
                    density = density,
                )
            }
        }
    }
}

private fun DrawScope.drawLiteGraphGrid(panX: Float, panY: Float, zoom: Float, baseGridPx: Float = 20f) {
    val minorStep = baseGridPx * zoom
    val majorStep = baseGridPx * 5f * zoom
    if (minorStep >= 8f) {
        val startX = ((panX % minorStep) + minorStep) % minorStep
        val startY = ((panY % minorStep) + minorStep) % minorStep
        var x = startX
        while (x < size.width) {
            drawLine(LiteGraphTheme.GridMinor, Offset(x, 0f), Offset(x, size.height), strokeWidth = 1f)
            x += minorStep
        }
        var y = startY
        while (y < size.height) {
            drawLine(LiteGraphTheme.GridMinor, Offset(0f, y), Offset(size.width, y), strokeWidth = 1f)
            y += minorStep
        }
    }
    if (majorStep >= 20f) {
        val startX = ((panX % majorStep) + majorStep) % majorStep
        val startY = ((panY % majorStep) + majorStep) % majorStep
        var x = startX
        while (x < size.width) {
            drawLine(LiteGraphTheme.GridMajor, Offset(x, 0f), Offset(x, size.height), strokeWidth = 1.2f)
            x += majorStep
        }
        var y = startY
        while (y < size.height) {
            drawLine(LiteGraphTheme.GridMajor, Offset(0f, y), Offset(size.width, y), strokeWidth = 1.2f)
            y += majorStep
        }
    }
}

private fun DrawScope.drawGroups(
    state: GraphEditorState,
    textMeasurer: TextMeasurer,
    hoveredHeaderId: Int?,
    hoveredResizeId: Int?,
) {
    val z = state.zoom
    for (g in state.groups) {
        if (g.bounding.size < 4) continue
        val tl = state.worldToScreen(Offset(g.bounding[0], g.bounding[1]))
        val w = g.bounding[2] * z
        val h = g.bounding[3] * z
        if (w < 4f || h < 4f) continue

        val baseColor = LiteGraphTheme.parseHexColor(g.color, Color(0xFF3F789E))
        val isSelected = state.selectedGroupId == g.id
        val isHeaderHovered = hoveredHeaderId == g.id
        val isResizeHovered = hoveredResizeId == g.id
        val cornerR = (7f * z).coerceIn(2f, 12f)
        val headerH = (state.groupHeaderHeight(g) * z).coerceAtMost(h)

        // 1. Translucent group fill
        drawRoundRect(
            color = baseColor.copy(alpha = if (isSelected) 0.21f else 0.15f),
            topLeft = tl,
            size = Size(w, h),
            cornerRadius = CornerRadius(cornerR),
        )

        // 2. Distinct tinted title header band clipped inside group rounded shape
        val groupClipPath = Path().apply {
            addRoundRect(
                RoundRect(
                    left = tl.x,
                    top = tl.y,
                    right = tl.x + w,
                    bottom = tl.y + h,
                    cornerRadius = CornerRadius(cornerR),
                )
            )
        }
        clipPath(groupClipPath) {
            drawRect(
                color = baseColor.copy(alpha = when {
                    isSelected -> 0.48f
                    isHeaderHovered -> 0.42f
                    else -> 0.32f
                }),
                topLeft = tl,
                size = Size(w, headerH),
            )
            // Subtle bottom divider under header band
            drawLine(
                color = baseColor.copy(alpha = 0.55f),
                start = Offset(tl.x, tl.y + headerH),
                end = Offset(tl.x + w, tl.y + headerH),
                strokeWidth = 1f,
            )

            // 3. Group Title text (hidden while inline BasicTextField editor is active for this group)
            if (z >= 0.20f && state.editingGroupTitleId != g.id && w > 24f) {
                val titlePx = (g.fontSize * 0.78f * z).coerceIn(8f, 44f)
                val padX = (10f * z).coerceIn(4f, 18f)
                val maxTitleW = (w - padX * 2f).toInt().coerceAtLeast(1)
                val titleLayout = textMeasurer.measure(
                    text = g.title,
                    style = TextStyle(
                        color = Color.White.copy(alpha = 0.94f),
                        fontSize = titlePx.toSp(),
                        fontWeight = FontWeight.SemiBold,
                    ),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    constraints = Constraints(maxWidth = maxTitleW),
                )
                val textY = tl.y + ((headerH - titleLayout.size.height) * 0.5f).coerceAtLeast(1f)
                drawText(
                    textLayoutResult = titleLayout,
                    topLeft = Offset(tl.x + padX, textY),
                )

                // Subtle enclosed node count badge on right side of header when selected or hovered
                if ((isSelected || isHeaderHovered) && w > 110f * z) {
                    val count = state.nodesInsideGroup(g.id).size
                    val badgeLabel = if (count == 1) "1 node" else "$count nodes"
                    val badgePx = (10.5f * z).coerceIn(8f, 16f)
                    val badgeLayout = textMeasurer.measure(
                        text = badgeLabel,
                        style = TextStyle(
                            color = Color.White.copy(alpha = 0.78f),
                            fontSize = badgePx.toSp(),
                            fontWeight = FontWeight.Medium,
                        ),
                        maxLines = 1,
                    )
                    val bx = tl.x + w - badgeLayout.size.width - padX
                    if (bx > tl.x + padX + titleLayout.size.width + 8f) {
                        val by = tl.y + (headerH - badgeLayout.size.height) * 0.5f
                        drawText(badgeLayout, topLeft = Offset(bx, by))
                    }
                }
            }
        }

        // 4. Crisp outline border (brighter highlight when selected)
        drawRoundRect(
            color = if (isSelected) Color.White.copy(alpha = 0.85f) else baseColor.copy(alpha = 0.65f),
            topLeft = tl,
            size = Size(w, h),
            cornerRadius = CornerRadius(cornerR),
            style = Stroke(if (isSelected) 2.2f else 1.5f),
        )

        // 5. Bottom-right corner resize handle triangle (classic LiteGraph group grip)
        val gripSize = (14f * z).coerceIn(7f, 20f)
        val inset = (3f * z).coerceIn(1.5f, 5f)
        val gripPath = Path().apply {
            moveTo(tl.x + w - inset, tl.y + h - inset)
            lineTo(tl.x + w - inset, tl.y + h - inset - gripSize)
            lineTo(tl.x + w - inset - gripSize, tl.y + h - inset)
            close()
        }
        drawPath(
            path = gripPath,
            color = when {
                isResizeHovered -> Color.White.copy(alpha = 0.92f)
                isSelected -> baseColor.copy(alpha = 0.95f)
                else -> baseColor.copy(alpha = 0.58f)
            },
        )
    }
}

@Composable
private fun GroupInlineTitleEditor(
    group: ai.quirkyui.core.LiteGraphGroup,
    state: GraphEditorState,
    density: Density,
) {
    val z = state.zoom
    val tl = state.worldToScreen(Offset(group.bounding[0], group.bounding[1]))
    val wPx = (group.bounding[2] * z).coerceAtLeast(100f)
    val headerHPx = (state.groupHeaderHeight(group) * z).coerceAtLeast(24f)
    val baseColor = LiteGraphTheme.parseHexColor(group.color, Color(0xFF3F789E))

    var draft by remember(group.id) { mutableStateOf(group.title) }
    val focusRequester = remember { FocusRequester() }
    var everFocused by remember(group.id) { mutableStateOf(false) }

    LaunchedEffect(group.id) {
        runCatching { focusRequester.requestFocus() }
    }

    fun commit() {
        state.renameGroup(group.id, draft)
        state.editingGroupTitleId = null
        state.isTextInputFocused = false
        state.requestCanvasFocus()
    }

    fun cancel() {
        state.editingGroupTitleId = null
        state.isTextInputFocused = false
        state.requestCanvasFocus()
    }

    val widthDp = with(density) { (wPx - 12f).coerceAtLeast(80f).toDp() }
    val heightDp = with(density) { (headerHPx - 6f).coerceAtLeast(20f).toDp() }
    val fontSp = with(density) { (group.fontSize * 0.78f * z).coerceIn(10f, 36f).toSp() }

    Box(
        contentAlignment = Alignment.CenterStart,
        modifier = Modifier
            .offset { IntOffset((tl.x + 6f).roundToInt(), (tl.y + 3f).roundToInt()) }
            .width(widthDp)
            .height(heightDp)
            .clip(RoundedCornerShape(4.dp))
            .background(Color(0xEE181B22))
            .border(1.2.dp, baseColor, RoundedCornerShape(4.dp))
            .padding(horizontal = 6.dp),
    ) {
        BasicTextField(
            value = draft,
            onValueChange = { draft = it },
            singleLine = true,
            textStyle = TextStyle(
                color = Color.White,
                fontSize = fontSp,
                fontWeight = FontWeight.SemiBold,
            ),
            cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
            modifier = Modifier
                .fillMaxWidth()
                .focusRequester(focusRequester)
                .onFocusChanged { fs ->
                    state.isTextInputFocused = fs.isFocused
                    if (fs.isFocused) {
                        everFocused = true
                    } else if (everFocused && state.editingGroupTitleId == group.id) {
                        commit()
                    }
                }
                .onPreviewKeyEvent { ev ->
                    if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                    when (ev.key) {
                        Key.Enter -> { commit(); true }
                        Key.Escape -> { cancel(); true }
                        else -> false
                    }
                },
        )
    }
}

@Composable
private fun NodeInlineTitleEditor(
    node: UiNode,
    state: GraphEditorState,
    density: Density,
) {
    val z = state.zoom
    val tl = state.worldToScreen(Offset(node.x, node.y))
    val wPx = (node.width * z).coerceAtLeast(110f)
    val headerHPx = (HEADER_H * z).coerceAtLeast(22f)

    var draft by remember(node.id) { mutableStateOf(node.title) }
    val focusRequester = remember { FocusRequester() }
    var everFocused by remember(node.id) { mutableStateOf(false) }

    LaunchedEffect(node.id) {
        runCatching { focusRequester.requestFocus() }
    }

    fun commit() {
        state.renameNode(node.id, draft)
        state.editingNodeTitleId = null
        state.isTextInputFocused = false
        state.requestCanvasFocus()
    }

    fun cancel() {
        state.editingNodeTitleId = null
        state.isTextInputFocused = false
        state.requestCanvasFocus()
    }

    val widthDp = with(density) { (wPx - 12f).coerceAtLeast(90f).toDp() }
    val heightDp = with(density) { (headerHPx - 4f).coerceAtLeast(18f).toDp() }
    val fontSp = with(density) { (12f * z).coerceIn(9f, 22f).toSp() }

    Box(
        contentAlignment = Alignment.CenterStart,
        modifier = Modifier
            .offset { IntOffset((tl.x + 6f).roundToInt(), (tl.y + 2f).roundToInt()) }
            .width(widthDp)
            .height(heightDp)
            .clip(RoundedCornerShape(4.dp))
            .background(Color(0xF0181B22))
            .border(1.2.dp, LiteGraphTheme.AccentBlue, RoundedCornerShape(4.dp))
            .padding(horizontal = 6.dp),
    ) {
        BasicTextField(
            value = draft,
            onValueChange = { draft = it },
            singleLine = true,
            textStyle = TextStyle(
                color = Color.White,
                fontSize = fontSp,
                fontWeight = FontWeight.SemiBold,
            ),
            cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
            modifier = Modifier
                .fillMaxWidth()
                .focusRequester(focusRequester)
                .onFocusChanged { fs ->
                    state.isTextInputFocused = fs.isFocused
                    if (fs.isFocused) {
                        everFocused = true
                    } else if (everFocused && state.editingNodeTitleId == node.id) {
                        commit()
                    }
                }
                .onPreviewKeyEvent { ev ->
                    if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                    when (ev.key) {
                        Key.Enter -> { commit(); true }
                        Key.Escape -> { cancel(); true }
                        else -> false
                    }
                },
        )
    }
}

private fun DrawScope.drawLinks(state: GraphEditorState, style: ai.quirkyui.core.LinkRenderStyle) {
    val nodeById = state.nodes.associateBy { it.id }
    val wireWidth = (3.0f * state.zoom).coerceIn(1.5f, 5.0f)
    val cs = state.cutLineStartWorld
    val ce = state.cutLineEndWorld
    val cutHitIds = if (cs != null && ce != null && (cs - ce).getDistance() > 4f) {
        findLinksIntersectingSegment(state, cs, ce).toSet()
    } else emptySet()

    val hs = state.hoveredSlot
    val hoveredLinkIds: Set<Int> = if (hs != null) {
        state.links.mapNotNullTo(HashSet()) { link ->
            val matches = if (hs.isInput) {
                link.targetId == hs.nodeId && link.targetSlot == hs.slotIndex
            } else {
                link.originId == hs.nodeId && link.originSlot == hs.slotIndex
            }
            if (matches) link.id else null
        }
    } else emptySet()
    val hasHoveredWire = hoveredLinkIds.isNotEmpty()

    fun renderLink(link: ai.quirkyui.core.LiteGraphLink, isHighlighted: Boolean) {
        val origin = nodeById[link.originId] ?: return
        val target = nodeById[link.targetId] ?: return
        val p0 = state.worldToScreen(outputSlotWorldPos(origin, link.originSlot))
        val p1 = state.worldToScreen(inputSlotWorldPos(target, link.targetSlot))
        val isCutHit = link.id in cutHitIds
        val baseColor = if (isCutHit) Color(0xFFEF4444) else LiteGraphTheme.slotColor(link.type)
        val isMuted = origin.mode == 2 || target.mode == 2
        val color = when {
            isCutHit -> baseColor
            isHighlighted -> lerp(baseColor, Color.White, 0.35f)
            else -> baseColor
        }
        val alpha = when {
            isCutHit -> 1f
            isHighlighted -> 1f
            hasHoveredWire -> if (isMuted) 0.18f else 0.40f
            else -> if (isMuted) 0.35f else 0.92f
        }
        val width = when {
            isCutHit -> wireWidth + 1.2f
            isHighlighted -> wireWidth + 1.6f
            else -> wireWidth
        }
        drawWire(
            from = p0,
            to = p1,
            color = color.copy(alpha = alpha),
            strokeWidth = width,
            style = style,
            glowColor = if (isHighlighted && !isCutHit) baseColor.copy(alpha = 0.42f) else null,
        )
    }

    // Draw non-highlighted links first, then highlighted links on top so they stand out cleanly
    for (link in state.links) {
        if (link.id !in hoveredLinkIds) renderLink(link, isHighlighted = false)
    }
    if (hasHoveredWire) {
        for (link in state.links) {
            if (link.id in hoveredLinkIds) renderLink(link, isHighlighted = true)
        }
    }
}

private fun DrawScope.drawWire(
    from: Offset,
    to: Offset,
    color: Color,
    strokeWidth: Float,
    style: ai.quirkyui.core.LinkRenderStyle,
    glowColor: Color? = null,
) {
    val path = Path().apply {
        moveTo(from.x, from.y)
        when (style) {
            ai.quirkyui.core.LinkRenderStyle.LINEAR -> {
                lineTo(to.x, to.y)
            }
            ai.quirkyui.core.LinkRenderStyle.ORTHOGONAL -> {
                val dx = to.x - from.x
                if (dx >= 24f) {
                    val midX = (from.x + to.x) * 0.5f
                    lineTo(midX, from.y)
                    lineTo(midX, to.y)
                    lineTo(to.x, to.y)
                } else {
                    val stub = 22f
                    val midY = (from.y + to.y) * 0.5f
                    lineTo(from.x + stub, from.y)
                    lineTo(from.x + stub, midY)
                    lineTo(to.x - stub, midY)
                    lineTo(to.x - stub, to.y)
                    lineTo(to.x, to.y)
                }
            }
            ai.quirkyui.core.LinkRenderStyle.SPLINE -> {
                val dx = to.x - from.x
                val dist = if (dx >= 0f) {
                    (dx * 0.5f).coerceIn(14f, 160f)
                } else {
                    max(55f, abs(dx) * 0.45f)
                }
                cubicTo(
                    from.x + dist, from.y,
                    to.x - dist, to.y,
                    to.x, to.y,
                )
            }
        }
    }
    if (glowColor != null) {
        drawPath(path, glowColor, style = Stroke(width = strokeWidth + 6.5f, cap = StrokeCap.Round, join = StrokeJoin.Round))
    }
    // Classic LiteGraph dark outer halo for contrast over grid & nodes
    drawPath(path, Color(0xAA000000), style = Stroke(width = strokeWidth + 2.5f, cap = StrokeCap.Round, join = StrokeJoin.Round))
    drawPath(path, color, style = Stroke(width = strokeWidth, cap = StrokeCap.Round, join = StrokeJoin.Round))
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
private fun LiteGraphNodeView(
    node: UiNode,
    state: GraphEditorState,
    density: Density,
    snapTarget: LinkSnapTarget? = null,
) {
    val z = state.zoom
    val screenX = node.x * z + state.panX
    val screenY = node.y * z + state.panY
    val effectiveH = if (node.collapsed) HEADER_H else node.height
    val xPx = screenX.roundToInt()
    val yPx = screenY.roundToInt()

    fun Float.wDp(): Dp = with(density) { this@wDp.toDp() }
    fun Float.wSp(): TextUnit = with(density) { this@wSp.toSp() }

    val wDp = node.width.wDp()
    val hDp = effectiveH.wDp()

    val isSelected = node.id in state.selectedNodeIds
    val isExecuting = state.runningNodeId == node.id
    val isError = state.errorNodeId == node.id
    val isDropTarget = state.externalDragTargetNodeId == node.id
    val isMuted = node.mode == 2
    val isBypassed = node.mode == 4

    // Auto-load preview thumbnail for LoadImage nodes whenever their selected filename changes
    if (state.isImageLoaderNode(node)) {
        val imgName = node.widgets.firstOrNull { it.name == "image" }?.value
        LaunchedEffect(node.id, imgName) {
            if (!imgName.isNullOrBlank() && imgName != "none") {
                state.loadImagePreviewForNode(node, imgName)
            }
        }
    }

    val borderColor = when {
        isDropTarget -> LiteGraphTheme.AccentBlue
        isError || node.isMissingType -> LiteGraphTheme.NodeErrorBorder
        isExecuting -> LiteGraphTheme.NodeExecutingBorder
        isSelected -> LiteGraphTheme.NodeSelectedBorder
        else -> LiteGraphTheme.NodeBorder
    }
    val borderWidth = if (isDropTarget || isExecuting || isError || node.isMissingType) 2.5f.wDp() else if (isSelected) 1.5f.wDp() else 1f.wDp()

    val headerColor = when {
        isBypassed -> LiteGraphTheme.NodeBypassTint
        node.color != null -> LiteGraphTheme.parseHexColor(node.color, LiteGraphTheme.NodeHeaderBg)
        else -> LiteGraphTheme.NodeHeaderBg
    }
    val bodyColor = when {
        isBypassed -> LiteGraphTheme.NodeBypassTint.copy(alpha = 0.55f)
        node.bgColor != null -> LiteGraphTheme.parseHexColor(node.bgColor, LiteGraphTheme.NodeBg)
        else -> LiteGraphTheme.NodeBg
    }

    val shape = RoundedCornerShape(7f.wDp())
    val focusManager = LocalFocusManager.current
    val extraNodeHeight = (node.height - state.computeNodeMinHeight(node)).coerceAtLeast(0f)
    val multilineCount = node.widgets.count { it.type == "STRING" && it.multiline }
    val extraPerMultiline = if (multilineCount > 0 && node.livePreview == null && node.previewImages.isEmpty()) {
        extraNodeHeight / multilineCount
    } else 0f

    Box(
        modifier = Modifier
            .offset { IntOffset(xPx, yPx) }
            .graphicsLayer {
                scaleX = z
                scaleY = z
                transformOrigin = TransformOrigin(0f, 0f)
            }
            .size(wDp, hDp)
            .alpha(if (isMuted) LiteGraphTheme.NodeMuteAlpha else 1f)
            .clip(shape)
            .background(bodyColor)
            .border(borderWidth, borderColor, shape)
            .onPointerEvent(PointerEventType.Press) { event ->
                if (event.buttons.isPrimaryPressed) {
                    state.selectedGroupId = null
                    state.editingGroupTitleId = null
                    if (!event.keyboardModifiers.isShiftPressed && node.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.clear()
                    }
                    if (node.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.add(node.id)
                    }
                } else if (event.buttons.isSecondaryPressed) {
                    val pos = event.changes.firstOrNull()?.position ?: Offset.Zero
                    val screenPos = Offset(screenX + pos.x * z, screenY + pos.y * z)
                    state.contextMenu = GraphContextMenuState(screenPos, state.screenToWorld(screenPos), node.id)
                }
            }
    ) {
        Column(modifier = Modifier.fillMaxSize()) {
            // ---- LiteGraph Title Bar (draggable; double-click Subgraph header to dive in) ----
            val isSubgraph = state.isSubgraphNode(node)
            var lastHeaderTapMs by remember(node.id) { mutableStateOf(0L) }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(HEADER_H.wDp())
                    .background(headerColor)
                    .onPointerEvent(PointerEventType.Press) {
                        if (it.buttons.isPrimaryPressed) {
                            focusManager.clearFocus()
                            state.requestCanvasFocus()
                            val now = System.currentTimeMillis()
                            if (now - lastHeaderTapMs < 350L) {
                                lastHeaderTapMs = 0L
                                if (isSubgraph) {
                                    state.openSubgraph(node.type)
                                } else if (!state.isBoundaryNode(node)) {
                                    state.editingNodeTitleId = node.id
                                }
                            } else {
                                lastHeaderTapMs = now
                            }
                        }
                    }
                    .pointerInput(node.id) {
                        detectDragGestures(
                            onDragStart = {
                                focusManager.clearFocus()
                                state.requestCanvasFocus()
                                if (node.id !in state.selectedNodeIds) {
                                    state.selectedNodeIds.clear()
                                    state.selectedNodeIds.add(node.id)
                                }
                                if (!node.pinned) {
                                    state.beginUndoBatch(if (state.selectedNodeIds.size > 1) "Move nodes" else "Move node")
                                }
                            },
                            onDragEnd = {
                                if (!node.pinned) {
                                    if (state.settings.snapToGrid) {
                                        val step = state.settings.gridSize.coerceIn(5, 100).toFloat()
                                        for (sid in state.selectedNodeIds) {
                                            state.nodes.firstOrNull { it.id == sid && !it.pinned }?.let {
                                                it.x = (it.x / step).roundToInt() * step
                                                it.y = (it.y / step).roundToInt() * step
                                            }
                                        }
                                    }
                                    state.endUndoBatch()
                                }
                            },
                            onDragCancel = {
                                if (!node.pinned) state.endUndoBatch()
                            },
                            onDrag = { change, dragAmount ->
                                change.consume()
                                if (node.pinned) return@detectDragGestures
                                // Inside graphicsLayer(scaleX = z, scaleY = z), dragAmount is already in world coords
                                for (sid in state.selectedNodeIds) {
                                    state.nodes.firstOrNull { it.id == sid && !it.pinned }?.let {
                                        it.x += dragAmount.x
                                        it.y += dragAmount.y
                                    }
                                }
                            },
                        )
                    }
                    .padding(horizontal = 6f.wDp())
            ) {
                // Classic LiteGraph collapse dot
                val dotColor = when {
                    isExecuting -> LiteGraphTheme.NodeExecutingBorder
                    isError -> LiteGraphTheme.NodeErrorBorder
                    isSubgraph -> Color(0xFF38BDF8)
                    isBypassed -> Color(0xFFB388FF)
                    else -> Color(0xFF777777)
                }
                Box(
                    modifier = Modifier
                        .size(9f.wDp())
                        .clip(CircleShape)
                        .background(dotColor)
                        .clickable { state.toggleCollapseNode(node.id) }
                )
                Spacer(Modifier.width(6f.wDp()))
                val titleFont = 12f.wSp()
                Text(
                    text = buildString {
                        append(node.title)
                        if (isBypassed) append(" [BYPASS]")
                        if (isMuted) append(" [MUTED]")
                    },
                    color = LiteGraphTheme.TextPrimary,
                    fontSize = titleFont,
                    lineHeight = titleFont * 1.15f,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                if (node.isMissingType) {
                    Text(
                        text = "MISSING",
                        color = Color(0xFFFCA5A5),
                        fontSize = 8.5f.wSp(),
                        lineHeight = 10f.wSp(),
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(Color(0xFF5C1919))
                            .padding(horizontal = 4f.wDp(), vertical = 1f.wDp()),
                    )
                    Spacer(Modifier.width(4f.wDp()))
                }
                if (node.pinned) {
                    Text(
                        text = "PIN",
                        color = Color(0xFFFBBF24),
                        fontSize = 8.5f.wSp(),
                        lineHeight = 10f.wSp(),
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(Color(0xFF423111))
                            .padding(horizontal = 4f.wDp(), vertical = 1f.wDp()),
                    )
                    Spacer(Modifier.width(4f.wDp()))
                }
                if (!state.isBoundaryNode(node) && (node.lastExecCached || node.lastExecMs != null)) {
                    val badgeLabel = if (node.lastExecCached) {
                        "CACHED"
                    } else {
                        val ms = node.lastExecMs ?: 0L
                        if (ms >= 1000L) "%.1fs".format(ms / 1000.0) else "${ms}ms"
                    }
                    val badgeFg = if (node.lastExecCached) Color(0xFF93C5FD) else Color(0xFF86EFAC)
                    val badgeBg = if (node.lastExecCached) Color(0xFF172C46) else Color(0xFF143524)
                    Text(
                        text = badgeLabel,
                        color = badgeFg,
                        fontSize = 8.5f.wSp(),
                        lineHeight = 10f.wSp(),
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(badgeBg)
                            .padding(horizontal = 4f.wDp(), vertical = 1f.wDp()),
                    )
                    Spacer(Modifier.width(4f.wDp()))
                }
                if (isSubgraph) {
                    Text(
                        text = "✎",
                        color = Color(0xFF7DD3FC).copy(alpha = 0.85f),
                        fontSize = 9.5f.wSp(),
                        lineHeight = 11f.wSp(),
                        modifier = Modifier
                            .clip(RoundedCornerShape(3f.wDp()))
                            .clickable {
                                state.selectedNodeIds.clear()
                                state.selectedNodeIds.add(node.id)
                                state.editingNodeTitleId = node.id
                            }
                            .padding(horizontal = 3f.wDp(), vertical = 1f.wDp()),
                    )
                    Spacer(Modifier.width(2f.wDp()))
                    Text(
                        text = "SG",
                        color = Color(0xFF38BDF8),
                        fontSize = 9.5f.wSp(),
                        lineHeight = 11f.wSp(),
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(Color(0xFF153447))
                            .clickable { state.openSubgraph(node.type) }
                            .padding(horizontal = 4f.wDp(), vertical = 1f.wDp()),
                    )
                    Spacer(Modifier.width(4f.wDp()))
                }
                if (state.isBoundaryNode(node)) {
                    val isSubIn = node.type == "SubgraphInput"
                    val badgeColor = if (isSubIn) Color(0xFF38BDF8) else Color(0xFFD8B4FE)
                    Text(
                        text = "+ Add",
                        color = badgeColor,
                        fontSize = 9.5f.wSp(),
                        lineHeight = 11f.wSp(),
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(badgeColor.copy(alpha = 0.16f))
                            .border(0.75f.wDp(), badgeColor.copy(alpha = 0.45f), RoundedCornerShape(3f.wDp()))
                            .clickable {
                                if (isSubIn) state.addSubgraphInput() else state.addSubgraphOutput()
                            }
                            .padding(horizontal = 5f.wDp(), vertical = 1.5f.wDp()),
                    )
                } else if (state.settings.showNodeIds) {
                    val idFont = 10f.wSp()
                    Text(
                        text = "#${node.id}",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = idFont,
                        lineHeight = idFont * 1.15f,
                    )
                }
            }

            if (!node.collapsed) {
                // ---- Typed Input & Output Slots ----
                val slotRows = max(node.inputs.size, node.outputs.size)
                val rowHDp = SLOT_ROW_H.wDp()
                val slotDotDp = (SLOT_RADIUS * 2f).wDp()
                val slotFont = 11f.wSp()

                Spacer(Modifier.height(3f.wDp()))
                val isBoundary = state.isBoundaryNode(node)
                val isSubgraphInNode = node.type == "SubgraphInput"
                val isSubgraphOutNode = node.type == "SubgraphOutput"
                val realBoundaryCount = when {
                    isSubgraphInNode -> node.outputs.count { !it.isAddPlaceholder }
                    isSubgraphOutNode -> node.inputs.count { !it.isAddPlaceholder }
                    else -> 0
                }
                var editingBoundaryRow by remember(node.id) { mutableStateOf<Int?>(null) }

                for (row in 0 until slotRows) {
                    val inSlot = node.inputs.getOrNull(row)
                    val outSlot = node.outputs.getOrNull(row)
                    val activeDrag = state.draggingLink
                    val isEditingThisRow = isBoundary && editingBoundaryRow == row

                    if (isEditingThisRow && z >= 0.35f) {
                        val slot = if (isSubgraphInNode) outSlot else inSlot
                        if (slot != null && !slot.isAddPlaceholder) {
                            var nameDraft by remember(node.id, row, slot.name) { mutableStateOf(slot.name) }
                            var typeExpanded by remember(node.id, row) { mutableStateOf(false) }
                            val boundaryFocusRequester = remember(node.id, row) { FocusRequester() }
                            LaunchedEffect(node.id, row) {
                                runCatching { boundaryFocusRequester.requestFocus() }
                            }
                            val col = LiteGraphTheme.slotColor(slot.type)

                            fun commitRename() {
                                if (nameDraft.isNotBlank() && nameDraft.trim() != slot.name) {
                                    if (isSubgraphInNode) state.renameSubgraphInput(row, nameDraft)
                                    else state.renameSubgraphOutput(row, nameDraft)
                                }
                                editingBoundaryRow = null
                                state.isTextInputFocused = false
                                state.requestCanvasFocus()
                            }

                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(3f.wDp()),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(rowHDp)
                                    .background(Color(0xFF1A2433))
                                    .padding(horizontal = 5f.wDp()),
                            ) {
                                Box(
                                    contentAlignment = Alignment.CenterStart,
                                    modifier = Modifier
                                        .weight(1f)
                                        .height(18f.wDp())
                                        .clip(RoundedCornerShape(3f.wDp()))
                                        .background(LiteGraphTheme.WidgetBg)
                                        .border(0.75f.wDp(), LiteGraphTheme.AccentBlue, RoundedCornerShape(3f.wDp()))
                                        .padding(horizontal = 4f.wDp()),
                                ) {
                                    BasicTextField(
                                        value = nameDraft,
                                        onValueChange = { nameDraft = it },
                                        singleLine = true,
                                        textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 10f.wSp(), lineHeight = 12f.wSp()),
                                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .focusRequester(boundaryFocusRequester)
                                            .onFocusChanged { state.isTextInputFocused = it.isFocused }
                                            .onPreviewKeyEvent { ev ->
                                                if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                                                when (ev.key) {
                                                    Key.Enter -> { commitRename(); true }
                                                    Key.Escape -> {
                                                        editingBoundaryRow = null
                                                        state.isTextInputFocused = false
                                                        state.requestCanvasFocus()
                                                        true
                                                    }
                                                    else -> false
                                                }
                                            },
                                    )
                                }
                                Box {
                                    Text(
                                        text = slot.type,
                                        color = col,
                                        fontSize = 8.5f.wSp(),
                                        lineHeight = 10f.wSp(),
                                        fontFamily = FontFamily.Monospace,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(3f.wDp()))
                                            .background(col.copy(alpha = 0.18f))
                                            .border(0.75f.wDp(), col.copy(alpha = 0.5f), RoundedCornerShape(3f.wDp()))
                                            .clickable { typeExpanded = true }
                                            .padding(horizontal = 4f.wDp(), vertical = 2f.wDp()),
                                    )
                                    LiteGraphOptionMenu(
                                        expanded = typeExpanded,
                                        options = (SUBGRAPH_SLOT_TYPES + slot.type).distinct(),
                                        selectedOption = slot.type,
                                        onSelect = { nextType ->
                                            if (isSubgraphInNode) state.changeSubgraphInputType(row, nextType)
                                            else state.changeSubgraphOutputType(row, nextType)
                                        },
                                        onDismiss = { typeExpanded = false },
                                        offset = IntOffset(0, (20f * z).roundToInt()),
                                        anchorWidth = (128f * z).coerceIn(105f, 190f).dp,
                                        placeholder = "Type...",
                                    )
                                }
                                Text(
                                    text = "✓",
                                    color = LiteGraphTheme.AccentGreen,
                                    fontSize = 10.5f.wSp(),
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier
                                        .clickable { commitRename() }
                                        .padding(horizontal = 2f.wDp()),
                                )
                            }
                            continue
                        }
                    }

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.fillMaxWidth().height(rowHDp),
                    ) {
                        // Inline controls on the LEFT of Subgraph Inputs (doesn't touch wire-drag area on the right!)
                        if (isSubgraphInNode && outSlot != null && !outSlot.isAddPlaceholder && z >= 0.40f) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(2f.wDp()),
                                modifier = Modifier.padding(start = 5f.wDp()),
                            ) {
                                Text(
                                    text = "✕",
                                    color = LiteGraphTheme.AccentRed.copy(alpha = 0.85f),
                                    fontSize = 9f.wSp(),
                                    lineHeight = 10f.wSp(),
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(2f.wDp()))
                                        .clickable {
                                            editingBoundaryRow = null
                                            state.removeSubgraphInput(row)
                                        }
                                        .padding(horizontal = 2f.wDp(), vertical = 2f.wDp()),
                                )
                                Text(
                                    text = "▲",
                                    color = if (row > 0) LiteGraphTheme.TextSecondary else LiteGraphTheme.TextSecondary.copy(alpha = 0.25f),
                                    fontSize = 8f.wSp(),
                                    lineHeight = 9f.wSp(),
                                    modifier = Modifier
                                        .clickable(enabled = row > 0) { state.moveSubgraphInput(row, row - 1) }
                                        .padding(horizontal = 1.5f.wDp(), vertical = 2f.wDp()),
                                )
                                Text(
                                    text = "▼",
                                    color = if (row < realBoundaryCount - 1) LiteGraphTheme.TextSecondary else LiteGraphTheme.TextSecondary.copy(alpha = 0.25f),
                                    fontSize = 8f.wSp(),
                                    lineHeight = 9f.wSp(),
                                    modifier = Modifier
                                        .clickable(enabled = row < realBoundaryCount - 1) { state.moveSubgraphInput(row, row + 1) }
                                        .padding(horizontal = 1.5f.wDp(), vertical = 2f.wDp()),
                                )
                                Text(
                                    text = "✎",
                                    color = Color(0xFF7DD3FC).copy(alpha = 0.85f),
                                    fontSize = 9.5f.wSp(),
                                    lineHeight = 10f.wSp(),
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(2f.wDp()))
                                        .clickable { editingBoundaryRow = row }
                                        .padding(horizontal = 2f.wDp(), vertical = 1f.wDp()),
                                )
                            }
                        }

                        // Input slot (left): generous full-row-height hitbox spanning node edge + dot + label
                        if (inSlot != null) {
                            val isPlaceholder = inSlot.isAddPlaceholder
                            val isOptional = inSlot.isOptional && !isPlaceholder
                            val col = if (isPlaceholder) Color(0xFF94A3B8) else LiteGraphTheme.slotColor(inSlot.type)
                            val connected = inSlot.linkId != null
                            val isSnapped = snapTarget != null &&
                                snapTarget.isInput &&
                                snapTarget.nodeId == node.id &&
                                snapTarget.slotIndex == row
                            val isDimmed = activeDrag != null &&
                                activeDrag.fromNodeId != node.id &&
                                (!activeDrag.isFromOutput || !state.isCompatibleSlotType(activeDrag.type, inSlot.type))
                            var slotHovered by remember(node.id, row, inSlot.name) { mutableStateOf(false) }

                            val maxSlotW = when {
                                outSlot != null -> (node.width * 0.48f).wDp()
                                isSubgraphOutNode && !isPlaceholder -> (node.width - 74f).coerceAtLeast(80f).wDp()
                                else -> (node.width * 0.85f).wDp()
                            }
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier
                                    .fillMaxHeight()
                                    .widthIn(min = if (outSlot != null) 66f.wDp() else 84f.wDp(), max = maxSlotW)
                                    .clip(RoundedCornerShape(topEnd = 4f.wDp(), bottomEnd = 4f.wDp()))
                                    .background(
                                        when {
                                            isSnapped -> (if (isPlaceholder) LiteGraphTheme.AccentBlue else col).copy(alpha = 0.28f)
                                            slotHovered -> col.copy(alpha = 0.14f)
                                            else -> Color.Transparent
                                        }
                                    )
                                    .pointerHoverIcon(PointerIcon(Cursor(Cursor.HAND_CURSOR)))
                                    .onPointerEvent(PointerEventType.Enter) {
                                        slotHovered = true
                                        state.hoveredSlot = GraphEditorState.HoveredSlotRef(node.id, row, isInput = true)
                                        val convertHint = if (inSlot.fromWidget) "Alt+click to convert to widget" else null
                                        val baseTip = when {
                                            inSlot.tooltip != null && isOptional -> "${inSlot.name} (optional): ${inSlot.tooltip}"
                                            inSlot.tooltip != null -> "${inSlot.name}: ${inSlot.tooltip}"
                                            isOptional -> "${inSlot.name} (optional)"
                                            else -> null
                                        }
                                        val tipText = when {
                                            baseTip != null && convertHint != null -> "$baseTip • $convertHint"
                                            baseTip != null -> baseTip
                                            convertHint != null -> "${inSlot.name} ($convertHint)"
                                            else -> null
                                        }
                                        if (tipText != null) {
                                            state.hoveredTooltipText = tipText
                                            state.hoveredTooltipScreenPos = state.lastPointerScreenPos
                                        }
                                    }
                                    .onPointerEvent(PointerEventType.Exit) {
                                        slotHovered = false
                                        if (state.hoveredSlot == GraphEditorState.HoveredSlotRef(node.id, row, isInput = true)) {
                                            state.hoveredSlot = null
                                        }
                                        if (inSlot.tooltip != null || isOptional || inSlot.fromWidget) state.hoveredTooltipText = null
                                    }
                                    .onPointerEvent(PointerEventType.Press) { e ->
                                        if (state.hoveredSlot == GraphEditorState.HoveredSlotRef(node.id, row, isInput = true)) {
                                            state.hoveredSlot = null
                                        }
                                        if (inSlot.fromWidget &&
                                            ((e.buttons.isPrimaryPressed && e.keyboardModifiers.isAltPressed) || e.buttons.isTertiaryPressed)
                                        ) {
                                            e.changes.forEach { it.consume() }
                                            state.hoveredTooltipText = null
                                            state.convertInputToWidget(node.id, inSlot.name)
                                        } else if (e.buttons.isPrimaryPressed) {
                                            e.changes.forEach { it.consume() }
                                            startDraggingFromSlot(state, node, row, isInput = true)
                                        }
                                    }
                                    .padding(start = 4f.wDp(), end = 10f.wDp())
                                    .alpha(if (isDimmed) 0.42f else if (isPlaceholder && !slotHovered && !isSnapped) 0.72f else 1f),
                            ) {
                                val dotSize = if (isSnapped || slotHovered) (SLOT_RADIUS * 2.35f).wDp() else slotDotDp
                                val drawDashedOptional = isOptional && !connected && !isSnapped
                                Box(
                                    contentAlignment = Alignment.Center,
                                    modifier = Modifier
                                        .size(dotSize)
                                        .then(
                                            if (drawDashedOptional) {
                                                Modifier.drawBehind {
                                                    val strokePx = 1.25f.wDp().toPx()
                                                    val r = (size.minDimension - strokePx) * 0.5f
                                                    drawCircle(
                                                        color = LiteGraphTheme.NodeHeaderBg,
                                                        radius = r,
                                                    )
                                                    drawCircle(
                                                        color = col.copy(alpha = if (slotHovered) 0.92f else 0.62f),
                                                        radius = r,
                                                        style = Stroke(
                                                            width = strokePx,
                                                            pathEffect = PathEffect.dashPathEffect(
                                                                floatArrayOf(2.4f.wDp().toPx(), 1.9f.wDp().toPx()),
                                                                0f,
                                                            ),
                                                        ),
                                                    )
                                                }
                                            } else {
                                                Modifier
                                                    .clip(CircleShape)
                                                    .background(
                                                        when {
                                                            isSnapped -> if (isPlaceholder) LiteGraphTheme.AccentBlue else col
                                                            connected -> col
                                                            isPlaceholder -> LiteGraphTheme.NodeHeaderBg
                                                            else -> col.copy(alpha = 0.22f)
                                                        }
                                                    )
                                                    .border(
                                                        if (isSnapped) 2f.wDp() else 1.5f.wDp(),
                                                        if (isSnapped) Color.White else col,
                                                        CircleShape,
                                                    )
                                            }
                                        )
                                ) {
                                    if (isPlaceholder) {
                                        Text(
                                            "+",
                                            color = if (isSnapped) Color.White else col,
                                            fontSize = 8.5f.wSp(),
                                            lineHeight = 9f.wSp(),
                                            fontWeight = FontWeight.Bold,
                                        )
                                    }
                                }
                                Spacer(Modifier.width(5f.wDp()))
                                Text(
                                    text = inSlot.name,
                                    color = when {
                                        isSnapped -> Color.White
                                        isPlaceholder -> LiteGraphTheme.TextSecondary
                                        isOptional && !connected && !slotHovered -> LiteGraphTheme.TextSecondary
                                        else -> LiteGraphTheme.TextPrimary
                                    },
                                    fontSize = slotFont,
                                    lineHeight = slotFont * 1.15f,
                                    fontStyle = if (isOptional) FontStyle.Italic else FontStyle.Normal,
                                    fontWeight = if (isSnapped) FontWeight.SemiBold else FontWeight.Normal,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }

                        Spacer(Modifier.weight(1f))

                        // Inline controls on the RIGHT of Subgraph Outputs (doesn't touch wire-drag area on the left!)
                        if (isSubgraphOutNode && inSlot != null && !inSlot.isAddPlaceholder && z >= 0.40f) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(2f.wDp()),
                                modifier = Modifier.padding(end = 5f.wDp()),
                            ) {
                                Text(
                                    text = "✎",
                                    color = Color(0xFFD8B4FE).copy(alpha = 0.85f),
                                    fontSize = 9.5f.wSp(),
                                    lineHeight = 10f.wSp(),
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(2f.wDp()))
                                        .clickable { editingBoundaryRow = row }
                                        .padding(horizontal = 2f.wDp(), vertical = 1f.wDp()),
                                )
                                Text(
                                    text = "▲",
                                    color = if (row > 0) LiteGraphTheme.TextSecondary else LiteGraphTheme.TextSecondary.copy(alpha = 0.25f),
                                    fontSize = 8f.wSp(),
                                    lineHeight = 9f.wSp(),
                                    modifier = Modifier
                                        .clickable(enabled = row > 0) { state.moveSubgraphOutput(row, row - 1) }
                                        .padding(horizontal = 1.5f.wDp(), vertical = 2f.wDp()),
                                )
                                Text(
                                    text = "▼",
                                    color = if (row < realBoundaryCount - 1) LiteGraphTheme.TextSecondary else LiteGraphTheme.TextSecondary.copy(alpha = 0.25f),
                                    fontSize = 8f.wSp(),
                                    lineHeight = 9f.wSp(),
                                    modifier = Modifier
                                        .clickable(enabled = row < realBoundaryCount - 1) { state.moveSubgraphOutput(row, row + 1) }
                                        .padding(horizontal = 1.5f.wDp(), vertical = 2f.wDp()),
                                )
                                Text(
                                    text = "✕",
                                    color = LiteGraphTheme.AccentRed.copy(alpha = 0.85f),
                                    fontSize = 9f.wSp(),
                                    lineHeight = 10f.wSp(),
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(2f.wDp()))
                                        .clickable {
                                            editingBoundaryRow = null
                                            state.removeSubgraphOutput(row)
                                        }
                                        .padding(horizontal = 2f.wDp(), vertical = 2f.wDp()),
                                )
                            }
                        }

                        // Output slot (right): generous full-row-height hitbox spanning label + dot + node edge
                        if (outSlot != null) {
                            val isPlaceholder = outSlot.isAddPlaceholder
                            val col = if (isPlaceholder) Color(0xFF94A3B8) else LiteGraphTheme.slotColor(outSlot.type)
                            val hasLinks = !isPlaceholder && state.links.any { it.originId == node.id && it.originSlot == row }
                            val isSnapped = snapTarget != null &&
                                !snapTarget.isInput &&
                                snapTarget.nodeId == node.id &&
                                snapTarget.slotIndex == row
                            val isDimmed = activeDrag != null &&
                                activeDrag.fromNodeId != node.id &&
                                (activeDrag.isFromOutput || !state.isCompatibleSlotType(outSlot.type, activeDrag.type))
                            var slotHovered by remember(node.id, row, outSlot.name) { mutableStateOf(false) }

                            val maxSlotW = when {
                                inSlot != null -> (node.width * 0.48f).wDp()
                                isSubgraphInNode && !isPlaceholder -> (node.width - 74f).coerceAtLeast(80f).wDp()
                                else -> (node.width * 0.85f).wDp()
                            }
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.End,
                                modifier = Modifier
                                    .fillMaxHeight()
                                    .widthIn(min = if (inSlot != null) 66f.wDp() else 84f.wDp(), max = maxSlotW)
                                    .clip(RoundedCornerShape(topStart = 4f.wDp(), bottomStart = 4f.wDp()))
                                    .background(
                                        when {
                                            isSnapped -> (if (isPlaceholder) LiteGraphTheme.AccentBlue else col).copy(alpha = 0.28f)
                                            slotHovered -> col.copy(alpha = 0.14f)
                                            else -> Color.Transparent
                                        }
                                    )
                                    .pointerHoverIcon(PointerIcon(Cursor(Cursor.HAND_CURSOR)))
                                    .onPointerEvent(PointerEventType.Enter) {
                                        slotHovered = true
                                        state.hoveredSlot = GraphEditorState.HoveredSlotRef(node.id, row, isInput = false)
                                        outSlot.tooltip?.let { tip ->
                                            state.hoveredTooltipText = "${outSlot.name}: $tip"
                                            state.hoveredTooltipScreenPos = state.lastPointerScreenPos
                                        }
                                    }
                                    .onPointerEvent(PointerEventType.Exit) {
                                        slotHovered = false
                                        if (state.hoveredSlot == GraphEditorState.HoveredSlotRef(node.id, row, isInput = false)) {
                                            state.hoveredSlot = null
                                        }
                                        if (outSlot.tooltip != null) state.hoveredTooltipText = null
                                    }
                                    .onPointerEvent(PointerEventType.Press) { e ->
                                        if (state.hoveredSlot == GraphEditorState.HoveredSlotRef(node.id, row, isInput = false)) {
                                            state.hoveredSlot = null
                                        }
                                        if (e.buttons.isPrimaryPressed) {
                                            e.changes.forEach { it.consume() }
                                            startDraggingFromSlot(state, node, row, isInput = false)
                                        }
                                    }
                                    .padding(start = 10f.wDp(), end = 4f.wDp())
                                    .alpha(if (isDimmed) 0.42f else if (isPlaceholder && !slotHovered && !isSnapped) 0.72f else 1f),
                            ) {
                                Text(
                                    text = outSlot.name,
                                    color = when {
                                        isSnapped -> Color.White
                                        isPlaceholder -> LiteGraphTheme.TextSecondary
                                        else -> LiteGraphTheme.TextPrimary
                                    },
                                    fontSize = slotFont,
                                    lineHeight = slotFont * 1.15f,
                                    fontWeight = if (isSnapped) FontWeight.SemiBold else FontWeight.Normal,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                Spacer(Modifier.width(5f.wDp()))
                                val dotSize = if (isSnapped || slotHovered) (SLOT_RADIUS * 2.35f).wDp() else slotDotDp
                                Box(
                                    contentAlignment = Alignment.Center,
                                    modifier = Modifier
                                        .size(dotSize)
                                        .clip(CircleShape)
                                        .background(
                                            when {
                                                isSnapped -> if (isPlaceholder) LiteGraphTheme.AccentBlue else col
                                                hasLinks -> col
                                                else -> LiteGraphTheme.NodeHeaderBg
                                            }
                                        )
                                        .border(
                                            if (isSnapped) 2f.wDp() else 1.5f.wDp(),
                                            if (isSnapped) Color.White else col,
                                            CircleShape,
                                        )
                                ) {
                                    if (isPlaceholder) {
                                        Text(
                                            "+",
                                            color = if (isSnapped) Color.White else col,
                                            fontSize = 8.5f.wSp(),
                                            lineHeight = 9f.wSp(),
                                            fontWeight = FontWeight.Bold,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                // ---- Inline LiteGraph Widgets ----
                @Suppress("UNUSED_VARIABLE")
                val extRev = state.frontendExtensions.revision
                val customRenderer = state.frontendExtensions.rendererFor(node.type)
                val hiddenWidgets = customRenderer?.hiddenWidgetNames(node).orEmpty()
                val visibleWidgets = node.widgets.filter { w ->
                    !w.isConvertedToInput && w.name !in hiddenWidgets
                }
                if (z >= 0.30f && visibleWidgets.isNotEmpty()) {
                    Column(
                        verticalArrangement = Arrangement.spacedBy(4f.wDp()),
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 8f.wDp(), vertical = 4f.wDp()),
                    ) {
                        val widgetRenderCtx = NodeRenderContext(
                            node = node,
                            state = state,
                            zoom = z,
                            density = density,
                            extraMultilineHeight = extraPerMultiline,
                        )
                        for (widget in visibleWidgets) {
                            val isWidgetSnapped = snapTarget != null &&
                                snapTarget.nodeId == node.id &&
                                snapTarget.widgetName == widget.name
                            val widgetSnapColor = LiteGraphTheme.slotColor(widget.type)
                            val customWidget = state.frontendExtensions.customWidgetFor(node, widget)
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .then(
                                        if (isWidgetSnapped) {
                                            Modifier
                                                .clip(RoundedCornerShape(4f.wDp()))
                                                .background(widgetSnapColor.copy(alpha = 0.22f))
                                                .border(1.5f.wDp(), widgetSnapColor, RoundedCornerShape(4f.wDp()))
                                        } else {
                                            Modifier
                                        }
                                    )
                                    .onPointerEvent(PointerEventType.Press) { e ->
                                        if ((e.buttons.isPrimaryPressed && e.keyboardModifiers.isAltPressed) || e.buttons.isTertiaryPressed) {
                                            e.changes.forEach { it.consume() }
                                            state.convertWidgetToInput(node.id, widget.name)
                                        }
                                    },
                            ) {
                                if (customWidget != null) {
                                    customWidget.RenderWidget(node, widget, widgetRenderCtx, Modifier.fillMaxWidth())
                                } else {
                                    LiteGraphWidgetRow(
                                        node = node,
                                        widget = widget,
                                        nodeWidth = node.width,
                                        zoom = z,
                                        density = density,
                                        state = state,
                                        extraMultilineHeight = extraPerMultiline,
                                    )
                                }
                            }
                        }
                    }
                }

                // ---- Custom Frontend Extension Node Body (Built-in & Plugin QuirkyUiExtensions) ----
                if (customRenderer != null && z >= 0.30f) {
                    customRenderer.RenderBody(
                        ctx = NodeRenderContext(
                            node = node,
                            state = state,
                            zoom = z,
                            density = density,
                            extraMultilineHeight = extraPerMultiline,
                        ),
                        modifier = Modifier.fillMaxWidth().weight(1f, fill = false),
                    )
                }

                // ---- Live Latent Preview OR Generated Output Image Thumbnail(s) ----
                val suppressDefaultPreview = customRenderer?.suppressesDefaultPreview(node) == true
                val liveBmp = if (suppressDefaultPreview) null else node.livePreview
                val galleryBmps = if (suppressDefaultPreview || liveBmp != null) emptyList() else node.previewImages
                if (liveBmp != null || galleryBmps.size == 1) {
                    val displayBmp = liveBmp ?: galleryBmps[0]
                    val hasMask = state.hasMaskApplied(node)
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f, fill = true)
                            .padding(6f.wDp())
                            .clip(RoundedCornerShape(4f.wDp()))
                            .background(Color(0xFF17191E))
                            .clickable { state.lightboxBitmap = displayBmp }
                    ) {
                        if (hasMask) {
                            Canvas(modifier = Modifier.fillMaxSize()) {
                                val cell = 10f
                                val cols = ceil(size.width / cell).toInt().coerceAtMost(80)
                                val rows = ceil(size.height / cell).toInt().coerceAtMost(80)
                                val sx = size.width / cols.coerceAtLeast(1)
                                val sy = size.height / rows.coerceAtLeast(1)
                                for (r in 0 until rows) {
                                    for (c in 0 until cols) {
                                        if ((r + c) and 1 == 0) {
                                            drawRect(
                                                color = Color(0xFF282C36),
                                                topLeft = Offset(c * sx, r * sy),
                                                size = Size(sx + 0.5f, sy + 0.5f),
                                            )
                                        }
                                    }
                                }
                            }
                        }
                        Image(
                            bitmap = displayBmp,
                            contentDescription = "Node preview",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxSize(),
                        )
                        if (hasMask && z >= 0.35f) {
                            Box(
                                modifier = Modifier
                                    .align(Alignment.TopStart)
                                    .padding(4f.wDp())
                                    .clip(RoundedCornerShape(3f.wDp()))
                                    .background(Color(0xCCEF4444))
                                    .padding(horizontal = 4f.wDp(), vertical = 1f.wDp()),
                            ) {
                                Text(
                                    text = "MASK",
                                    color = Color.White,
                                    fontSize = 8.5f.wSp(),
                                    lineHeight = 10f.wSp(),
                                    fontWeight = FontWeight.Bold,
                                )
                            }
                        }
                    }
                } else if (galleryBmps.size > 1) {
                    val cols = ceil(kotlin.math.sqrt(galleryBmps.size.toDouble())).toInt().coerceAtLeast(2)
                    val rows = (galleryBmps.size + cols - 1) / cols
                    val gap = 2f.wDp()
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f, fill = true)
                            .padding(6f.wDp())
                            .clip(RoundedCornerShape(4f.wDp()))
                            .background(Color(0xFF17191E))
                            .padding(gap),
                        verticalArrangement = Arrangement.spacedBy(gap),
                    ) {
                        for (r in 0 until rows) {
                            Row(
                                modifier = Modifier.fillMaxWidth().weight(1f),
                                horizontalArrangement = Arrangement.spacedBy(gap),
                            ) {
                                for (c in 0 until cols) {
                                    val idx = r * cols + c
                                    if (idx < galleryBmps.size) {
                                        val tileBmp = galleryBmps[idx]
                                        Box(
                                            modifier = Modifier
                                                .weight(1f)
                                                .fillMaxHeight()
                                                .clip(RoundedCornerShape(2f.wDp()))
                                                .background(Color(0xFF111318))
                                                .clickable { state.lightboxBitmap = tileBmp },
                                        ) {
                                            Image(
                                                bitmap = tileBmp,
                                                contentDescription = "Preview ${idx + 1}/${galleryBmps.size}",
                                                contentScale = ContentScale.Fit,
                                                modifier = Modifier.fillMaxSize(),
                                            )
                                        }
                                    } else {
                                        Spacer(modifier = Modifier.weight(1f))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Live execution step progress bar overlaid on bottom edge of header (zero layout shift!) ----
        if (isExecuting && state.progressMax > 0) {
            val frac = (state.progressValue.toFloat() / state.progressMax.toFloat()).coerceIn(0f, 1f)
            Box(
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .offset(y = (HEADER_H - 3f).wDp())
                    .fillMaxWidth()
                    .height(3f.wDp())
                    .background(Color(0xFF143314))
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxHeight()
                        .fillMaxWidth(frac)
                        .background(LiteGraphTheme.NodeExecutingBorder)
                )
            }
        }

        // ---- Classic LiteGraph bottom-right resize grip ----
        if (!node.collapsed) {
            Box(
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .size(14f.wDp())
                    .pointerHoverIcon(PointerIcon(Cursor(Cursor.SE_RESIZE_CURSOR)))
                    .pointerInput(node.id) {
                        detectDragGestures(
                            onDragStart = {
                                focusManager.clearFocus()
                                state.requestCanvasFocus()
                                if (node.id !in state.selectedNodeIds) {
                                    state.selectedNodeIds.clear()
                                    state.selectedNodeIds.add(node.id)
                                }
                                state.beginUndoBatch("Resize node")
                            },
                            onDragEnd = {
                                state.endUndoBatch()
                            },
                            onDragCancel = {
                                state.endUndoBatch()
                            },
                            onDrag = { change, dragAmount ->
                                change.consume()
                                val minW = state.frontendExtensions.rendererFor(node.type)?.minWidth(node)
                                    ?: state.frontendExtensions.virtualNode(node.type)?.minWidth
                                    ?: 180f
                                val minH = state.computeNodeMinHeight(node)
                                // Inside graphicsLayer(scaleX = z, scaleY = z), dragAmount is already in world coords
                                node.width = (node.width + dragAmount.x).coerceAtLeast(minW)
                                node.height = (node.height + dragAmount.y).coerceAtLeast(minH)
                            },
                        )
                    }
            ) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val pad = 3f
                    val tri = Path().apply {
                        moveTo(size.width - pad, size.height - pad)
                        lineTo(size.width - pad, pad + 3f)
                        lineTo(pad + 3f, size.height - pad)
                        close()
                    }
                    drawPath(tri, Color(0x669AA0AE))
                }
            }
        }
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
private fun LiteGraphWidgetRow(
    node: UiNode,
    widget: UiWidget,
    nodeWidth: Float,
    zoom: Float,
    density: Density,
    state: GraphEditorState,
    extraMultilineHeight: Float = 0f,
) {
    fun Float.wDp(): Dp = with(density) { this@wDp.toDp() }
    fun Float.wSp(): TextUnit = with(density) { this@wSp.toSp() }

    val fontSp = 11f.wSp()
    val lineH = fontSp * 1.15f
    val rowH = 23f.wDp()
    val pillShape = RoundedCornerShape(9f.wDp())
    val borderW = 1f.wDp()
    val popupOffset = IntOffset(0, (25f * zoom).roundToInt())
    val scaledWidgetWidth = ((nodeWidth - 16f) * zoom).coerceAtLeast(156f).wDp()

    when {
        widget.type == "COMBO" -> {
            var expanded by remember { mutableStateOf(false) }
            Box(modifier = Modifier.fillMaxWidth()) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(rowH)
                        .clip(pillShape)
                        .background(LiteGraphTheme.WidgetBg)
                        .border(borderW, LiteGraphTheme.WidgetBorder, pillShape)
                        .clickable { expanded = true }
                        .padding(horizontal = 8f.wDp()),
                ) {
                    Text(widget.name, color = LiteGraphTheme.TextSecondary, fontSize = fontSp, lineHeight = lineH, maxLines = 1)
                    Spacer(Modifier.width(6f.wDp()))
                    Text(
                        text = widget.value.ifBlank { "(none)" },
                        color = LiteGraphTheme.TextPrimary,
                        fontSize = fontSp,
                        lineHeight = lineH,
                        textAlign = TextAlign.End,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(Modifier.width(4f.wDp()))
                    Text("▾", color = LiteGraphTheme.TextSecondary, fontSize = fontSp, lineHeight = lineH)
                }
                LiteGraphOptionMenu(
                    expanded = expanded,
                    options = widget.options,
                    selectedOption = widget.value,
                    onSelect = { chosen ->
                        if (chosen != widget.value) {
                            val prev = widget.value
                            state.recordUndoable("Edit ${widget.name}") { widget.value = chosen }
                            state.notifyWidgetChanged(node, widget, prev, chosen)
                        }
                    },
                    onDismiss = {
                        expanded = false
                        state.requestCanvasFocus()
                    },
                    offset = popupOffset,
                    anchorWidth = scaledWidgetWidth,
                    placeholder = "Filter ${widget.name}...",
                )
            }
        }

        widget.type == "BOOLEAN" -> {
            val checked = widget.value.equals("true", ignoreCase = true)
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(rowH)
                    .clip(pillShape)
                    .background(LiteGraphTheme.WidgetBg)
                    .border(borderW, LiteGraphTheme.WidgetBorder, pillShape)
                    .clickable {
                        val prev = widget.value
                        val next = (!checked).toString()
                        state.recordUndoable("Toggle ${widget.name}") { widget.value = next }
                        state.notifyWidgetChanged(node, widget, prev, next)
                    }
                    .padding(horizontal = 8f.wDp()),
            ) {
                Text(widget.name, color = LiteGraphTheme.TextSecondary, fontSize = fontSp, lineHeight = lineH, modifier = Modifier.weight(1f))
                Text(
                    if (checked) (widget.labelOn ?: "ON") else (widget.labelOff ?: "OFF"),
                    color = if (checked) LiteGraphTheme.AccentGreen else LiteGraphTheme.TextSecondary,
                    fontSize = fontSp,
                    lineHeight = lineH,
                    fontWeight = FontWeight.Bold,
                )
            }
        }

        widget.type == "STRING" && widget.multiline -> {
            val boxH = (90f + extraMultilineHeight).wDp()
            var textBeforeSnap by remember(widget) { mutableStateOf<GraphEditorState.GraphHistorySnapshot?>(null) }
            val textScroll = rememberScrollState()
            val showScrollbar = textScroll.maxValue > 0
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(boxH)
                    .clip(RoundedCornerShape(5f.wDp()))
                    .background(LiteGraphTheme.WidgetBg)
                    .border(borderW, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5f.wDp()))
                    .onPointerEvent(PointerEventType.Scroll) { e ->
                        if (textScroll.maxValue > 0) {
                            e.changes.forEach { it.consume() }
                        }
                    }
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(textScroll)
                        .padding(
                            start = 6f.wDp(),
                            top = 6f.wDp(),
                            bottom = 6f.wDp(),
                            end = if (showScrollbar) 12f.wDp() else 6f.wDp(),
                        )
                ) {
                    BasicTextField(
                        value = widget.value,
                        onValueChange = { widget.value = it },
                        textStyle = TextStyle(
                            color = LiteGraphTheme.TextPrimary,
                            fontSize = fontSp,
                            lineHeight = fontSp * 1.25f,
                            fontFamily = FontFamily.SansSerif,
                        ),
                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = (boxH - 12f.wDp()).coerceAtLeast(24.dp))
                            .onFocusChanged { fs ->
                                state.isTextInputFocused = fs.isFocused
                                if (fs.isFocused) {
                                    if (textBeforeSnap == null) textBeforeSnap = state.captureHistorySnapshot()
                                } else {
                                    state.commitCapturedSnapshotIfChanged(textBeforeSnap, "Edit ${widget.name}")
                                    textBeforeSnap = null
                                }
                            },
                    )
                }
                if (showScrollbar) {
                    VerticalScrollbar(
                        adapter = rememberScrollbarAdapter(textScroll),
                        modifier = Modifier
                            .align(Alignment.CenterEnd)
                            .fillMaxHeight()
                            .padding(vertical = 2f.wDp(), horizontal = 2f.wDp()),
                        style = LiteGraphTheme.ScrollbarStyleDark,
                    )
                }
            }
        }

        widget.type == "INT" || widget.type == "FLOAT" -> {
            var numBeforeSnap by remember(widget) { mutableStateOf<GraphEditorState.GraphHistorySnapshot?>(null) }
            var scrubAccumPx by remember(widget) { mutableStateOf(0f) }
            Column(verticalArrangement = Arrangement.spacedBy(4f.wDp())) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(rowH)
                        .clip(pillShape)
                        .background(LiteGraphTheme.WidgetBg)
                        .border(borderW, LiteGraphTheme.WidgetBorder, pillShape)
                        .onPointerEvent(PointerEventType.Enter) {
                            widget.tooltip?.let { tip ->
                                state.hoveredTooltipText = "${widget.name}: $tip"
                                state.hoveredTooltipScreenPos = state.lastPointerScreenPos
                            }
                        }
                        .onPointerEvent(PointerEventType.Exit) {
                            if (widget.tooltip != null) state.hoveredTooltipText = null
                        }
                        .padding(horizontal = 6f.wDp()),
                ) {
                    Text(
                        "◂",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = fontSp,
                        lineHeight = lineH,
                        modifier = Modifier.clickable {
                            state.recordUndoable("Adjust ${widget.name}") { stepNumeric(widget, -1) }
                        }.padding(horizontal = 3f.wDp()),
                    )
                    Text(
                        widget.name,
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = fontSp,
                        lineHeight = lineH,
                        maxLines = 1,
                        modifier = Modifier
                            .pointerHoverIcon(PointerIcon(Cursor(Cursor.E_RESIZE_CURSOR)))
                            .pointerInput(widget) {
                                detectHorizontalDragGestures(
                                    onDragStart = {
                                        scrubAccumPx = 0f
                                        state.beginUndoBatch("Scrub ${widget.name}")
                                    },
                                    onDragEnd = {
                                        scrubAccumPx = 0f
                                        state.endUndoBatch()
                                    },
                                    onDragCancel = {
                                        scrubAccumPx = 0f
                                        state.endUndoBatch()
                                    },
                                    onHorizontalDrag = { change, dragAmount ->
                                        change.consume()
                                        scrubAccumPx += dragAmount
                                        val pxPerStep = 6f
                                        val steps = (scrubAccumPx / pxPerStep).toInt()
                                        if (steps != 0) {
                                            scrubAccumPx -= steps * pxPerStep
                                            stepNumeric(widget, steps)
                                        }
                                    },
                                )
                            }
                            .padding(horizontal = 2f.wDp()),
                    )
                    Spacer(Modifier.width(6f.wDp()))
                    Box(contentAlignment = Alignment.CenterEnd, modifier = Modifier.weight(1f)) {
                        BasicTextField(
                            value = widget.value,
                            onValueChange = { widget.value = it },
                            singleLine = true,
                            textStyle = TextStyle(
                                color = LiteGraphTheme.TextPrimary,
                                fontSize = fontSp,
                                lineHeight = lineH,
                                fontFamily = FontFamily.Monospace,
                                textAlign = TextAlign.End,
                            ),
                            cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                            modifier = Modifier
                                .fillMaxWidth()
                                .onFocusChanged { fs ->
                                    state.isTextInputFocused = fs.isFocused
                                    if (fs.isFocused) {
                                        if (numBeforeSnap == null) numBeforeSnap = state.captureHistorySnapshot()
                                    } else {
                                        state.commitCapturedSnapshotIfChanged(numBeforeSnap, "Edit ${widget.name}")
                                        numBeforeSnap = null
                                    }
                                },
                        )
                    }
                    Spacer(Modifier.width(4f.wDp()))
                    Text(
                        "▸",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = fontSp,
                        lineHeight = lineH,
                        modifier = Modifier.clickable {
                            state.recordUndoable("Adjust ${widget.name}") { stepNumeric(widget, +1) }
                        }.padding(horizontal = 3f.wDp()),
                    )
                }

                if (widget.controlAfterGenerate) {
                    val modes = remember { listOf("fixed", "increment", "decrement", "randomize") }
                    var controlExpanded by remember { mutableStateOf(false) }
                    Box(modifier = Modifier.fillMaxWidth()) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(rowH)
                                .clip(pillShape)
                                .background(LiteGraphTheme.WidgetBg)
                                .border(borderW, LiteGraphTheme.WidgetBorder, pillShape)
                                .clickable { controlExpanded = true }
                                .padding(horizontal = 8f.wDp()),
                        ) {
                            Text(
                                "control_after_generate",
                                color = LiteGraphTheme.TextSecondary,
                                fontSize = fontSp,
                                lineHeight = lineH,
                                modifier = Modifier.weight(1f),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                widget.controlMode,
                                color = LiteGraphTheme.AccentBlue,
                                fontSize = fontSp,
                                lineHeight = lineH,
                                fontWeight = FontWeight.Medium,
                            )
                            Spacer(Modifier.width(4f.wDp()))
                            Text("▾", color = LiteGraphTheme.TextSecondary, fontSize = fontSp, lineHeight = lineH)
                        }
                        LiteGraphOptionMenu(
                            expanded = controlExpanded,
                            options = modes,
                            selectedOption = widget.controlMode,
                            onSelect = { chosen ->
                                if (chosen != widget.controlMode) {
                                    state.recordUndoable("Change seed mode") { widget.controlMode = chosen }
                                }
                            },
                            onDismiss = {
                                controlExpanded = false
                                state.requestCanvasFocus()
                            },
                            offset = popupOffset,
                            anchorWidth = scaledWidgetWidth,
                            placeholder = "Filter mode...",
                        )
                    }
                }
            }
        }

        else -> {
            var strBeforeSnap by remember(widget) { mutableStateOf<GraphEditorState.GraphHistorySnapshot?>(null) }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(rowH)
                    .clip(pillShape)
                    .background(LiteGraphTheme.WidgetBg)
                    .border(borderW, LiteGraphTheme.WidgetBorder, pillShape)
                    .padding(horizontal = 8f.wDp()),
            ) {
                Text(widget.name, color = LiteGraphTheme.TextSecondary, fontSize = fontSp, lineHeight = lineH, maxLines = 1)
                Spacer(Modifier.width(6f.wDp()))
                Box(contentAlignment = Alignment.CenterEnd, modifier = Modifier.weight(1f)) {
                    BasicTextField(
                        value = widget.value,
                        onValueChange = { widget.value = it },
                        singleLine = true,
                        textStyle = TextStyle(
                            color = LiteGraphTheme.TextPrimary,
                            fontSize = fontSp,
                            lineHeight = lineH,
                            textAlign = TextAlign.End,
                        ),
                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                        modifier = Modifier
                            .fillMaxWidth()
                            .onFocusChanged { fs ->
                                state.isTextInputFocused = fs.isFocused
                                if (fs.isFocused) {
                                    if (strBeforeSnap == null) strBeforeSnap = state.captureHistorySnapshot()
                                } else {
                                    state.commitCapturedSnapshotIfChanged(strBeforeSnap, "Edit ${widget.name}")
                                    strBeforeSnap = null
                                }
                            },
                    )
                }
            }
        }
    }
}

private fun stepNumeric(widget: UiWidget, direction: Int) {
    if (widget.type == "INT") {
        val cur = widget.value.toLongOrNull() ?: 0L
        val step = (widget.step?.toLong() ?: 1L).coerceAtLeast(1L)
        val minV = widget.min?.toLong() ?: Long.MIN_VALUE
        val maxV = widget.max?.toLong() ?: Long.MAX_VALUE
        widget.value = (cur + direction * step).coerceIn(minV, maxV).toString()
    } else {
        val cur = widget.value.toDoubleOrNull() ?: 0.0
        val step = widget.step ?: 0.1
        val minV = widget.min ?: -1e9
        val maxV = widget.max ?: 1e9
        val next = (cur + direction * step).coerceIn(minV, maxV)
        widget.value = "%.2f".format(next)
    }
}

private fun hitTestNode(state: GraphEditorState, world: Offset): UiNode? {
    for (n in state.nodes.asReversed()) {
        val h = if (n.collapsed) HEADER_H else n.height
        if (world.x in n.x..(n.x + n.width) && world.y in n.y..(n.y + h)) {
            return n
        }
    }
    return null
}

internal data class LinkSnapTarget(
    val nodeId: Int,
    val slotIndex: Int,
    val isInput: Boolean,
    val worldPos: Offset,
    val widgetName: String? = null,
)

/**
 * Computes world-space `(widget, topY, bottomY)` bounds for each visible, convertible widget on [node].
 */
internal fun computeVisibleWidgetBounds(
    node: UiNode,
    state: GraphEditorState,
): List<Triple<UiWidget, Float, Float>> {
    if (node.collapsed) return emptyList()
    val renderer = state.frontendExtensions.rendererFor(node.type)
    val hiddenWidgets = renderer?.hiddenWidgetNames(node).orEmpty()
    val visibleWidgets = node.widgets.filter { w -> !w.isConvertedToInput && w.name !in hiddenWidgets }
    if (visibleWidgets.isEmpty()) return emptyList()

    val slotRows = max(node.inputs.size, node.outputs.size)
    val extraNodeHeight = (node.height - state.computeNodeMinHeight(node)).coerceAtLeast(0f)
    val multilineCount = node.widgets.count { it.type == "STRING" && it.multiline }
    val extraPerMultiline = if (multilineCount > 0 && node.livePreview == null && node.previewImages.isEmpty()) {
        extraNodeHeight / multilineCount
    } else 0f

    var curY = node.y + HEADER_H + 3f + slotRows * SLOT_ROW_H + 4f
    val out = ArrayList<Triple<UiWidget, Float, Float>>(visibleWidgets.size)
    visibleWidgets.forEachIndexed { idx, w ->
        val rowH = if (w.type == "STRING" && w.multiline) 90f + extraPerMultiline else 23f
        out.add(Triple(w, curY, curY + rowH))
        curY += rowH + if (idx < visibleWidgets.lastIndex) 4f else 0f
    }
    return out
}

private fun startDraggingFromSlot(
    state: GraphEditorState,
    node: UiNode,
    slotIndex: Int,
    isInput: Boolean,
) {
    if (isInput) {
        val inSlot = node.inputs.getOrNull(slotIndex) ?: return
        val existing = inSlot.linkId?.let { lid -> state.links.firstOrNull { it.id == lid } }
        state.beginUndoBatch(if (existing != null) "Edit link" else "Connect link")
        if (existing != null) {
            state.disconnectInput(node.id, slotIndex)
            state.draggingLink = DraggingLink(
                fromNodeId = existing.originId,
                fromSlotIndex = existing.originSlot,
                isFromOutput = true,
                type = existing.type,
                currentWorldPos = inputSlotWorldPos(node, slotIndex),
            )
        } else {
            state.draggingLink = DraggingLink(
                fromNodeId = node.id,
                fromSlotIndex = slotIndex,
                isFromOutput = false,
                type = inSlot.type,
                currentWorldPos = inputSlotWorldPos(node, slotIndex),
            )
        }
    } else {
        val outSlot = node.outputs.getOrNull(slotIndex) ?: return
        state.beginUndoBatch("Connect link")
        state.draggingLink = DraggingLink(
            fromNodeId = node.id,
            fromSlotIndex = slotIndex,
            isFromOutput = true,
            type = outSlot.type,
            currentWorldPos = outputSlotWorldPos(node, slotIndex),
        )
    }
}

/**
 * Checks a generous outer margin just outside a node's left/right slot edges so slightly missing
 * a slot dot toward the outside of the node still grabs the slot.
 */
private fun hitTestSlotOuterMargin(state: GraphEditorState, world: Offset): Triple<UiNode, Int, Boolean>? {
    val marginX = 18f / state.zoom.coerceIn(0.5f, 1.5f)
    val halfRowY = SLOT_ROW_H * 0.55f
    var best: Triple<UiNode, Int, Boolean>? = null
    var bestDist = Float.MAX_VALUE

    for (n in state.nodes.asReversed()) {
        if (n.collapsed) continue
        n.inputs.forEachIndexed { idx, _ ->
            val pos = inputSlotWorldPos(n, idx)
            if (world.x in (pos.x - marginX)..(pos.x + 8f) && abs(world.y - pos.y) <= halfRowY) {
                val d = (pos - world).getDistance()
                if (d < bestDist) {
                    bestDist = d
                    best = Triple(n, idx, true)
                }
            }
        }
        n.outputs.forEachIndexed { idx, _ ->
            val pos = outputSlotWorldPos(n, idx)
            if (world.x in (pos.x - 8f)..(pos.x + marginX) && abs(world.y - pos.y) <= halfRowY) {
                val d = (pos - world).getDistance()
                if (d < bestDist) {
                    bestDist = d
                    best = Triple(n, idx, false)
                }
            }
        }
    }
    return best
}

private fun isWildcardSlotType(type: String): Boolean =
    type == "*" || type.equals("ANY", ignoreCase = true)

/**
 * Resolves the magnetic snap target for an in-progress wire drag:
 * 1. Direct hit inside a compatible slot's expanded hitbox (dot + label + outer edge) or within magnetic radius.
 * 2. Pointer anywhere over a target node body -> auto-snaps to the nearest compatible slot on that node!
 */
internal fun findLinkSnapTarget(
    state: GraphEditorState,
    drag: DraggingLink,
    world: Offset,
): LinkSnapTarget? {
    val snapRadius = 34f / state.zoom.coerceIn(0.45f, 1.5f)
    val outerMarginX = 20f / state.zoom.coerceIn(0.5f, 1.5f)
    val halfRowY = SLOT_ROW_H * 0.55f

    var bestDirect: LinkSnapTarget? = null
    var bestDirectScore = Float.MAX_VALUE

    // Pass 1: Direct expanded slot hitbox OR nearby magnetic radius (compatible types only!)
    for (n in state.nodes) {
        if (n.id == drag.fromNodeId) continue
        if (drag.isFromOutput) {
            val labelReach = min(n.width * 0.58f, 120f)
            n.inputs.forEachIndexed { idx, slot ->
                if (!state.isCompatibleSlotType(drag.type, slot.type)) return@forEachIndexed
                val pos = inputSlotWorldPos(n, idx)
                val inExpandedBox = !n.collapsed &&
                    world.x in (pos.x - outerMarginX)..(pos.x + labelReach) &&
                    abs(world.y - pos.y) <= halfRowY
                val dist = (pos - world).getDistance()
                if (inExpandedBox || dist < snapRadius) {
                    val exactPenalty = if (isWildcardSlotType(slot.type) && !isWildcardSlotType(drag.type)) 12f else 0f
                    val boxBonus = if (inExpandedBox) -40f else 0f
                    val score = dist + exactPenalty + boxBonus
                    if (score < bestDirectScore) {
                        bestDirectScore = score
                        bestDirect = LinkSnapTarget(n.id, idx, isInput = true, worldPos = pos)
                    }
                }
            }
            // Also allow dragging an output wire directly onto any compatible visible widget to auto-convert & connect!
            if (!n.collapsed) {
                for ((w, topY, bottomY) in computeVisibleWidgetBounds(n, state)) {
                    if (!state.isCompatibleSlotType(drag.type, w.type)) continue
                    val pos = Offset(n.x, (topY + bottomY) * 0.5f)
                    val inWidgetBox = world.x in (n.x - outerMarginX)..(n.x + n.width) &&
                        world.y in (topY - 2f)..(bottomY + 2f)
                    val dist = (pos - world).getDistance()
                    if (inWidgetBox || dist < snapRadius * 0.85f) {
                        val exactPenalty = if (isWildcardSlotType(w.type) && !isWildcardSlotType(drag.type)) 12f else 0f
                        val boxBonus = if (inWidgetBox) -36f else 0f
                        val score = dist + exactPenalty + boxBonus
                        if (score < bestDirectScore) {
                            bestDirectScore = score
                            bestDirect = LinkSnapTarget(n.id, slotIndex = -1, isInput = true, worldPos = pos, widgetName = w.name)
                        }
                    }
                }
            }
        } else {
            val labelReach = min(n.width * 0.58f, 120f)
            n.outputs.forEachIndexed { idx, slot ->
                if (!state.isCompatibleSlotType(slot.type, drag.type)) return@forEachIndexed
                val pos = outputSlotWorldPos(n, idx)
                val inExpandedBox = !n.collapsed &&
                    world.x in (pos.x - labelReach)..(pos.x + outerMarginX) &&
                    abs(world.y - pos.y) <= halfRowY
                val dist = (pos - world).getDistance()
                if (inExpandedBox || dist < snapRadius) {
                    val exactPenalty = if (isWildcardSlotType(slot.type) && !isWildcardSlotType(drag.type)) 12f else 0f
                    val boxBonus = if (inExpandedBox) -40f else 0f
                    val score = dist + exactPenalty + boxBonus
                    if (score < bestDirectScore) {
                        bestDirectScore = score
                        bestDirect = LinkSnapTarget(n.id, idx, isInput = false, worldPos = pos)
                    }
                }
            }
        }
    }
    if (bestDirect != null) return bestDirect

    // Pass 2: Pointer dropped / hovering anywhere over a node body -> auto-snap to nearest compatible slot on that node!
    val hoverNode = hitTestNode(state, world) ?: return null
    if (hoverNode.id == drag.fromNodeId) return null

    var bestNodeSlot: LinkSnapTarget? = null
    var bestNodeScore = Float.MAX_VALUE
    if (drag.isFromOutput) {
        hoverNode.inputs.forEachIndexed { idx, slot ->
            if (!state.isCompatibleSlotType(drag.type, slot.type)) return@forEachIndexed
            val pos = inputSlotWorldPos(hoverNode, idx)
            val exactPenalty = if (isWildcardSlotType(slot.type) && !isWildcardSlotType(drag.type)) 1000f else 0f
            // Prefer nearest compatible slot vertically/euclidean, with small tie-breaker for unconnected slots
            val connectedTieBreak = if (slot.linkId != null) 8f else 0f
            val score = exactPenalty + (pos - world).getDistance() + connectedTieBreak
            if (score < bestNodeScore) {
                bestNodeScore = score
                bestNodeSlot = LinkSnapTarget(hoverNode.id, idx, isInput = true, worldPos = pos)
            }
        }
        // If no existing input slot matched on this node, auto-snap to the nearest compatible convertible widget!
        if (bestNodeSlot == null && !hoverNode.collapsed) {
            for ((w, topY, bottomY) in computeVisibleWidgetBounds(hoverNode, state)) {
                if (!state.isCompatibleSlotType(drag.type, w.type)) continue
                val pos = Offset(hoverNode.x, (topY + bottomY) * 0.5f)
                val exactPenalty = if (isWildcardSlotType(w.type) && !isWildcardSlotType(drag.type)) 1000f else 0f
                val score = exactPenalty + (pos - world).getDistance()
                if (score < bestNodeScore) {
                    bestNodeScore = score
                    bestNodeSlot = LinkSnapTarget(hoverNode.id, slotIndex = -1, isInput = true, worldPos = pos, widgetName = w.name)
                }
            }
        }
    } else {
        hoverNode.outputs.forEachIndexed { idx, slot ->
            if (!state.isCompatibleSlotType(slot.type, drag.type)) return@forEachIndexed
            val pos = outputSlotWorldPos(hoverNode, idx)
            val exactPenalty = if (isWildcardSlotType(slot.type) && !isWildcardSlotType(drag.type)) 1000f else 0f
            val score = exactPenalty + (pos - world).getDistance()
            if (score < bestNodeScore) {
                bestNodeScore = score
                bestNodeSlot = LinkSnapTarget(hoverNode.id, idx, isInput = false, worldPos = pos)
            }
        }
    }
    return bestNodeSlot
}

internal fun completeLinkDrop(state: GraphEditorState, drag: DraggingLink, world: Offset): Boolean {
    val target = findLinkSnapTarget(state, drag, world) ?: return false
    return if (drag.isFromOutput) {
        val targetSlotIdx = if (target.widgetName != null) {
            state.convertWidgetToInput(target.nodeId, target.widgetName) ?: return false
        } else {
            target.slotIndex
        }
        state.connect(drag.fromNodeId, drag.fromSlotIndex, target.nodeId, targetSlotIdx)
    } else {
        state.connect(target.nodeId, target.slotIndex, drag.fromNodeId, drag.fromSlotIndex)
    }
}

internal fun applyMarqueeSelection(
    state: GraphEditorState,
    startWorld: Offset,
    endWorld: Offset,
    additive: Boolean = false,
) {
    val left = min(startWorld.x, endWorld.x)
    val right = max(startWorld.x, endWorld.x)
    val top = min(startWorld.y, endWorld.y)
    val bottom = max(startWorld.y, endWorld.y)
    if (right - left < 3f && bottom - top < 3f) return
    if (!additive) state.selectedNodeIds.clear()
    state.selectedGroupId = null
    for (n in state.nodes) {
        val h = if (n.collapsed) HEADER_H else n.height
        val overlaps = n.x <= right && (n.x + n.width) >= left && n.y <= bottom && (n.y + h) >= top
        if (overlaps && n.id !in state.selectedNodeIds) {
            state.selectedNodeIds.add(n.id)
        }
    }
}

internal fun sampleLinkWorldPoints(
    from: Offset,
    to: Offset,
    style: ai.quirkyui.core.LinkRenderStyle,
    steps: Int = 18,
): List<Offset> = when (style) {
    ai.quirkyui.core.LinkRenderStyle.LINEAR -> listOf(from, to)
    ai.quirkyui.core.LinkRenderStyle.ORTHOGONAL -> {
        val dx = to.x - from.x
        if (dx >= 24f) {
            val midX = (from.x + to.x) * 0.5f
            listOf(from, Offset(midX, from.y), Offset(midX, to.y), to)
        } else {
            val stub = 22f
            val midY = (from.y + to.y) * 0.5f
            listOf(
                from,
                Offset(from.x + stub, from.y),
                Offset(from.x + stub, midY),
                Offset(to.x - stub, midY),
                Offset(to.x - stub, to.y),
                to,
            )
        }
    }
    ai.quirkyui.core.LinkRenderStyle.SPLINE -> {
        val dx = to.x - from.x
        val dist = if (dx >= 0f) (dx * 0.5f).coerceIn(14f, 160f) else max(55f, abs(dx) * 0.45f)
        val c1 = Offset(from.x + dist, from.y)
        val c2 = Offset(to.x - dist, to.y)
        (0..steps).map { i ->
            val t = i.toFloat() / steps.toFloat()
            val u = 1f - t
            val x = u * u * u * from.x + 3f * u * u * t * c1.x + 3f * u * t * t * c2.x + t * t * t * to.x
            val y = u * u * u * from.y + 3f * u * u * t * c1.y + 3f * u * t * t * c2.y + t * t * t * to.y
            Offset(x, y)
        }
    }
}

private fun pointToSegmentDistance(p: Offset, a: Offset, b: Offset): Float {
    val ab = b - a
    val lenSq = ab.x * ab.x + ab.y * ab.y
    if (lenSq < 1e-6f) return (p - a).getDistance()
    val t = (((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / lenSq).coerceIn(0f, 1f)
    val proj = Offset(a.x + t * ab.x, a.y + t * ab.y)
    return (p - proj).getDistance()
}

private fun segmentsIntersect(a1: Offset, a2: Offset, b1: Offset, b2: Offset): Boolean {
    fun cross(o: Offset, u: Offset, v: Offset): Float = (u.x - o.x) * (v.y - o.y) - (u.y - o.y) * (v.x - o.x)
    fun onSeg(p: Offset, q: Offset, r: Offset): Boolean =
        q.x in min(p.x, r.x)..max(p.x, r.x) && q.y in min(p.y, r.y)..max(p.y, r.y)
    val d1 = cross(a1, a2, b1)
    val d2 = cross(a1, a2, b2)
    val d3 = cross(b1, b2, a1)
    val d4 = cross(b1, b2, a2)
    if (((d1 > 0f && d2 < 0f) || (d1 < 0f && d2 > 0f)) && ((d3 > 0f && d4 < 0f) || (d3 < 0f && d4 > 0f))) {
        return true
    }
    if (abs(d1) < 1e-4f && onSeg(a1, b1, a2)) return true
    if (abs(d2) < 1e-4f && onSeg(a1, b2, a2)) return true
    if (abs(d3) < 1e-4f && onSeg(b1, a1, b2)) return true
    if (abs(d4) < 1e-4f && onSeg(b1, a2, b2)) return true
    return false
}

internal fun hitTestLink(state: GraphEditorState, world: Offset, toleranceWorld: Float = 10f): ai.quirkyui.core.LiteGraphLink? {
    val nodeById = state.nodes.associateBy { it.id }
    val style = ai.quirkyui.core.LinkRenderStyle.fromString(state.settings.linkStyle)
    val tol = toleranceWorld / state.zoom.coerceIn(0.4f, 1.8f)
    var best: ai.quirkyui.core.LiteGraphLink? = null
    var bestDist = tol
    for (link in state.links) {
        val origin = nodeById[link.originId] ?: continue
        val target = nodeById[link.targetId] ?: continue
        val pts = sampleLinkWorldPoints(outputSlotWorldPos(origin, link.originSlot), inputSlotWorldPos(target, link.targetSlot), style)
        for (i in 0 until pts.size - 1) {
            val d = pointToSegmentDistance(world, pts[i], pts[i + 1])
            if (d < bestDist) {
                bestDist = d
                best = link
            }
        }
    }
    return best
}

internal fun findLinksIntersectingSegment(state: GraphEditorState, segStart: Offset, segEnd: Offset): List<Int> {
    val nodeById = state.nodes.associateBy { it.id }
    val style = ai.quirkyui.core.LinkRenderStyle.fromString(state.settings.linkStyle)
    val hit = mutableListOf<Int>()
    for (link in state.links) {
        val origin = nodeById[link.originId] ?: continue
        val target = nodeById[link.targetId] ?: continue
        val pts = sampleLinkWorldPoints(outputSlotWorldPos(origin, link.originSlot), inputSlotWorldPos(target, link.targetSlot), style)
        for (i in 0 until pts.size - 1) {
            if (segmentsIntersect(segStart, segEnd, pts[i], pts[i + 1])) {
                hit.add(link.id)
                break
            }
        }
    }
    return hit
}
