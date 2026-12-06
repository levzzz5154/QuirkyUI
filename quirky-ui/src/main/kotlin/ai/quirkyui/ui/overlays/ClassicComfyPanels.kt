package ai.quirkyui.ui.overlays

import ai.quirkyui.ui.state.GROUP_COLOR_PRESETS
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.NODE_COLOR_PRESETS
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerIcon
import androidx.compose.ui.input.pointer.onPointerEvent
import androidx.compose.ui.input.pointer.pointerHoverIcon
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import java.awt.Cursor
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.awt.FileDialog
import java.awt.Frame
import java.io.File
import kotlin.math.roundToInt
import kotlin.math.roundToLong

/**
 * Floating top-center execution progress bar (detached from nodes) with
 * completed/total steps, live it/s or s/it rate, ETA, and elapsed time.
 */
@Composable
fun TopExecutionProgressBar(
    state: GraphEditorState,
    modifier: Modifier = Modifier,
) {
    val active = state.isExecuting || state.runningNodeId != null || state.progressMax > 0
    if (!active) return

    var nowMs by remember { mutableStateOf(System.currentTimeMillis()) }
    LaunchedEffect(active) {
        while (active) {
            nowMs = System.currentTimeMillis()
            delay(1000)
        }
    }

    val activeNode = state.runningNodeId?.let { nid -> state.nodes.firstOrNull { it.id == nid } }
    val nodeLabel = activeNode?.let { "${it.title} (#${it.id})" } ?: "Executing..."
    val hasSteps = state.progressMax > 0
    val completed = state.progressValue.coerceIn(0, state.progressMax.coerceAtLeast(0))
    val total = state.progressMax.coerceAtLeast(0)
    val frac = if (hasSteps) (completed.toFloat() / total.toFloat()).coerceIn(0f, 1f) else 0f

    val secPerIt: Double? = state.smoothedSecPerIt ?: run {
        if (hasSteps && completed >= 2 && state.progressStartMs > 0L && nowMs > state.progressStartMs + 100L) {
            ((nowMs - state.progressStartMs) / 1000.0) / (completed - 1).toDouble()
        } else null
    }

    val rateText = secPerIt?.takeIf { it > 0.0001 }?.let { spi ->
        val ips = 1.0 / spi
        if (ips >= 1.0) "%.2f it/s".format(ips) else "%.2f s/it".format(spi)
    }

    val etaText = if (hasSteps && secPerIt != null && secPerIt > 0.0) {
        val remaining = (total - completed).coerceAtLeast(0)
        "ETA ${formatDurationSec((remaining * secPerIt).roundToLong())}"
    } else null

    val elapsedSec = if (state.executionStartMs > 0L) {
        ((nowMs - state.executionStartMs).coerceAtLeast(0L) / 1000L)
    } else 0L

    Column(
        verticalArrangement = Arrangement.spacedBy(5.dp),
        modifier = modifier
            .width(480.dp)
            .shadow(10.dp, RoundedCornerShape(7.dp))
            .clip(RoundedCornerShape(7.dp))
            .background(LiteGraphTheme.PanelBg)
            .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(7.dp))
            .padding(horizontal = 12.dp, vertical = 8.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .clip(CircleShape)
                    .background(LiteGraphTheme.NodeExecutingBorder)
            )
            Text(
                text = nodeLabel,
                color = LiteGraphTheme.TextPrimary,
                fontSize = 12.sp,
                lineHeight = 14.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            if (hasSteps) {
                Text(
                    text = "$completed/$total",
                    color = LiteGraphTheme.TextPrimary,
                    fontSize = 11.5.sp,
                    lineHeight = 14.sp,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.Medium,
                )
            }
            if (rateText != null) {
                Text(
                    text = rateText,
                    color = LiteGraphTheme.AccentBlue,
                    fontSize = 11.5.sp,
                    lineHeight = 14.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }
            if (etaText != null) {
                Text(
                    text = etaText,
                    color = LiteGraphTheme.AccentGreen,
                    fontSize = 11.5.sp,
                    lineHeight = 14.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }
            Text(
                text = formatDurationSec(elapsedSec),
                color = LiteGraphTheme.TextSecondary,
                fontSize = 11.sp,
                lineHeight = 14.sp,
                fontFamily = FontFamily.Monospace,
            )
        }

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .height(6.dp)
                    .clip(RoundedCornerShape(3.dp))
                    .background(LiteGraphTheme.WidgetBg)
            ) {
                if (hasSteps) {
                    Box(
                        modifier = Modifier
                            .fillMaxHeight()
                            .fillMaxWidth(frac)
                            .clip(RoundedCornerShape(3.dp))
                            .background(LiteGraphTheme.AccentBlue)
                    )
                } else {
                    // Subtle animated indeterminate indicator while loading/decoding
                    val phase = ((nowMs / 25L) % 100L) / 100f
                    Box(
                        modifier = Modifier
                            .fillMaxHeight()
                            .fillMaxWidth(0.28f)
                            .offset(x = ((phase * 310f)).dp)
                            .clip(RoundedCornerShape(3.dp))
                            .background(LiteGraphTheme.NodeExecutingBorder.copy(alpha = 0.85f))
                    )
                }
            }
            Text(
                text = if (hasSteps) "${(frac * 100f).roundToInt()}%" else "...",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 11.sp,
                lineHeight = 13.sp,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.width(34.dp),
            )
        }
    }
}

private fun formatDurationSec(totalSec: Long): String {
    val s = totalSec.coerceAtLeast(0L)
    val h = s / 3600L
    val m = (s % 3600L) / 60L
    val rem = s % 60L
    return if (h > 0L) "%d:%02d:%02d".format(h, m, rem) else "%02d:%02d".format(m, rem)
}

/**
 * Classic ComfyUI Nodes 1.0 floating right-hand menu panel + top status HUD.
 */
@Composable
fun ClassicFloatingQueuePanel(
    state: GraphEditorState,
    viewportSize: IntSize,
    modifier: Modifier = Modifier,
) {
    val scope = rememberCoroutineScope()
    var showQueueList by remember { mutableStateOf(false) }

    Column(
        verticalArrangement = Arrangement.spacedBy(6.dp),
        modifier = modifier
            .offset {
                IntOffset(
                    state.queuePanelOffset.x.roundToInt(),
                    state.queuePanelOffset.y.roundToInt(),
                )
            }
            .width(236.dp)
            .shadow(10.dp, RoundedCornerShape(8.dp))
            .clip(RoundedCornerShape(8.dp))
            .background(LiteGraphTheme.PanelBg)
            .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(8.dp))
            .padding(10.dp),
    ) {
        // Draggable Header: grab anywhere on header bar to reposition Queue panel
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .pointerHoverIcon(PointerIcon(Cursor(Cursor.MOVE_CURSOR)))
                .pointerInput(viewportSize) {
                    detectDragGestures { change, dragAmount ->
                        change.consume()
                        val minX = -(viewportSize.width - 264).coerceAtLeast(0).toFloat()
                        val maxX = 0f
                        val minY = 0f
                        val maxY = (viewportSize.height - 200).coerceAtLeast(0).toFloat()
                        state.queuePanelOffset = Offset(
                            x = (state.queuePanelOffset.x + dragAmount.x).coerceIn(minX, maxX),
                            y = (state.queuePanelOffset.y + dragAmount.y).coerceIn(minY, maxY),
                        )
                    }
                },
        ) {
            Text("⠿", color = LiteGraphTheme.TextSecondary, fontSize = 13.sp, modifier = Modifier.padding(end = 5.dp))
            Box(
                modifier = Modifier
                    .size(9.dp)
                    .clip(CircleShape)
                    .background(if (state.connected) LiteGraphTheme.AccentGreen else LiteGraphTheme.AccentRed)
            )
            Spacer(Modifier.width(7.dp))
            Text(
                "QuirkyUI",
                color = LiteGraphTheme.TextPrimary,
                fontWeight = FontWeight.Bold,
                fontSize = 14.sp,
                modifier = Modifier.weight(1f),
            )
            Text(
                "Queue: ${state.queueRemaining}" + if (showQueueList) " ▴" else " ▾",
                color = if (state.queueRemaining > 0) LiteGraphTheme.AccentBlue else LiteGraphTheme.TextSecondary,
                fontSize = 11.sp,
                modifier = Modifier
                    .clip(RoundedCornerShape(4.dp))
                    .clickable {
                        showQueueList = !showQueueList
                        if (showQueueList) state.refreshQueue()
                    }
                    .padding(horizontal = 4.dp, vertical = 1.dp),
            )
        }

        // Primary CTA: Queue Prompt + Queue Front
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
            Button(
                onClick = { state.queuePrompt(front = false) },
                colors = ButtonDefaults.buttonColors(containerColor = LiteGraphTheme.AccentBlue),
                shape = RoundedCornerShape(6.dp),
                contentPadding = PaddingValues(vertical = 8.dp, horizontal = 6.dp),
                modifier = Modifier.weight(1f).height(34.dp),
            ) {
                Text("Queue Prompt", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 12.5.sp, maxLines = 1)
            }
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier
                    .height(34.dp)
                    .clip(RoundedCornerShape(6.dp))
                    .background(Color(0xFF283A56))
                    .border(1.dp, LiteGraphTheme.AccentBlue.copy(alpha = 0.6f), RoundedCornerShape(6.dp))
                    .clickable { state.queuePrompt(front = true) }
                    .padding(horizontal = 8.dp),
            ) {
                Text("Front", color = Color.White, fontWeight = FontWeight.SemiBold, fontSize = 11.sp)
            }
        }

        // Batch count + Auto-Queue toggle + Cancel (Interrupt)
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .weight(1f)
                    .height(28.dp)
                    .clip(RoundedCornerShape(5.dp))
                    .background(LiteGraphTheme.WidgetBg)
                    .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                    .padding(horizontal = 5.dp),
            ) {
                Text("Batch", color = LiteGraphTheme.TextSecondary, fontSize = 10.5.sp, modifier = Modifier.weight(1f))
                Text(
                    "−",
                    color = LiteGraphTheme.TextPrimary,
                    fontSize = 13.sp,
                    modifier = Modifier.clickable { state.batchCount = (state.batchCount - 1).coerceAtLeast(1) }.padding(horizontal = 3.dp),
                )
                Text("${state.batchCount}", color = LiteGraphTheme.TextPrimary, fontSize = 11.5.sp, fontFamily = FontFamily.Monospace)
                Text(
                    "+",
                    color = LiteGraphTheme.TextPrimary,
                    fontSize = 13.sp,
                    modifier = Modifier.clickable { state.batchCount = (state.batchCount + 1).coerceAtMost(32) }.padding(horizontal = 3.dp),
                )
            }
            PanelButton(
                label = if (state.autoQueueOnChange) "Auto ✓" else "Auto",
                tint = if (state.autoQueueOnChange) Color(0xFF1A4631) else null,
            ) {
                state.autoQueueOnChange = !state.autoQueueOnChange
                state.statusMessage = if (state.autoQueueOnChange) "Auto-Queue enabled (runs on graph edits)" else "Auto-Queue disabled"
            }
            PanelButton("Stop", tint = if (state.runningNodeId != null) LiteGraphTheme.AccentRed else null) {
                scope.launch { state.client.interrupt() }
            }
        }

        // Expandable Live Queue Jobs list (running + pending with per-job cancel)
        if (showQueueList) {
            val running = state.queueJobs.running
            val pending = state.queueJobs.pending
            Column(
                verticalArrangement = Arrangement.spacedBy(4.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(5.dp))
                    .background(Color(0xFF191B20))
                    .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                    .padding(6.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                    Text(
                        "QUEUE (${running.size} run, ${pending.size} wait)",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 9.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.weight(1f),
                    )
                    Text(
                        "↻",
                        color = LiteGraphTheme.AccentBlue,
                        fontSize = 11.sp,
                        modifier = Modifier.clickable { state.refreshQueue() }.padding(horizontal = 3.dp),
                    )
                }
                if (running.isEmpty() && pending.isEmpty()) {
                    Text("Queue is empty", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp)
                } else {
                    for (job in running) {
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                            Box(Modifier.size(6.dp).clip(CircleShape).background(LiteGraphTheme.AccentGreen))
                            Spacer(Modifier.width(5.dp))
                            Text(
                                "#${job.number} ${job.promptId.take(8)}",
                                color = LiteGraphTheme.TextPrimary,
                                fontSize = 10.sp,
                                fontFamily = FontFamily.Monospace,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                "Stop",
                                color = LiteGraphTheme.AccentRed,
                                fontSize = 9.5.sp,
                                modifier = Modifier.clickable { scope.launch { state.client.interrupt() } }.padding(horizontal = 3.dp),
                            )
                        }
                    }
                    for (job in pending.take(6)) {
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                            Box(Modifier.size(6.dp).clip(CircleShape).background(Color(0xFFF59E0B)))
                            Spacer(Modifier.width(5.dp))
                            Text(
                                "#${job.number} ${job.promptId.take(8)}",
                                color = LiteGraphTheme.TextSecondary,
                                fontSize = 10.sp,
                                fontFamily = FontFamily.Monospace,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                "✕",
                                color = LiteGraphTheme.AccentRed,
                                fontSize = 10.sp,
                                modifier = Modifier.clickable { state.cancelQueuedJob(job.promptId) }.padding(horizontal = 3.dp),
                            )
                        }
                    }
                }
            }
        }

        if (state.queueRemaining > 1) {
            PanelButton("Clear Pending (${state.queueRemaining - 1})", modifier = Modifier.fillMaxWidth()) {
                scope.launch { state.client.clearQueue() }
            }
        }

        // Unique quick actions (not duplicated in sidebar)
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.fillMaxWidth()) {
            PanelButton("Fit View", modifier = Modifier.weight(1f)) {
                state.fitView(viewportSize.width.toFloat(), viewportSize.height.toFloat())
            }
            PanelButton("Free VRAM", modifier = Modifier.weight(1f)) {
                scope.launch {
                    state.client.freeMemory(unloadModels = true)
                    state.client.fetchSystemStats()?.let { state.systemStats = it }
                    state.statusMessage = "Unloaded models & freed VRAM"
                }
            }
        }

        HorizontalDivider(color = LiteGraphTheme.PanelBorder)

        // Live GPU / aimdo readout
        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(
                text = state.systemStats.deviceName,
                color = LiteGraphTheme.TextPrimary,
                fontSize = 11.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (state.systemStats.vramTotalMb > 0) {
                val used = (state.systemStats.vramTotalMb - state.systemStats.vramFreeMb).coerceAtLeast(0)
                Text(
                    text = "VRAM: ${used} / ${state.systemStats.vramTotalMb} MB" +
                        if (state.systemStats.aimdoActive) "  [aimdo]" else "",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace,
                )
            }
        }

        // Status / Error line
        Text(
            text = state.lastError ?: state.statusMessage,
            color = if (state.lastError != null) LiteGraphTheme.AccentRed else LiteGraphTheme.TextSecondary,
            fontSize = 10.sp,
            maxLines = 3,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun PanelButton(
    label: String,
    tint: Color? = null,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .height(28.dp)
            .clip(RoundedCornerShape(5.dp))
            .background(tint ?: LiteGraphTheme.WidgetBg)
            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp),
    ) {
        Text(label, color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, maxLines = 1)
    }
}

/**
 * Classic LiteGraph right-click Context Menu.
 */
@Composable
fun CanvasContextMenuOverlay(state: GraphEditorState, viewportSize: IntSize) {
    val menu = state.contextMenu ?: return
    val targetNode = menu.targetNodeId?.let { id -> state.nodes.firstOrNull { it.id == id } }
    val targetLink = if (targetNode == null) {
        menu.targetLinkId?.let { id -> state.links.firstOrNull { it.id == id } }
    } else null
    val targetGroup = if (targetNode == null && targetLink == null) {
        menu.targetGroupId?.let { id -> state.groups.firstOrNull { it.id == id } }
    } else null
    val scope = rememberCoroutineScope()

    val menuWidthPx = 236
    val approxHeightPx = when {
        targetNode != null && state.hasEditableImage(targetNode) -> 520
        targetNode != null -> 460
        targetLink != null -> 120
        targetGroup != null -> 430
        else -> 320
    }
    val clampedX = menu.screenPos.x.roundToInt().coerceIn(8, (viewportSize.width - menuWidthPx - 8).coerceAtLeast(8))
    val clampedY = menu.screenPos.y.roundToInt().coerceIn(8, (viewportSize.height - approxHeightPx).coerceAtLeast(8))
    val maxMenuHeightDp = ((viewportSize.height - 24).coerceAtLeast(240)).dp

    Box(
        modifier = Modifier
            .fillMaxSize()
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) { state.contextMenu = null },
    ) {
        Column(
            modifier = Modifier
                .offset { IntOffset(clampedX, clampedY) }
                .width(230.dp)
                .heightIn(max = maxMenuHeightDp)
                .shadow(14.dp, RoundedCornerShape(6.dp))
                .clip(RoundedCornerShape(6.dp))
                .background(Color(0xFA1F1F24))
                .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(6.dp))
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = {},
                )
                .verticalScroll(rememberScrollState())
                .padding(vertical = 4.dp),
        ) {
            if (targetNode != null) {
                // ---- Subgraph Boundary Node Context Actions ----
                if (state.isBoundaryNode(targetNode)) {
                    if (targetNode.type == "SubgraphInput") {
                        ContextMenuItem("+ Add Subgraph Input", color = Color(0xFF38BDF8)) {
                            state.addSubgraphInput()
                            state.contextMenu = null
                        }
                    } else {
                        ContextMenuItem("+ Add Subgraph Output", color = Color(0xFFD8B4FE)) {
                            state.addSubgraphOutput()
                            state.contextMenu = null
                        }
                    }
                    if (state.subgraphStack.isNotEmpty()) {
                        HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                        ContextMenuItem("← Return to Parent Graph") {
                            state.navigateToBreadcrumb(state.subgraphStack.size - 1)
                            state.contextMenu = null
                        }
                    }
                } else {
                // ---- Image Widget & Preview Context Actions ----
                if (state.hasEditableImage(targetNode)) {
                    val isLoader = state.isImageLoaderNode(targetNode)
                    val displayBmp = targetNode.livePreview ?: targetNode.previewImages.lastOrNull()
                    val hasImageLoaded = displayBmp != null || state.resolveNodeImageRef(targetNode) != null

                    if (hasImageLoaded) {
                        ContextMenuItem("Open in MaskEditor", color = Color(0xFF38BDF8)) {
                            state.contextMenu = null
                            state.openMaskEditorForNode(targetNode.id)
                        }
                    }
                    if (displayBmp != null) {
                        ContextMenuItem("Open Image (Lightbox)") {
                            state.lightboxBitmap = displayBmp
                            state.contextMenu = null
                        }
                    }
                    if (hasImageLoaded) {
                        ContextMenuItem("Copy Image") {
                            state.contextMenu = null
                            state.copyNodeImageToClipboard(targetNode.id)
                        }
                        ContextMenuItem("Save Image As...") {
                            state.contextMenu = null
                            val defName = state.resolveNodeImageRef(targetNode)?.filename ?: "image.png"
                            scope.launch {
                                chooseSaveImageFile(defaultFilename = defName)?.let { dest ->
                                    state.saveNodeImageToFile(targetNode.id, dest)
                                }
                                state.requestCanvasFocus()
                            }
                        }
                    }
                    if (isLoader) {
                        ContextMenuItem("Choose / Upload Image...") {
                            state.contextMenu = null
                            scope.launch {
                                chooseImageFile("Choose Image for ${targetNode.title}")?.let { file ->
                                    state.uploadImageFileToNode(targetNode.id, file)
                                }
                                state.requestCanvasFocus()
                            }
                        }
                        ContextMenuItem("Paste Image from Clipboard") {
                            state.contextMenu = null
                            state.pasteClipboardImageIntoNode(targetNode.id)
                        }
                        if (state.hasMaskApplied(targetNode)) {
                            ContextMenuItem("Clear Mask", color = Color(0xFFF59E0B)) {
                                state.contextMenu = null
                                state.clearMaskOnNode(targetNode.id)
                            }
                        }
                    } else if (hasImageLoaded) {
                        ContextMenuItem("Send to Load Image") {
                            state.contextMenu = null
                            state.sendNodeImageToLoadImage(targetNode.id)
                        }
                    }
                    val localFile = state.resolveNodeLocalImageFile(targetNode)
                    if (localFile != null) {
                        ContextMenuItem("Open File Location") {
                            state.contextMenu = null
                            openInSystemDesktop(localFile.parentFile ?: localFile)
                        }
                    }
                    HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                }
                if (state.isSubgraphNode(targetNode)) {
                    ContextMenuItem("Open Subgraph", color = Color(0xFF38BDF8)) {
                        state.openSubgraph(targetNode.type, viewportSize.width.toFloat(), viewportSize.height.toFloat())
                        state.contextMenu = null
                    }
                    ContextMenuItem("Unpack Subgraph") {
                        state.unpackSubgraphNode(targetNode.id)
                        state.contextMenu = null
                    }
                    HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                } else if (!state.isBoundaryNode(targetNode)) {
                    ContextMenuItem("Convert to Subgraph (Ctrl+G)", color = Color(0xFF38BDF8)) {
                        if (targetNode.id !in state.selectedNodeIds) {
                            state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                        }
                        state.convertSelectionToSubgraph()
                        state.contextMenu = null
                    }
                    ContextMenuItem("Wrap in Group") {
                        if (targetNode.id !in state.selectedNodeIds) {
                            state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                        }
                        state.addGroupAroundSelection()
                        state.contextMenu = null
                    }
                    HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                }
                if (!state.isBoundaryNode(targetNode)) {
                    val renameLabel = if (state.isSubgraphNode(targetNode)) "Rename Subgraph (F2)" else "Rename Node (F2)"
                    ContextMenuItem(renameLabel) {
                        state.selectedNodeIds.clear()
                        state.selectedNodeIds.add(targetNode.id)
                        state.editingNodeTitleId = targetNode.id
                        state.contextMenu = null
                    }
                }
                // Inline 10-swatch Node Color Picker + Default reset
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                        Text("Node Color", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, modifier = Modifier.weight(1f))
                        if (targetNode.color != null || targetNode.bgColor != null) {
                            Text(
                                "Reset",
                                color = LiteGraphTheme.AccentBlue,
                                fontSize = 9.5.sp,
                                modifier = Modifier.clickable { state.setNodeColor(targetNode.id, null, null) },
                            )
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    val rows = NODE_COLOR_PRESETS.chunked(5)
                    for ((rowIdx, rowPresets) in rows.withIndex()) {
                        if (rowIdx > 0) Spacer(Modifier.height(5.dp))
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            for ((_, hdrHex, bodyHex) in rowPresets) {
                                val swatchColor = LiteGraphTheme.parseHexColor(hdrHex, LiteGraphTheme.NodeHeaderBg)
                                val isActive = targetNode.color.equals(hdrHex, ignoreCase = true)
                                Box(
                                    contentAlignment = Alignment.Center,
                                    modifier = Modifier
                                        .size(19.dp)
                                        .clip(CircleShape)
                                        .background(swatchColor)
                                        .border(
                                            width = if (isActive) 2.dp else 1.dp,
                                            color = if (isActive) Color.White else Color.White.copy(alpha = 0.25f),
                                            shape = CircleShape,
                                        )
                                        .clickable { state.setNodeColor(targetNode.id, hdrHex, bodyHex) },
                                ) {
                                    if (isActive) {
                                        Box(Modifier.size(5.dp).clip(CircleShape).background(Color.White))
                                    }
                                }
                            }
                        }
                    }
                }
                ContextMenuItem(if (targetNode.pinned) "Unpin Node" else "Pin Node") {
                    state.togglePinNode(targetNode.id)
                    state.contextMenu = null
                }
                ContextMenuItem("Properties...") {
                    state.inspectingNodePropertiesId = targetNode.id
                    state.contextMenu = null
                }
                if (state.selectedNodeIds.size >= 2 && targetNode.id in state.selectedNodeIds) {
                    HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                    Column(
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 3.dp),
                    ) {
                        Text("Align / Distribute (${state.selectedNodeIds.size})", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp)
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.fillMaxWidth()) {
                            val actions = listOf("L" to "left", "T" to "top", "R" to "right", "B" to "bottom", "H" to "distribute_h", "V" to "distribute_v")
                            for ((lbl, mode) in actions) {
                                Box(
                                    contentAlignment = Alignment.Center,
                                    modifier = Modifier
                                        .weight(1f)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(Color(0xFF2A2E37))
                                        .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(4.dp))
                                        .clickable {
                                            state.alignSelectedNodes(mode)
                                            state.contextMenu = null
                                        }
                                        .padding(vertical = 3.dp),
                                ) {
                                    Text(lbl, color = LiteGraphTheme.TextPrimary, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
                                }
                            }
                        }
                    }
                }
                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                ContextMenuItem("Collapse / Expand") {
                    state.toggleCollapseNode(targetNode.id)
                    state.contextMenu = null
                }
                ContextMenuItem(if (targetNode.mode == 4) "Unbypass" else "Bypass (Ctrl+B)") {
                    if (targetNode.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                    }
                    state.toggleBypassSelected()
                    state.contextMenu = null
                }
                ContextMenuItem(if (targetNode.mode == 2) "Unmute" else "Mute (Ctrl+M)") {
                    if (targetNode.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                    }
                    state.toggleMuteSelected()
                    state.contextMenu = null
                }
                ContextMenuItem("Copy (Ctrl+C)") {
                    if (targetNode.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                    }
                    state.copySelectedNodes()
                    state.contextMenu = null
                }
                ContextMenuItem("Cut (Ctrl+X)") {
                    if (targetNode.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                    }
                    state.cutSelectedNodes()
                    state.contextMenu = null
                }
                ContextMenuItem("Clone (Ctrl+D)") {
                    if (targetNode.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                    }
                    state.cloneSelectedNodes()
                    state.contextMenu = null
                }
                // ---- Custom Frontend Extension Context Actions ----
                val nodeRenderer = state.frontendExtensions.rendererFor(targetNode.type)
                val customActions = nodeRenderer?.contextMenuActions(targetNode, state).orEmpty()
                if (customActions.isNotEmpty()) {
                    for (act in customActions) {
                        ContextMenuItem(act.label, color = act.color ?: LiteGraphTheme.TextPrimary) {
                            act.onClick()
                            state.contextMenu = null
                        }
                    }
                    HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                }
                val hiddenWidgets = nodeRenderer?.hiddenWidgetNames(targetNode).orEmpty()
                val convertibleWidgets = targetNode.widgets.filter { !it.isConvertedToInput && it.name !in hiddenWidgets }
                val convertibleInputs = targetNode.inputs.filter { it.fromWidget }
                if (convertibleWidgets.isNotEmpty() || convertibleInputs.isNotEmpty()) {
                    HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                    for (w in convertibleWidgets.take(4)) {
                        ContextMenuItem("Convert '${w.name}' to Input") {
                            state.convertWidgetToInput(targetNode.id, w.name)
                            state.contextMenu = null
                        }
                    }
                    for (s in convertibleInputs) {
                        ContextMenuItem("Convert '${s.name}' to Widget") {
                            state.convertInputToWidget(targetNode.id, s.name)
                            state.contextMenu = null
                        }
                    }
                }
                // One-click expose inputs / widgets / outputs when editing inside a subgraph!
                if (state.activeSubgraphId != null) {
                    val unlinkedInputs = targetNode.inputs.mapIndexedNotNull { idx, s ->
                        if (s.linkId == null && !s.isAddPlaceholder) idx to s else null
                    }
                    val exposableWidgets = convertibleWidgets.take(3)
                    val exposableOutputs = targetNode.outputs.mapIndexedNotNull { idx, s ->
                        if (!s.isAddPlaceholder) idx to s else null
                    }.take(2)
                    if (unlinkedInputs.isNotEmpty() || exposableWidgets.isNotEmpty() || exposableOutputs.isNotEmpty()) {
                        HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                        for ((idx, s) in unlinkedInputs.take(2)) {
                            ContextMenuItem("Expose '${s.name}' → Subgraph Input", color = Color(0xFF7DD3FC)) {
                                state.exposeInputToSubgraphInput(targetNode.id, idx)
                                state.contextMenu = null
                            }
                        }
                        for (w in exposableWidgets) {
                            ContextMenuItem("Expose '${w.name}' → Subgraph Input", color = Color(0xFF7DD3FC)) {
                                state.exposeWidgetToSubgraphInput(targetNode.id, w.name)
                                state.contextMenu = null
                            }
                        }
                        for ((idx, s) in exposableOutputs) {
                            ContextMenuItem("Expose '${s.name}' → Subgraph Output", color = Color(0xFFD8B4FE)) {
                                state.exposeOutputToSubgraphOutput(targetNode.id, idx)
                                state.contextMenu = null
                            }
                        }
                    }
                }
                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                ContextMenuItem("Delete", color = LiteGraphTheme.AccentRed) {
                    if (targetNode.id !in state.selectedNodeIds) {
                        state.selectedNodeIds.clear(); state.selectedNodeIds.add(targetNode.id)
                    }
                    state.deleteSelectedNodes()
                    state.contextMenu = null
                }
                }
            } else if (targetLink != null) {
                val linkColor = LiteGraphTheme.slotColor(targetLink.type)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(linkColor))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "Wire #${targetLink.id} (${targetLink.type})",
                        color = LiteGraphTheme.TextPrimary,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                ContextMenuItem("Insert Reroute Here", color = Color(0xFF38BDF8)) {
                    state.insertRerouteOnLink(targetLink.id, menu.worldPos)
                    state.contextMenu = null
                }
                ContextMenuItem("Disconnect Link", color = LiteGraphTheme.AccentRed) {
                    state.disconnectLinkById(targetLink.id)
                    state.contextMenu = null
                }
            } else if (targetGroup != null) {
                val members = state.nodesInsideGroup(targetGroup.id)
                val groupColor = LiteGraphTheme.parseHexColor(targetGroup.color, Color(0xFF3F789E))

                // Compact group header summary
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(9.dp)
                            .clip(CircleShape)
                            .background(groupColor),
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = targetGroup.title,
                        color = LiteGraphTheme.TextPrimary,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = if (members.size == 1) "1 node" else "${members.size} nodes",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                    )
                }
                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))

                ContextMenuItem("Rename Group (F2 / Double-click)") {
                    state.selectedGroupId = targetGroup.id
                    state.editingGroupTitleId = targetGroup.id
                    state.contextMenu = null
                }

                // Inline 10-swatch LiteGraph color picker (live preview without closing menu)
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text("Color", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp)
                    Spacer(Modifier.height(4.dp))
                    val rows = GROUP_COLOR_PRESETS.chunked(5)
                    for ((rowIdx, rowPresets) in rows.withIndex()) {
                        if (rowIdx > 0) Spacer(Modifier.height(5.dp))
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            for ((_, hex) in rowPresets) {
                                val swatchColor = LiteGraphTheme.parseHexColor(hex, Color(0xFF3F789E))
                                val isActive = targetGroup.color.equals(hex, ignoreCase = true)
                                Box(
                                    contentAlignment = Alignment.Center,
                                    modifier = Modifier
                                        .size(20.dp)
                                        .clip(CircleShape)
                                        .background(swatchColor)
                                        .border(
                                            width = if (isActive) 2.dp else 1.dp,
                                            color = if (isActive) Color.White else Color.White.copy(alpha = 0.25f),
                                            shape = CircleShape,
                                        )
                                        .clickable { state.setGroupColor(targetGroup.id, hex) },
                                ) {
                                    if (isActive) {
                                        Box(
                                            modifier = Modifier
                                                .size(6.dp)
                                                .clip(CircleShape)
                                                .background(Color.White),
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                // Inline font size pills
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text("Title", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp)
                    Spacer(Modifier.width(4.dp))
                    for (sz in listOf(16, 20, 24, 32, 40)) {
                        val active = targetGroup.fontSize == sz
                        Box(
                            contentAlignment = Alignment.Center,
                            modifier = Modifier
                                .clip(RoundedCornerShape(4.dp))
                                .background(if (active) LiteGraphTheme.AccentBlue.copy(alpha = 0.35f) else Color(0xFF2A2E37))
                                .border(
                                    width = 1.dp,
                                    color = if (active) LiteGraphTheme.AccentBlue else LiteGraphTheme.PanelBorder,
                                    shape = RoundedCornerShape(4.dp),
                                )
                                .clickable { state.setGroupFontSize(targetGroup.id, sz) }
                                .padding(horizontal = 6.dp, vertical = 2.dp),
                        ) {
                            Text(
                                text = "$sz",
                                color = if (active) Color.White else LiteGraphTheme.TextPrimary,
                                fontSize = 10.sp,
                                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                            )
                        }
                    }
                }

                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))

                ContextMenuItem("Fit Group to Nodes") {
                    state.fitGroupToNodes(targetGroup.id)
                    state.contextMenu = null
                }
                if (members.isNotEmpty()) {
                    ContextMenuItem("Select Group Nodes (${members.size})") {
                        state.selectGroupNodes(targetGroup.id)
                        state.contextMenu = null
                    }
                    val allBypassed = members.all { it.mode == 4 }
                    ContextMenuItem(if (allBypassed) "Unbypass Group Nodes" else "Bypass Group Nodes (Ctrl+B)") {
                        state.setGroupNodesMode(targetGroup.id, if (allBypassed) 0 else 4)
                        state.contextMenu = null
                    }
                    val allMuted = members.all { it.mode == 2 }
                    ContextMenuItem(if (allMuted) "Unmute Group Nodes" else "Mute Group Nodes (Ctrl+M)") {
                        state.setGroupNodesMode(targetGroup.id, if (allMuted) 0 else 2)
                        state.contextMenu = null
                    }
                }

                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                ContextMenuItem("Add Node Here...") {
                    state.pendingLinkConnection = null
                    state.searchAnchorScreenPos = menu.screenPos
                    state.searchSpawnWorldPos = menu.worldPos
                    state.showSearchBox = true
                    state.contextMenu = null
                }
                ContextMenuItem("Add Group") {
                    state.addGroupAroundSelection(menu.worldPos)
                    state.contextMenu = null
                }

                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                ContextMenuItem("Delete Group", color = LiteGraphTheme.AccentRed) {
                    state.deleteGroup(targetGroup.id, deleteNodesToo = false)
                    state.contextMenu = null
                }
                if (members.isNotEmpty()) {
                    ContextMenuItem("Delete Group & Nodes (${members.size})", color = LiteGraphTheme.AccentRed) {
                        state.deleteGroup(targetGroup.id, deleteNodesToo = true)
                        state.contextMenu = null
                    }
                }
            } else {
                ContextMenuItem("Add Node...") {
                    state.pendingLinkConnection = null
                    state.searchAnchorScreenPos = menu.screenPos
                    state.searchSpawnWorldPos = menu.worldPos
                    state.showSearchBox = true
                    state.contextMenu = null
                }
                if (state.hasClipboard) {
                    ContextMenuItem("Paste (Ctrl+V)") {
                        state.pasteClipboard(menu.worldPos)
                        state.contextMenu = null
                    }
                }
                val canvasVirtualNodes = state.frontendExtensions.virtualNodes().filter { it.addToCanvasContextMenu }
                for (vSpec in canvasVirtualNodes) {
                    ContextMenuItem(vSpec.contextMenuLabel ?: "Add ${vSpec.displayName}") {
                        state.addNode(vSpec.classType, menu.worldPos.x, menu.worldPos.y)
                        state.contextMenu = null
                    }
                }
                ContextMenuItem("Add Group") {
                    state.addGroupAroundSelection(menu.worldPos)
                    state.contextMenu = null
                }
                if (state.canUndo || state.canRedo) {
                    HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                    if (state.canUndo) {
                        val undoText = state.lastUndoLabel?.let { "Undo $it (Ctrl+Z)" } ?: "Undo (Ctrl+Z)"
                        ContextMenuItem(undoText) {
                            state.undo()
                            state.contextMenu = null
                        }
                    }
                    if (state.canRedo) {
                        val redoText = state.lastRedoLabel?.let { "Redo $it (Ctrl+Shift+Z)" } ?: "Redo (Ctrl+Shift+Z)"
                        ContextMenuItem(redoText) {
                            state.redo()
                            state.contextMenu = null
                        }
                    }
                }
                HorizontalDivider(color = LiteGraphTheme.PanelBorder, modifier = Modifier.padding(vertical = 2.dp))
                ContextMenuItem("Fit View") {
                    state.fitView(viewportSize.width.toFloat(), viewportSize.height.toFloat())
                    state.contextMenu = null
                }
            }
        }
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
private fun ContextMenuItem(label: String, color: Color = LiteGraphTheme.TextPrimary, onClick: () -> Unit) {
    var hovered by remember { mutableStateOf(false) }
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(if (hovered) LiteGraphTheme.AccentBlue.copy(alpha = 0.25f) else Color.Transparent)
            .onPointerEvent(PointerEventType.Enter) { hovered = true }
            .onPointerEvent(PointerEventType.Exit) { hovered = false }
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 4.dp),
    ) {
        Text(label, color = color, fontSize = 11.5.sp, lineHeight = 14.sp)
    }
}

/**
 * Slide-over History & Output Gallery drawer.
 */
@Composable
fun HistoryDrawerOverlay(state: GraphEditorState, modifier: Modifier = Modifier) {
    if (!state.showHistoryPanel) return
    val scope = rememberCoroutineScope()

    LaunchedEffect(Unit) {
        state.historyItems = state.client.fetchHistory()
    }

    Column(
        modifier = modifier
            .width(300.dp)
            .fillMaxHeight()
            .background(LiteGraphTheme.PanelBg)
            .border(1.dp, LiteGraphTheme.PanelBorder)
            .padding(10.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text("History", color = LiteGraphTheme.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 14.sp, modifier = Modifier.weight(1f))
            Text(
                "Refresh",
                color = LiteGraphTheme.AccentBlue,
                fontSize = 10.5.sp,
                modifier = Modifier
                    .clickable { scope.launch { state.historyItems = state.client.fetchHistory() } }
                    .padding(horizontal = 6.dp, vertical = 2.dp),
            )
            Text("✕", color = LiteGraphTheme.TextSecondary, modifier = Modifier.clickable { state.showHistoryPanel = false }.padding(4.dp))
        }
        Spacer(Modifier.height(8.dp))
        val historyListState = rememberLazyListState()
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            LazyColumn(
                state = historyListState,
                verticalArrangement = Arrangement.spacedBy(8.dp),
                contentPadding = PaddingValues(end = 10.dp),
                modifier = Modifier.fillMaxSize(),
            ) {
            items(state.historyItems) { item ->
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(6.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .padding(8.dp),
                ) {
                    Text("${item.promptId.take(8)} — ${item.status}", color = LiteGraphTheme.TextSecondary, fontSize = 11.sp)
                    Spacer(Modifier.height(6.dp))
                    for (ref in item.images) {
                        val key = "${ref.type}/${ref.subfolder}/${ref.filename}"
                        val bmp = state.imageCache[key]
                        LaunchedEffect(key) {
                            if (bmp == null) {
                                state.client.fetchImage(ref)?.let { state.putCachedImage(key, it) }
                            }
                        }
                        if (bmp != null) {
                            Image(
                                bitmap = bmp,
                                contentDescription = ref.filename,
                                contentScale = ContentScale.FillWidth,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 220.dp)
                                    .clip(RoundedCornerShape(4.dp))
                                    .clickable { state.lightboxBitmap = bmp },
                            )
                            Text(ref.filename, color = LiteGraphTheme.TextSecondary, fontSize = 10.sp)
                        }
                    }
                }
            }
            }
            VerticalScrollbar(
                adapter = rememberScrollbarAdapter(historyListState),
                modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                style = LiteGraphTheme.ScrollbarStyleDark,
            )
        }
    }
}

@Composable
fun ImageLightboxOverlay(state: GraphEditorState) {
    val bmp = state.lightboxBitmap ?: return
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xCC000000))
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) { state.lightboxBitmap = null }
            .padding(32.dp),
    ) {
        Image(
            bitmap = bmp,
            contentDescription = "Full preview",
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize(),
        )
    }
}

private var lastFileDialogDir: File = File(System.getProperty("user.home"))

internal suspend fun chooseFile(save: Boolean): File? = withContext(Dispatchers.IO) {
    val os = System.getProperty("os.name").orEmpty().lowercase()
    val picked: File? = if (os.contains("linux")) {
        chooseFileLinuxNative(save)
    } else {
        chooseFileAwt(save)
    }
    if (picked != null) {
        picked.parentFile?.takeIf { it.isDirectory }?.let { lastFileDialogDir = it }
    }
    picked
}

private fun chooseFileLinuxNative(save: Boolean): File? {
    val title = if (save) "Save Workflow JSON" else "Load Workflow JSON or PNG"
    val desktop = System.getenv("XDG_CURRENT_DESKTOP").orEmpty().lowercase()
    val hasKdialog = File("/usr/bin/kdialog").canExecute()
    val hasZenity = File("/usr/bin/zenity").canExecute()

    val startPath = if (save) {
        File(lastFileDialogDir, "workflow.json").absolutePath
    } else {
        lastFileDialogDir.absolutePath + "/"
    }

    val order = if (desktop.contains("kde") || desktop.contains("plasma")) {
        listOfNotNull(
            if (hasKdialog) "kdialog" else null,
            if (hasZenity) "zenity" else null,
        )
    } else {
        listOfNotNull(
            if (hasZenity) "zenity" else null,
            if (hasKdialog) "kdialog" else null,
        )
    }

    for (tool in order) {
        val cmd = when (tool) {
            "kdialog" -> if (save) {
                listOf("kdialog", "--title", title, "--getsavefilename", startPath, "*.json|ComfyUI Workflow (*.json)")
            } else {
                listOf("kdialog", "--title", title, "--getopenfilename", lastFileDialogDir.absolutePath, "*.json *.png|ComfyUI Workflows (*.json *.png)")
            }
            "zenity" -> if (save) {
                listOf("zenity", "--file-selection", "--save", "--confirm-overwrite", "--title=$title", "--filename=$startPath", "--file-filter=ComfyUI Workflow (*.json) | *.json")
            } else {
                listOf("zenity", "--file-selection", "--title=$title", "--filename=$startPath", "--file-filter=ComfyUI Workflows (*.json *.png) | *.json *.png")
            }
            else -> continue
        }

        val result = runCatching {
            val proc = ProcessBuilder(cmd).redirectErrorStream(false).start()
            val out = proc.inputStream.bufferedReader().readText().trim()
            val code = proc.waitFor()
            if (code == 0 && out.isNotEmpty()) File(out) else null
        }.getOrNull()

        // If user cancelled (code 1) or picked a file, don't fall through to a second dialog
        if (result != null) {
            return if (save && !result.name.endsWith(".json", ignoreCase = true)) {
                File(result.parentFile, "${result.name}.json")
            } else result
        }
        return null
    }
    return chooseFileAwt(save)
}

private fun chooseFileAwt(save: Boolean): File? {
    val dialog = FileDialog(null as Frame?, if (save) "Save Workflow JSON" else "Load Workflow JSON or PNG", if (save) FileDialog.SAVE else FileDialog.LOAD)
    dialog.directory = lastFileDialogDir.absolutePath
    if (save) dialog.file = "workflow.json"
    dialog.isVisible = true
    val dir = dialog.directory ?: return null
    val file = dialog.file ?: return null
    return File(dir, file)
}
