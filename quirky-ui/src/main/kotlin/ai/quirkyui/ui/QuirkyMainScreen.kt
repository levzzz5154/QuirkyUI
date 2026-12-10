package ai.quirkyui.ui

import ai.quirkyui.ui.canvas.NodeGraphCanvas
import ai.quirkyui.ui.client.QuirkyApiClient
import ai.quirkyui.ui.overlays.*
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.draganddrop.dragAndDropTarget
import androidx.compose.foundation.focusable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draganddrop.DragAndDropEvent
import androidx.compose.ui.draganddrop.DragAndDropTarget
import androidx.compose.ui.draganddrop.awtTransferable
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.key.*
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.awt.Image as AwtImage
import java.awt.datatransfer.DataFlavor
import java.awt.datatransfer.Transferable
import java.awt.dnd.DropTargetDragEvent
import java.awt.dnd.DropTargetDropEvent
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.URI
import javax.imageio.ImageIO
import kotlin.math.roundToInt

@OptIn(ExperimentalComposeUiApi::class)
private fun DragAndDropEvent.locationPx(density: Float): Offset? {
    val pt = when (val ne = nativeEvent) {
        is DropTargetDragEvent -> ne.location
        is DropTargetDropEvent -> ne.location
        else -> null
    } ?: return null
    return Offset(pt.x * density, pt.y * density)
}

private val URI_LIST_FLAVOR = runCatching {
    DataFlavor("text/uri-list;class=java.lang.String")
}.getOrNull()

private fun extractDroppedFiles(transferable: Transferable): List<File> {
    // 1. Standard OS file list (Dolphin, Nautilus, Finder, Explorer)
    if (transferable.isDataFlavorSupported(DataFlavor.javaFileListFlavor)) {
        @Suppress("UNCHECKED_CAST")
        val list = runCatching {
            transferable.getTransferData(DataFlavor.javaFileListFlavor) as? List<*>
        }.getOrNull()
        val files = list?.mapNotNull { it as? File }?.filter { it.exists() }.orEmpty()
        if (files.isNotEmpty()) return files
    }
    // 2. Linux X11 / Wayland / browser URI list (`file:///path/to/image.png`)
    val uriFlavor = URI_LIST_FLAVOR?.takeIf { transferable.isDataFlavorSupported(it) }
        ?: DataFlavor.stringFlavor.takeIf { transferable.isDataFlavorSupported(it) }
    if (uriFlavor != null) {
        val raw = runCatching { transferable.getTransferData(uriFlavor) as? String }.getOrNull().orEmpty()
        val files = raw.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("#") }
            .mapNotNull { line ->
                runCatching {
                    when {
                        line.startsWith("file://", ignoreCase = true) -> File(URI(line))
                        line.startsWith("/") -> File(line)
                        else -> null
                    }
                }.getOrNull()
            }
            .filter { it.isFile }
            .toList()
        if (files.isNotEmpty()) return files
    }
    return emptyList()
}

private fun extractDroppedRawImagePng(transferable: Transferable): ByteArray? {
    if (!transferable.isDataFlavorSupported(DataFlavor.imageFlavor)) return null
    val awtImg = runCatching { transferable.getTransferData(DataFlavor.imageFlavor) as? AwtImage }.getOrNull()
        ?: return null
    val w = awtImg.getWidth(null)
    val h = awtImg.getHeight(null)
    if (w <= 0 || h <= 0) return null
    val bi = if (awtImg is BufferedImage) {
        awtImg
    } else {
        BufferedImage(w, h, BufferedImage.TYPE_INT_ARGB).apply {
            val g = createGraphics()
            g.drawImage(awtImg, 0, 0, null)
            g.dispose()
        }
    }
    val baos = ByteArrayOutputStream()
    ImageIO.write(bi, "png", baos)
    return baos.toByteArray()
}

@OptIn(ExperimentalFoundationApi::class, ExperimentalComposeUiApi::class)
@Composable
fun QuirkyMainScreen(serverUrl: String) {
    val scope = rememberCoroutineScope()
    val client = remember(serverUrl) { QuirkyApiClient(serverUrl) }
    val state = remember(client) {
        GraphEditorState(client, scope, sessionFile = GraphEditorState.defaultSessionFile())
    }
    var viewportSize by remember { mutableStateOf(IntSize(1440, 900)) }
    val rootFocus = remember { FocusRequester() }
    val latestViewport by rememberUpdatedState(viewportSize)
    val latestDensity by rememberUpdatedState(LocalDensity.current.density)

    val dndTarget = remember(state) {
        object : DragAndDropTarget {
            override fun onEntered(event: DragAndDropEvent) {
                state.updateExternalDragHover(event.locationPx(latestDensity))
            }

            override fun onMoved(event: DragAndDropEvent) {
                state.updateExternalDragHover(event.locationPx(latestDensity))
            }

            override fun onExited(event: DragAndDropEvent) {
                state.updateExternalDragHover(null)
            }

            override fun onEnded(event: DragAndDropEvent) {
                state.updateExternalDragHover(null)
            }

            override fun onDrop(event: DragAndDropEvent): Boolean {
                val pos = event.locationPx(latestDensity) ?: state.lastPointerScreenPos
                val transferable = event.awtTransferable
                val files = extractDroppedFiles(transferable)
                if (files.isNotEmpty()) {
                    state.handleExternalDropFiles(files, pos, latestViewport)
                    return true
                }
                val rawPng = extractDroppedRawImagePng(transferable)
                if (rawPng != null) {
                    state.handleExternalDropImageBytes(
                        filename = "dropped_${System.currentTimeMillis()}.png",
                        bytes = rawPng,
                        dropScreenPos = pos,
                        viewportSize = latestViewport,
                    )
                    return true
                }
                state.updateExternalDragHover(null)
                return false
            }
        }
    }

    DisposableEffect(client) {
        state.requestCanvasFocus = { runCatching { rootFocus.requestFocus() } }
        val shutdownHook = Thread { runCatching { state.saveSessionNow() } }
        runCatching { Runtime.getRuntime().addShutdownHook(shutdownHook) }
        state.start()
        onDispose {
            state.saveSessionNow()
            runCatching { Runtime.getRuntime().removeShutdownHook(shutdownHook) }
            state.extensionManager.close()
            client.close()
        }
    }

    LaunchedEffect(
        state.isTextInputFocused,
        state.showSearchBox,
        state.showFindInGraph,
        state.inspectingNodePropertiesId,
        state.contextMenu,
    ) {
        if (!state.isTextInputFocused &&
            !state.showSearchBox &&
            !state.showFindInGraph &&
            state.inspectingNodePropertiesId == null &&
            state.contextMenu == null
        ) {
            runCatching { rootFocus.requestFocus() }
        }
    }

    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = LiteGraphTheme.AccentBlue,
            background = LiteGraphTheme.CanvasBg,
            surface = LiteGraphTheme.PanelBg,
        )
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(LiteGraphTheme.CanvasBg)
                .dragAndDropTarget(
                    shouldStartDragAndDrop = { true },
                    target = dndTarget,
                )
                .focusRequester(rootFocus)
                .focusable()
                .onPreviewKeyEvent { ev ->
                    if (state.maskEditorSession != null) return@onPreviewKeyEvent false
                    if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                    when {
                        ev.isCtrlPressed && ev.key == Key.Enter -> {
                            state.queuePrompt(); true
                        }
                        ev.isCtrlPressed && ev.key == Key.S -> {
                            if (state.currentWorkflowName == "untitled.json") {
                                state.showSaveAsDialog = true
                            } else {
                                state.saveCurrentWorkflow(state.currentWorkflowName)
                            }
                            true
                        }
                        ev.isCtrlPressed && ev.key == Key.F -> {
                            state.showFindInGraph = !state.showFindInGraph
                            state.showSearchBox = false
                            state.contextMenu = null
                            true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showSaveAsDialog && !state.showFindInGraph && state.editingGroupTitleId == null && state.editingNodeTitleId == null && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.isShiftPressed && ev.key == Key.Z -> {
                            state.redo(); true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showSaveAsDialog && !state.showFindInGraph && state.editingGroupTitleId == null && state.editingNodeTitleId == null && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && !ev.isShiftPressed && ev.key == Key.Z -> {
                            state.undo(); true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showSaveAsDialog && !state.showFindInGraph && state.editingGroupTitleId == null && state.editingNodeTitleId == null && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.Y -> {
                            state.redo(); true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.G -> {
                            state.convertSelectionToSubgraph() != null
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.C -> {
                            state.copySelectedNodes() > 0
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.X -> {
                            state.cutSelectedNodes() > 0
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.V -> {
                            state.pasteClipboard() > 0
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && (ev.key == Key.Delete || ev.key == Key.Backspace) -> {
                            state.deleteSelectedNodes(); true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.D -> {
                            state.cloneSelectedNodes(); true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.B -> {
                            state.toggleBypassSelected(); true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.isCtrlPressed && ev.key == Key.M -> {
                            state.toggleMuteSelected(); true
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && ev.key == Key.F2 -> {
                            when {
                                state.selectedGroupId != null -> {
                                    state.editingGroupTitleId = state.selectedGroupId
                                    true
                                }
                                state.selectedNodeIds.size == 1 -> {
                                    val target = state.nodes.firstOrNull { it.id == state.selectedNodeIds.first() }
                                    if (target != null && !state.isBoundaryNode(target)) {
                                        state.editingNodeTitleId = target.id
                                        true
                                    } else false
                                }
                                else -> false
                            }
                        }
                        !state.isTextInputFocused && !state.showSearchBox && !state.showFindInGraph && state.inspectingNodePropertiesId == null && ev.key == Key.Spacebar -> {
                            state.pendingLinkConnection = null
                            state.searchAnchorScreenPos = state.lastPointerScreenPos
                            state.searchSpawnWorldPos = state.screenToWorld(state.lastPointerScreenPos)
                            state.showSearchBox = true
                            true
                        }
                        ev.key == Key.Escape -> {
                            state.showSearchBox = false
                            state.showFindInGraph = false
                            state.pendingLinkConnection = null
                            state.showSaveAsDialog = false
                            state.showMissingNodesDialog = false
                            state.inspectingNodePropertiesId = null
                            state.contextMenu = null
                            state.lightboxBitmap = null
                            state.editingGroupTitleId = null
                            state.editingNodeTitleId = null
                            state.selectedGroupId = null
                            state.requestCanvasFocus()
                            true
                        }
                        else -> {
                            // Dispatch plugin-contributed global hotkeys (ComfyUI keybindings parity)
                            if (!state.isTextInputFocused) {
                                val matched = state.frontendExtensions.hotkeys().firstOrNull { hk ->
                                    hk.key == ev.key &&
                                        hk.ctrl == ev.isCtrlPressed &&
                                        hk.shift == ev.isShiftPressed &&
                                        hk.alt == ev.isAltPressed
                                }
                                matched != null && runCatching { matched.handler(state) }.getOrDefault(false)
                            } else false
                        }
                    }
                }
        ) {
            // Infinite Skia Nodes 1.0 Graph Canvas
            NodeGraphCanvas(
                state = state,
                onViewportChanged = { viewportSize = it },
                modifier = Modifier.fillMaxSize(),
            )

            // ComfyUI-style Left Sidebar Rail + Slide-Over Drawers (Workflows, Node Library, History, Settings)
            ComfyLeftSidebar(
                state = state,
                viewportSize = viewportSize,
                modifier = Modifier.align(Alignment.CenterStart),
            )

            // Multi-Tab Workflow Bar + Subgraph Breadcrumb Navigation Bar (shifts right when sidebar drawer is open)
            val leftInset = when (state.activeSidebarTab) {
                ai.quirkyui.ui.state.SidebarTab.NONE -> 56.dp
                ai.quirkyui.ui.state.SidebarTab.CUSTOM_NODES -> 440.dp
                ai.quirkyui.ui.state.SidebarTab.SETTINGS -> 480.dp
                else -> 342.dp
            }
            Column(
                verticalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier.align(Alignment.TopStart).padding(start = leftInset, top = 12.dp),
            ) {
                WorkflowTabBarOverlay(state = state)
                SubgraphBreadcrumbBar(state = state)
            }

            // Floating top-center execution progress bar (detached from nodes)
            if (state.settings.showProgressBar) {
                TopExecutionProgressBar(
                    state = state,
                    modifier = Modifier.align(Alignment.TopCenter).padding(top = 12.dp),
                )
            }

            // Draggable floating ComfyUI Queue panel
            ClassicFloatingQueuePanel(
                state = state,
                viewportSize = viewportSize,
                modifier = Modifier.align(Alignment.TopEnd).padding(12.dp),
            )

            // Interactive bottom-right Skia canvas minimap
            CanvasMinimapOverlay(
                state = state,
                viewportSize = viewportSize,
                modifier = Modifier.align(Alignment.BottomEnd).padding(end = 12.dp, bottom = 12.dp),
            )

            // Bottom-left mini help / zoom HUD (toggleable in Settings, avoids overlapping sidebar)
            if (state.settings.showZoomHud) {
                Box(
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(start = leftInset, bottom = 10.dp)
                        .background(LiteGraphTheme.PanelBg)
                        .padding(horizontal = 10.dp, vertical = 5.dp),
                ) {
                    Text(
                        text = "Zoom ${(state.zoom * 100).toInt()}%  •  ${state.currentWorkflowName}  •  Ctrl+F: Find  •  Ctrl+Drag: Select  •  Alt+Drag: Cut Wire  •  Ctrl+Z/Y: Undo/Redo  •  Ctrl+Enter: Queue",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 11.sp,
                    )
                }
            }

            // Double-click / Space / Right-click cursor-anchored Add Node Popup
            NodeSearchOverlay(state, viewportSize)

            // Ctrl+F Find-in-Graph quick jump overlay
            FindNodeInGraphOverlay(state, viewportSize)

            // Right-click Context Menu
            CanvasContextMenuOverlay(state, viewportSize)

            // In-UI Save As Dialog
            SaveWorkflowDialogOverlay(state)

            // Node Properties Inspector Dialog
            NodePropertiesDialogOverlay(state)

            // Missing Node Types Warning Dialog
            MissingNodesDialogOverlay(state)

            // Floating Slot/Widget Hover Tooltip
            HoverTooltipOverlay(state, viewportSize)

            // Full-size Image Lightbox
            ImageLightboxOverlay(state)

            // Interactive Full-Resolution Mask Editor
            MaskEditorOverlay(state)

            // Live OS drag-and-drop visual indicator pill near cursor
            state.externalDragScreenPos?.let { dragPos ->
                val targetNode = state.externalDragTargetNodeId?.let { id -> state.nodes.firstOrNull { it.id == id } }
                val hintText = state.externalDropHintForNode(targetNode)
                Box(
                    modifier = Modifier
                        .offset {
                            IntOffset(
                                (dragPos.x + 14f).roundToInt().coerceIn(12, (viewportSize.width - 340).coerceAtLeast(12)),
                                (dragPos.y + 14f).roundToInt().coerceIn(12, (viewportSize.height - 44).coerceAtLeast(12)),
                            )
                        }
                        .shadow(10.dp, RoundedCornerShape(6.dp))
                        .clip(RoundedCornerShape(6.dp))
                        .background(Color(0xEE182234))
                        .border(1.dp, LiteGraphTheme.AccentBlue, RoundedCornerShape(6.dp))
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                ) {
                    Text(
                        text = hintText,
                        color = Color.White,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }
        }
    }
}
