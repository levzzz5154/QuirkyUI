package ai.quirkyui.ui.overlays

import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.SidebarTab
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AccountTree
import androidx.compose.material.icons.rounded.Extension
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.onPointerEvent
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch

/**
 * ComfyUI-style left sidebar rail + slide-over drawers for:
 * - Workflows (in-UI save / save-as / open / templates / delete — no OS file dialog required)
 * - Node Library (categorized searchable tree of all built-in, KTS, and subgraph nodes)
 * - Queue / History Gallery
 * - Settings (Latent preview mode, default attention backend, snap-to-grid, server URL)
 */
@Composable
fun ComfyLeftSidebar(
    state: GraphEditorState,
    viewportSize: IntSize,
    modifier: Modifier = Modifier,
) {
    Row(modifier = modifier.fillMaxHeight()) {
        // ---- Left Icon Rail (44.dp) ----
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier
                .width(44.dp)
                .fillMaxHeight()
                .background(Color(0xFF191A1D))
                .border(1.dp, LiteGraphTheme.PanelBorder)
                .padding(vertical = 8.dp),
        ) {
            SidebarRailButton(
                icon = Icons.Rounded.FolderOpen,
                tooltip = "Workflows",
                active = state.activeSidebarTab == SidebarTab.WORKFLOWS,
            ) {
                state.activeSidebarTab = if (state.activeSidebarTab == SidebarTab.WORKFLOWS) SidebarTab.NONE else SidebarTab.WORKFLOWS
                if (state.activeSidebarTab == SidebarTab.WORKFLOWS) state.refreshWorkflows()
            }

            SidebarRailButton(
                icon = Icons.Rounded.AccountTree,
                tooltip = "Node Library",
                active = state.activeSidebarTab == SidebarTab.NODES,
            ) {
                state.activeSidebarTab = if (state.activeSidebarTab == SidebarTab.NODES) SidebarTab.NONE else SidebarTab.NODES
            }

            SidebarRailButton(
                icon = Icons.Rounded.Extension,
                tooltip = "Custom Nodes",
                active = state.activeSidebarTab == SidebarTab.CUSTOM_NODES,
            ) {
                state.activeSidebarTab = if (state.activeSidebarTab == SidebarTab.CUSTOM_NODES) SidebarTab.NONE else SidebarTab.CUSTOM_NODES
                if (state.activeSidebarTab == SidebarTab.CUSTOM_NODES) state.refreshCustomNodes()
            }

            SidebarRailButton(
                icon = Icons.Rounded.History,
                tooltip = "History & Queue",
                active = state.activeSidebarTab == SidebarTab.QUEUE_HISTORY,
            ) {
                state.activeSidebarTab = if (state.activeSidebarTab == SidebarTab.QUEUE_HISTORY) SidebarTab.NONE else SidebarTab.QUEUE_HISTORY
            }

            // Plugin-contributed custom sidebar tabs (ComfyUI `registerSidebarTab` parity)
            @Suppress("UNUSED_VARIABLE")
            val extRev = state.frontendExtensions.revision
            val pluginTabs = state.frontendExtensions.sidebarTabs()
            for (ptab in pluginTabs) {
                val isActive = state.activeSidebarTab == SidebarTab.PLUGIN && state.activePluginSidebarTabId == ptab.id
                SidebarRailButton(
                    icon = ptab.icon,
                    tooltip = ptab.tooltip,
                    active = isActive,
                ) {
                    if (isActive) {
                        state.activeSidebarTab = SidebarTab.NONE
                        state.activePluginSidebarTabId = null
                    } else {
                        state.activePluginSidebarTabId = ptab.id
                        state.activeSidebarTab = SidebarTab.PLUGIN
                    }
                }
            }

            Spacer(Modifier.weight(1f))

            SidebarRailButton(
                icon = Icons.Rounded.Settings,
                tooltip = "Settings",
                active = state.activeSidebarTab == SidebarTab.SETTINGS,
            ) {
                state.activeSidebarTab = if (state.activeSidebarTab == SidebarTab.SETTINGS) SidebarTab.NONE else SidebarTab.SETTINGS
                if (state.activeSidebarTab == SidebarTab.SETTINGS) state.refreshModelPaths()
            }
        }

        // ---- Slide-over Panel Content ----
        when (state.activeSidebarTab) {
            SidebarTab.WORKFLOWS -> WorkflowsSidebarPanel(state, viewportSize)
            SidebarTab.NODES -> NodeLibrarySidebarPanel(state, viewportSize)
            SidebarTab.CUSTOM_NODES -> CustomNodesSidebarPanel(state, viewportSize)
            SidebarTab.QUEUE_HISTORY -> HistoryDrawerOverlay(state)
            SidebarTab.SETTINGS -> SettingsSidebarPanel(state)
            SidebarTab.PLUGIN -> {
                val activeTab = state.frontendExtensions.sidebarTabs()
                    .firstOrNull { it.id == state.activePluginSidebarTabId }
                if (activeTab != null) {
                    Column(
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier
                            .width(340.dp)
                            .fillMaxHeight()
                            .background(LiteGraphTheme.PanelBg)
                            .border(1.dp, LiteGraphTheme.PanelBorder)
                            .padding(12.dp),
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                            Text(
                                activeTab.title,
                                color = LiteGraphTheme.TextPrimary,
                                fontWeight = FontWeight.Bold,
                                fontSize = 14.sp,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                "✕",
                                color = LiteGraphTheme.TextSecondary,
                                modifier = Modifier.clickable {
                                    state.activeSidebarTab = SidebarTab.NONE
                                    state.activePluginSidebarTabId = null
                                }.padding(4.dp),
                            )
                        }
                        HorizontalDivider(color = LiteGraphTheme.PanelBorder)
                        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                            activeTab.content(state, viewportSize)
                        }
                    }
                }
            }
            SidebarTab.NONE -> Unit
        }
    }
}

@OptIn(ExperimentalComposeUiApi::class, ExperimentalFoundationApi::class)
@Composable
private fun SidebarRailButton(
    icon: ImageVector,
    tooltip: String,
    active: Boolean,
    onClick: () -> Unit,
) {
    var hovered by remember { mutableStateOf(false) }
    TooltipArea(
        tooltip = {
            Box(
                modifier = Modifier
                    .shadow(6.dp, RoundedCornerShape(4.dp))
                    .clip(RoundedCornerShape(4.dp))
                    .background(Color(0xFF1F222A))
                    .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(4.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            ) {
                Text(tooltip, color = LiteGraphTheme.TextPrimary, fontSize = 11.sp)
            }
        },
        delayMillis = 300,
    ) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .size(32.dp)
                .clip(RoundedCornerShape(6.dp))
                .background(
                    when {
                        active -> LiteGraphTheme.AccentBlue.copy(alpha = 0.26f)
                        hovered -> Color(0xFF2B2D33)
                        else -> Color.Transparent
                    }
                )
                .border(
                    width = 1.dp,
                    color = if (active) LiteGraphTheme.AccentBlue else Color.Transparent,
                    shape = RoundedCornerShape(6.dp),
                )
                .onPointerEvent(PointerEventType.Enter) { hovered = true }
                .onPointerEvent(PointerEventType.Exit) { hovered = false }
                .clickable(onClick = onClick),
        ) {
            Icon(
                imageVector = icon,
                contentDescription = tooltip,
                tint = if (active) LiteGraphTheme.AccentBlue else LiteGraphTheme.TextPrimary.copy(alpha = 0.85f),
                modifier = Modifier.size(19.dp),
            )
        }
    }
}

@Composable
private fun WorkflowsSidebarPanel(state: GraphEditorState, viewportSize: IntSize) {
    val scope = rememberCoroutineScope()
    var query by remember { mutableStateOf("") }

    Column(
        verticalArrangement = Arrangement.spacedBy(8.dp),
        modifier = Modifier
            .width(284.dp)
            .fillMaxHeight()
            .background(LiteGraphTheme.PanelBg)
            .border(1.dp, LiteGraphTheme.PanelBorder)
            .padding(10.dp),
    ) {
        // Header
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text("Workflows", color = LiteGraphTheme.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 14.sp, modifier = Modifier.weight(1f))
            Text("✕", color = LiteGraphTheme.TextSecondary, modifier = Modifier.clickable { state.activeSidebarTab = SidebarTab.NONE }.padding(4.dp))
        }

        // Active workflow badge + In-UI Save / Save As / New buttons
        Column(
            verticalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(6.dp))
                .background(LiteGraphTheme.WidgetBg)
                .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(6.dp))
                .padding(8.dp),
        ) {
            Text(
                text = "Active: ${state.currentWorkflowName}",
                color = LiteGraphTheme.TextPrimary,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
                SidebarActionChip("Save", accent = true, modifier = Modifier.weight(1f)) {
                    if (state.currentWorkflowName == "untitled.json") {
                        state.showSaveAsDialog = true
                    } else {
                        state.saveCurrentWorkflow(state.currentWorkflowName)
                    }
                }
                SidebarActionChip("Save As", modifier = Modifier.weight(1f)) {
                    state.showSaveAsDialog = true
                }
                SidebarActionChip("New Tab", modifier = Modifier.weight(0.95f)) {
                    state.newWorkflowTab()
                }
            }
        }

        // Filter box
        SidebarSearchInput(
            value = query,
            onValueChange = { query = it },
            placeholder = "Filter workflows...",
            state = state,
        )

        // Templates + Saved Workflows list
        val filteredSaved = remember(query, state.savedWorkflows) {
            val q = query.trim()
            if (q.isEmpty()) state.savedWorkflows
            else state.savedWorkflows.filter { it.name.contains(q, ignoreCase = true) }
        }

        val wfListState = rememberLazyListState()
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            LazyColumn(
                state = wfListState,
                verticalArrangement = Arrangement.spacedBy(4.dp),
                contentPadding = PaddingValues(end = 10.dp),
                modifier = Modifier.fillMaxSize(),
            ) {
            item {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth().padding(top = 2.dp, bottom = 2.dp),
                ) {
                    Text(
                        "OPEN WORKFLOWS (${state.workflowTabs.size})",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.weight(1f),
                    )
                    Text(
                        "+ New",
                        color = LiteGraphTheme.AccentBlue,
                        fontSize = 10.sp,
                        modifier = Modifier.clickable { state.newWorkflowTab() },
                    )
                }
            }
            items(state.workflowTabs.indices.toList(), key = { idx -> "open_tab_${state.workflowTabs.getOrNull(idx)?.id ?: idx}" }) { idx ->
                val tab = state.workflowTabs.getOrNull(idx)
                if (tab != null) {
                    val isActive = idx == state.activeTabIndex
                    val displayName = (if (isActive) state.currentWorkflowName else tab.name).removeSuffix(".json")
                    SidebarListRow(
                        title = if (tab.dirty) "● $displayName" else displayName,
                        badge = if (isActive) "active" else null,
                        badgeColor = LiteGraphTheme.AccentBlue,
                        isSelected = isActive,
                        onDelete = if (state.workflowTabs.size > 1) {
                            { state.closeWorkflowTab(idx) }
                        } else null,
                        onClick = { state.switchWorkflowTab(idx) },
                    )
                }
            }

            item {
                Text("TEMPLATES", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(top = 8.dp, bottom = 2.dp))
            }
            val templates = listOf(
                "ACE Music v1 Flash (Text-to-Music, 48kHz Stereo)" to { state.loadAceMusicFlashTemplate() },
                "Flux 2 Klein (FP8/NVFP4 + Qwen3-8B)" to { state.loadFlux2KleinTemplate() },
                "Qwen-Image 2.1 (INT8-ConvRot + Qwen3-VL-8B)" to { state.loadQwenImage21Template() },
                "PiD 1.5 (4-Step Pixel Diffusion Upscale)" to { state.loadPidUpscaleTemplate() },
                "Tiled Upscale (RCAN + Steudio DaC)" to { state.loadSteudioTiledUpscaleTemplate() },
                "Krea 2 (INT8-ConvRot + Qwen3-VL-4B)" to { state.loadKrea2Template() },
                "MOSS-Image + Bounding Box Editor" to { state.loadMossBboxTemplate() },
                "MOSS-Image INT8-ConvRot + aimdo" to { state.loadMossImageTemplate() },
                "Anima (Qwen3 + MiniTrainDiT + Wan 2.1)" to { state.loadAnimaTemplate() },
                "SDXL v-pred (NoobAI / Rouwei)" to { state.loadSdxlTemplate(false) },
                "SDXL + ColorGrade (.quirky.kts)" to { state.loadSdxlTemplate(true) },
            ).filter { query.isBlank() || it.first.contains(query.trim(), ignoreCase = true) }

            items(templates) { (label, loader) ->
                SidebarListRow(
                    title = label,
                    badge = "template",
                    badgeColor = LiteGraphTheme.AccentBlue,
                    onClick = {
                        loader()
                        state.fitView(viewportSize.width.toFloat(), viewportSize.height.toFloat())
                    },
                )
            }

            item {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth().padding(top = 8.dp, bottom = 2.dp),
                ) {
                    Text(
                        "SAVED WORKFLOWS (${filteredSaved.size})",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.weight(1f),
                    )
                    Text(
                        "Refresh",
                        color = LiteGraphTheme.AccentBlue,
                        fontSize = 10.sp,
                        modifier = Modifier.clickable { state.refreshWorkflows() },
                    )
                }
            }

            if (filteredSaved.isEmpty()) {
                item {
                    Text(
                        "No saved workflows yet — click Save As above.",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 11.sp,
                        modifier = Modifier.padding(vertical = 6.dp),
                    )
                }
            } else {
                items(filteredSaved, key = { it.name }) { entry ->
                    SidebarListRow(
                        title = entry.name.removeSuffix(".json"),
                        badge = entry.source,
                        badgeColor = if (entry.source == "quirkyui") LiteGraphTheme.AccentGreen else Color(0xFFB39DDB),
                        isSelected = entry.name == state.currentWorkflowName,
                        onDelete = if (entry.source == "quirkyui") {
                            { state.deleteSavedWorkflow(entry.name) }
                        } else null,
                        onClick = {
                            state.openSavedWorkflow(entry.name, viewportSize.width.toFloat(), viewportSize.height.toFloat())
                        },
                    )
                }
            }
            }
            VerticalScrollbar(
                adapter = rememberScrollbarAdapter(wfListState),
                modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                style = LiteGraphTheme.ScrollbarStyleDark,
            )
        }

        HorizontalDivider(color = LiteGraphTheme.PanelBorder)
        // Optional external file import/export (Workflow JSON, PNG metadata, or ComfyUI API Prompt JSON)
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
            SidebarActionChip("Import...", modifier = Modifier.weight(1f)) {
                scope.launch {
                    chooseFile(save = false)?.let {
                        state.loadFromFile(it)
                        state.fitView(viewportSize.width.toFloat(), viewportSize.height.toFloat())
                    }
                    state.requestCanvasFocus()
                }
            }
            SidebarActionChip("Export...", modifier = Modifier.weight(1f)) {
                scope.launch {
                    chooseFile(save = true)?.let { state.saveToFile(it) }
                    state.requestCanvasFocus()
                }
            }
            SidebarActionChip("Export API", modifier = Modifier.weight(1f)) {
                scope.launch {
                    chooseFile(save = true)?.let { state.saveApiPromptToFile(it) }
                    state.requestCanvasFocus()
                }
            }
        }
    }
}

@Composable
private fun NodeLibrarySidebarPanel(state: GraphEditorState, viewportSize: IntSize) {
    var query by remember { mutableStateOf("") }

    Column(
        verticalArrangement = Arrangement.spacedBy(8.dp),
        modifier = Modifier
            .width(284.dp)
            .fillMaxHeight()
            .background(LiteGraphTheme.PanelBg)
            .border(1.dp, LiteGraphTheme.PanelBorder)
            .padding(10.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text("Node Library (${state.schemas.size})", color = LiteGraphTheme.TextPrimary, fontWeight = FontWeight.Bold, fontSize = 14.sp, modifier = Modifier.weight(1f))
            Text("✕", color = LiteGraphTheme.TextSecondary, modifier = Modifier.clickable { state.activeSidebarTab = SidebarTab.NONE }.padding(4.dp))
        }

        SidebarSearchInput(
            value = query,
            onValueChange = { query = it },
            placeholder = "Search nodes...",
            state = state,
        )

        val extRev = state.frontendExtensions.revision
        val grouped = remember(query, state.schemas, state.subgraphs.size, extRev) {
            val q = query.trim().lowercase()
            val items = mutableListOf<Triple<String, String, String>>() // (category, classType, displayName)
            state.subgraphs.values.forEach { sg ->
                if (q.isEmpty() || sg.name.lowercase().contains(q) || "subgraph".contains(q)) {
                    items.add(Triple("subgraphs", sg.id, "${sg.name} [SG]"))
                }
            }
            val schemaTypes = state.schemas.keys
            state.frontendExtensions.virtualNodes().forEach { spec ->
                if (spec.classType !in schemaTypes && !state.frontendExtensions.isHiddenFromSearch(spec.classType)) {
                    val cat = spec.category.ifBlank { "utils" }
                    if (q.isEmpty() || spec.classType.lowercase().contains(q) || spec.displayName.lowercase().contains(q) || cat.lowercase().contains(q)) {
                        items.add(Triple(cat, spec.classType, spec.displayName))
                    }
                }
            }
            state.schemas.values.forEach { s ->
                if (!state.frontendExtensions.isHiddenFromSearch(s.classType)) {
                    if (q.isEmpty() || s.classType.lowercase().contains(q) || s.displayName.lowercase().contains(q) || s.category.lowercase().contains(q)) {
                        items.add(Triple(s.category.ifBlank { "other" }, s.classType, s.displayName))
                    }
                }
            }
            items.groupBy { it.first }.toSortedMap()
        }

        val nodeListState = rememberLazyListState()
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            LazyColumn(
                state = nodeListState,
                verticalArrangement = Arrangement.spacedBy(3.dp),
                contentPadding = PaddingValues(end = 10.dp),
                modifier = Modifier.fillMaxSize(),
            ) {
            for ((cat, list) in grouped) {
                item(key = "cat_$cat") {
                    Text(
                        cat.uppercase(),
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.padding(top = 6.dp, bottom = 2.dp),
                    )
                }
                items(list.sortedBy { it.third.lowercase() }, key = { "nd_${it.second}" }) { (_, cls, disp) ->
                    SidebarListRow(
                        title = disp,
                        badge = if (cls in state.subgraphs) "SG" else null,
                        badgeColor = Color(0xFF38BDF8),
                        onClick = {
                            val center = state.screenToWorld(
                                androidx.compose.ui.geometry.Offset(viewportSize.width * 0.5f, viewportSize.height * 0.5f)
                            )
                            val created = state.addNode(cls, center.x - 120f, center.y - 60f)
                            state.selectedNodeIds.clear()
                            state.selectedNodeIds.add(created.id)
                            state.statusMessage = "Added $disp"
                            state.requestCanvasFocus()
                        },
                    )
                }
            }
            }
            VerticalScrollbar(
                adapter = rememberScrollbarAdapter(nodeListState),
                modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                style = LiteGraphTheme.ScrollbarStyleDark,
            )
        }
    }
}

/**
 * Floating breadcrumb bar shown at top-left when editing inside a Subgraph.
 */
@Composable
fun SubgraphBreadcrumbBar(
    state: GraphEditorState,
    modifier: Modifier = Modifier,
) {
    if (state.subgraphStack.isEmpty()) return
    @Suppress("UNUSED_VARIABLE")
    val rev = state.subgraphIoRevision
    val crumbs = state.breadcrumbs()
    val sg = state.activeSubgraph()
    var editingName by remember(sg?.id) { mutableStateOf(false) }
    var nameDraft by remember(sg?.id, sg?.name) { mutableStateOf(sg?.name ?: "") }
    val nameFocusRequester = remember { FocusRequester() }
    var nameEverFocused by remember(sg?.id, editingName) { mutableStateOf(false) }

    LaunchedEffect(sg?.id, editingName) {
        if (editingName) {
            runCatching { nameFocusRequester.requestFocus() }
        }
    }

    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        modifier = modifier
            .shadow(8.dp, RoundedCornerShape(6.dp))
            .clip(RoundedCornerShape(6.dp))
            .background(Color(0xFF1A2530))
            .border(1.dp, Color(0xFF38BDF8), RoundedCornerShape(6.dp))
            .padding(horizontal = 10.dp, vertical = 5.dp),
    ) {
        Text(
            text = "← Back",
            color = Color(0xFF38BDF8),
            fontSize = 11.5.sp,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier
                .clip(RoundedCornerShape(4.dp))
                .background(Color(0xFF123244))
                .clickable {
                    editingName = false
                    state.navigateToBreadcrumb(state.subgraphStack.size - 1)
                }
                .padding(horizontal = 7.dp, vertical = 2.dp),
        )
        crumbs.forEachIndexed { idx, label ->
            if (idx > 0) {
                Text("›", color = LiteGraphTheme.TextSecondary, fontSize = 12.sp)
            }
            val isLast = idx == crumbs.lastIndex
            if (isLast && sg != null && editingName) {
                Box(
                    contentAlignment = Alignment.CenterStart,
                    modifier = Modifier
                        .widthIn(min = 100.dp, max = 200.dp)
                        .height(22.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .border(1.dp, LiteGraphTheme.AccentBlue, RoundedCornerShape(4.dp))
                        .padding(horizontal = 6.dp),
                ) {
                    BasicTextField(
                        value = nameDraft,
                        onValueChange = { nameDraft = it },
                        singleLine = true,
                        textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 11.5.sp, fontWeight = FontWeight.Bold),
                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                        modifier = Modifier
                            .fillMaxWidth()
                            .focusRequester(nameFocusRequester)
                            .onFocusChanged { fs ->
                                state.isTextInputFocused = fs.isFocused
                                if (fs.isFocused) {
                                    nameEverFocused = true
                                } else if (nameEverFocused && editingName) {
                                    if (nameDraft.isNotBlank()) state.renameActiveSubgraph(nameDraft)
                                    editingName = false
                                }
                            }
                            .onPreviewKeyEvent { ev ->
                                if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                                when (ev.key) {
                                    Key.Enter -> {
                                        if (nameDraft.isNotBlank()) state.renameActiveSubgraph(nameDraft)
                                        editingName = false
                                        state.isTextInputFocused = false
                                        state.requestCanvasFocus()
                                        true
                                    }
                                    Key.Escape -> {
                                        nameDraft = sg.name
                                        editingName = false
                                        state.isTextInputFocused = false
                                        state.requestCanvasFocus()
                                        true
                                    }
                                    else -> false
                                }
                            },
                    )
                }
            } else if (isLast && sg != null) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .clickable {
                            nameDraft = sg.name
                            editingName = true
                        }
                        .padding(horizontal = 4.dp, vertical = 1.dp),
                ) {
                    Text(
                        text = label,
                        color = LiteGraphTheme.TextPrimary,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Bold,
                    )
                    Text(
                        text = "✎",
                        color = Color(0xFF7DD3FC).copy(alpha = 0.8f),
                        fontSize = 10.sp,
                    )
                }
            } else {
                Text(
                    text = label,
                    color = Color(0xFF7DD3FC),
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier.clickable { state.navigateToBreadcrumb(idx) },
                )
            }
        }
    }
}

/**
 * In-UI Save As dialog (no OS file dialog!).
 */
@Composable
fun SaveWorkflowDialogOverlay(state: GraphEditorState) {
    if (!state.showSaveAsDialog) return
    var fileName by remember(state.currentWorkflowName) {
        mutableStateOf(state.currentWorkflowName.removeSuffix(".json"))
    }

    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0x88000000))
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) {
                state.showSaveAsDialog = false
                state.requestCanvasFocus()
            },
    ) {
        Column(
            verticalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .width(340.dp)
                .shadow(16.dp, RoundedCornerShape(8.dp))
                .clip(RoundedCornerShape(8.dp))
                .background(LiteGraphTheme.PanelBg)
                .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(8.dp))
                .clickable(enabled = false) {}
                .padding(14.dp),
        ) {
            Text("Save Workflow", color = LiteGraphTheme.TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.Bold)
            Text(
                "Saves directly to user/default/workflows/ (in-UI library).",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 11.sp,
            )
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(5.dp))
                    .background(LiteGraphTheme.WidgetBg)
                    .border(1.dp, LiteGraphTheme.AccentBlue, RoundedCornerShape(5.dp))
                    .padding(horizontal = 8.dp, vertical = 7.dp),
            ) {
                BasicTextField(
                    value = fileName,
                    onValueChange = { fileName = it },
                    singleLine = true,
                    textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 12.5.sp, fontFamily = FontFamily.Monospace),
                    cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                    modifier = Modifier
                        .fillMaxWidth()
                        .onFocusChanged { state.isTextInputFocused = it.isFocused },
                )
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                SidebarActionChip("Cancel", modifier = Modifier.weight(1f)) {
                    state.showSaveAsDialog = false
                    state.requestCanvasFocus()
                }
                SidebarActionChip("Save", accent = true, modifier = Modifier.weight(1f)) {
                    val clean = fileName.trim().ifBlank { "workflow" }
                    state.saveCurrentWorkflow(clean)
                    state.showSaveAsDialog = false
                    state.requestCanvasFocus()
                }
            }
        }
    }
}

@Composable
internal fun SettingsSectionTitle(text: String) {
    Text(text, color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
}

@Composable
internal fun SettingsOptionRow(label: String, selected: Boolean, onClick: () -> Unit) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(5.dp))
            .background(if (selected) LiteGraphTheme.AccentBlue.copy(alpha = 0.22f) else LiteGraphTheme.WidgetBg)
            .border(1.dp, if (selected) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 9.dp, vertical = 6.dp),
    ) {
        Box(
            modifier = Modifier
                .size(8.dp)
                .clip(CircleShape)
                .background(if (selected) LiteGraphTheme.AccentBlue else Color(0xFF4A4D56))
        )
        Spacer(Modifier.width(8.dp))
        Text(
            text = label,
            color = if (selected) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
            fontSize = 11.5.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
        )
    }
}

@Composable
internal fun SettingsToggleRow(
    label: String,
    checked: Boolean,
    subtitle: String? = null,
    onToggle: (Boolean) -> Unit,
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(5.dp))
            .background(LiteGraphTheme.WidgetBg)
            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
            .clickable { onToggle(!checked) }
            .padding(horizontal = 9.dp, vertical = 6.dp),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(label, color = LiteGraphTheme.TextPrimary, fontSize = 11.5.sp)
            if (!subtitle.isNullOrBlank()) {
                Text(
                    subtitle,
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 9.5.sp,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
        Spacer(Modifier.width(8.dp))
        Text(
            if (checked) "ON" else "OFF",
            color = if (checked) LiteGraphTheme.AccentGreen else LiteGraphTheme.TextSecondary,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
internal fun SidebarSearchInput(
    value: String,
    onValueChange: (String) -> Unit,
    placeholder: String,
    state: GraphEditorState,
) {
    Box(
        contentAlignment = Alignment.CenterStart,
        modifier = Modifier
            .fillMaxWidth()
            .height(26.dp)
            .clip(RoundedCornerShape(5.dp))
            .background(LiteGraphTheme.WidgetBg)
            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
            .padding(horizontal = 8.dp),
    ) {
        if (value.isEmpty()) {
            Text(placeholder, color = LiteGraphTheme.TextSecondary.copy(alpha = 0.7f), fontSize = 11.sp)
        }
        BasicTextField(
            value = value,
            onValueChange = onValueChange,
            singleLine = true,
            textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 11.5.sp),
            cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
            modifier = Modifier
                .fillMaxWidth()
                .onFocusChanged { state.isTextInputFocused = it.isFocused },
        )
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
private fun SidebarListRow(
    title: String,
    badge: String? = null,
    badgeColor: Color = LiteGraphTheme.AccentBlue,
    isSelected: Boolean = false,
    onDelete: (() -> Unit)? = null,
    onClick: () -> Unit,
) {
    var hovered by remember { mutableStateOf(false) }
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .height(26.dp)
            .clip(RoundedCornerShape(4.dp))
            .background(
                when {
                    isSelected -> LiteGraphTheme.AccentBlue.copy(alpha = 0.22f)
                    hovered -> Color(0xFF2B2D34)
                    else -> Color(0xFF212226)
                }
            )
            .onPointerEvent(PointerEventType.Enter) { hovered = true }
            .onPointerEvent(PointerEventType.Exit) { hovered = false }
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp),
    ) {
        Text(
            text = title,
            color = LiteGraphTheme.TextPrimary,
            fontSize = 11.5.sp,
            lineHeight = 14.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f),
        )
        if (badge != null) {
            Spacer(Modifier.width(6.dp))
            Text(
                text = badge,
                color = badgeColor,
                fontSize = 9.5.sp,
                lineHeight = 11.sp,
                fontWeight = FontWeight.Medium,
            )
        }
        if (onDelete != null && hovered) {
            Spacer(Modifier.width(6.dp))
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier
                    .size(16.dp)
                    .clip(RoundedCornerShape(3.dp))
                    .clickable(onClick = onDelete),
            ) {
                Text(
                    text = "✕",
                    color = LiteGraphTheme.AccentRed,
                    fontSize = 10.sp,
                    lineHeight = 10.sp,
                )
            }
        }
    }
}

@Composable
internal fun SidebarActionChip(
    label: String,
    accent: Boolean = false,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .height(26.dp)
            .clip(RoundedCornerShape(5.dp))
            .background(if (accent) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBg)
            .border(1.dp, if (accent) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp),
    ) {
        Text(
            text = label,
            color = if (accent) Color.White else LiteGraphTheme.TextPrimary,
            fontSize = 11.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}
