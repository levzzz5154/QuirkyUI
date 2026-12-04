package ai.quirkyui.ui.overlays

import ai.quirkyui.core.CustomNodePackDto
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.SidebarTab
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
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
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.onPointerEvent
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import java.io.File

private enum class PackFilter(val label: String) {
    ALL("All"),
    ACTIVE("Active"),
    DISABLED("Disabled"),
    ERRORS("Errors"),
    JAR("JAR"),
    KTS("KTS"),
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun CustomNodesSidebarPanel(
    state: GraphEditorState,
    viewportSize: IntSize,
) {
    val scope = rememberCoroutineScope()
    var query by remember { mutableStateOf("") }
    var filter by remember { mutableStateOf(PackFilter.ALL) }
    var showCreateBox by remember { mutableStateOf(false) }
    var newScriptName by remember { mutableStateOf("") }
    var showUrlBox by remember { mutableStateOf(false) }
    var installUrlText by remember { mutableStateOf("") }
    val expandedPackIds = remember { mutableStateMapOf<String, Boolean>() }
    var confirmDeleteId by remember { mutableStateOf<String?>(null) }
    val listState = rememberLazyListState()

    LaunchedEffect(Unit) {
        state.refreshCustomNodes()
    }

    val inv = state.customNodesInventory
    val allPacks = inv?.packs ?: emptyList()

    val filteredPacks = remember(allPacks, query, filter) {
        val q = query.trim().lowercase()
        allPacks.filter { pack ->
            val filterOk = when (filter) {
                PackFilter.ALL -> true
                PackFilter.ACTIVE -> pack.enabled && pack.status != "error"
                PackFilter.DISABLED -> !pack.enabled
                PackFilter.ERRORS -> pack.status == "error" || pack.errors.isNotEmpty()
                PackFilter.JAR -> pack.kind == "jar"
                PackFilter.KTS -> pack.kind == "kts"
            }
            if (!filterOk) return@filter false
            if (q.isEmpty()) return@filter true
            pack.name.lowercase().contains(q) ||
                pack.filename.lowercase().contains(q) ||
                pack.id.lowercase().contains(q) ||
                pack.nodes.any { it.classType.lowercase().contains(q) || it.displayName.lowercase().contains(q) } ||
                pack.samplers.any { it.lowercase().contains(q) } ||
                pack.schedulers.any { it.lowercase().contains(q) } ||
                pack.loaders.any { it.lowercase().contains(q) }
        }
    }

    Column(
        verticalArrangement = Arrangement.spacedBy(8.dp),
        modifier = Modifier
            .width(384.dp)
            .fillMaxHeight()
            .background(LiteGraphTheme.PanelBg)
            .border(1.dp, LiteGraphTheme.PanelBorder)
            .padding(10.dp),
    ) {
        // ---- Header ----
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text(
                "Custom Nodes",
                color = LiteGraphTheme.TextPrimary,
                fontWeight = FontWeight.Bold,
                fontSize = 14.sp,
                modifier = Modifier.weight(1f),
            )
            if (inv != null) {
                Text(
                    "${inv.enabledPacks}/${inv.totalPacks} packs • ${inv.totalCustomNodes} nodes",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 10.5.sp,
                    modifier = Modifier.padding(end = 6.dp),
                )
            }
            Text(
                "✕",
                color = LiteGraphTheme.TextSecondary,
                modifier = Modifier.clickable { state.activeSidebarTab = SidebarTab.NONE }.padding(4.dp),
            )
        }

        // ---- Action Toolbar ----
        Row(horizontalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.fillMaxWidth()) {
            SidebarActionChip(
                label = if (state.customNodesBusy) "Working..." else "Reload",
                accent = true,
                modifier = Modifier.weight(0.9f),
            ) {
                if (!state.customNodesBusy) state.reloadCustomNodePack(null)
            }
            SidebarActionChip(
                label = "+ KTS",
                modifier = Modifier.weight(0.75f),
            ) {
                showCreateBox = !showCreateBox
                if (showCreateBox) showUrlBox = false
            }
            SidebarActionChip(
                label = "Git/URL",
                modifier = Modifier.weight(0.9f),
            ) {
                showUrlBox = !showUrlBox
                if (showUrlBox) showCreateBox = false
            }
            SidebarActionChip(
                label = "File...",
                modifier = Modifier.weight(0.75f),
            ) {
                scope.launch {
                    choosePluginFile()?.let { file ->
                        state.installCustomNodeFile(file)
                    }
                    state.requestCanvasFocus()
                }
            }
            SidebarActionChip(
                label = "Folder",
                modifier = Modifier.weight(0.75f),
            ) {
                val dir = inv?.customNodesDir?.let(::File) ?: ai.quirkyui.core.FolderPaths.customNodesDir
                dir.mkdirs()
                openInSystemDesktop(dir)
            }
        }

        // ---- Inline Create New .quirky.kts Script Box ----
        if (showCreateBox) {
            Column(
                verticalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(6.dp))
                    .background(Color(0xFF1D2430))
                    .border(1.dp, LiteGraphTheme.AccentBlue.copy(alpha = 0.65f), RoundedCornerShape(6.dp))
                    .padding(8.dp),
            ) {
                Text(
                    "New Hot-Reloadable .quirky.kts Script",
                    color = LiteGraphTheme.TextPrimary,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Box(
                        contentAlignment = Alignment.CenterStart,
                        modifier = Modifier
                            .weight(1f)
                            .height(26.dp)
                            .clip(RoundedCornerShape(4.dp))
                            .background(LiteGraphTheme.WidgetBg)
                            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                            .padding(horizontal = 7.dp),
                    ) {
                        if (newScriptName.isEmpty()) {
                            Text("my_custom_node", color = LiteGraphTheme.TextSecondary.copy(alpha = 0.6f), fontSize = 11.sp)
                        }
                        BasicTextField(
                            value = newScriptName,
                            onValueChange = { newScriptName = it },
                            singleLine = true,
                            textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 11.5.sp, fontFamily = FontFamily.Monospace),
                            cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                            modifier = Modifier
                                .fillMaxWidth()
                                .onFocusChanged { state.isTextInputFocused = it.isFocused },
                        )
                    }
                    SidebarActionChip("Create", accent = true) {
                        val name = newScriptName.trim().ifBlank { "my_custom_node" }
                        state.createCustomNodeScript(name) {
                            newScriptName = ""
                            showCreateBox = false
                        }
                    }
                }
            }
        }

        // ---- Inline Install from Git Repo or Direct .jar / .quirky.kts URL ----
        if (showUrlBox) {
            Column(
                verticalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(6.dp))
                    .background(Color(0xFF1D2430))
                    .border(1.dp, LiteGraphTheme.AccentBlue.copy(alpha = 0.65f), RoundedCornerShape(6.dp))
                    .padding(8.dp),
            ) {
                Text(
                    "Install from Git Repo or .jar / .quirky.kts URL",
                    color = LiteGraphTheme.TextPrimary,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Box(
                        contentAlignment = Alignment.CenterStart,
                        modifier = Modifier
                            .weight(1f)
                            .height(26.dp)
                            .clip(RoundedCornerShape(4.dp))
                            .background(LiteGraphTheme.WidgetBg)
                            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                            .padding(horizontal = 7.dp),
                    ) {
                        if (installUrlText.isEmpty()) {
                            Text("https://github.com/user/quirky-plugin", color = LiteGraphTheme.TextSecondary.copy(alpha = 0.6f), fontSize = 10.5.sp)
                        }
                        BasicTextField(
                            value = installUrlText,
                            onValueChange = { installUrlText = it },
                            singleLine = true,
                            textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, fontFamily = FontFamily.Monospace),
                            cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                            modifier = Modifier
                                .fillMaxWidth()
                                .onFocusChanged { state.isTextInputFocused = it.isFocused },
                        )
                    }
                    SidebarActionChip(if (state.customNodesBusy) "..." else "Install", accent = true) {
                        val url = installUrlText.trim()
                        if (url.isNotEmpty() && !state.customNodesBusy) {
                            state.installCustomNodeUrl(url) {
                                installUrlText = ""
                                showUrlBox = false
                            }
                        }
                    }
                }
            }
        }

        // ---- Search Input ----
        SidebarSearchInput(
            value = query,
            onValueChange = { query = it },
            placeholder = "Filter packs, nodes, samplers, loaders...",
            state = state,
        )

        // ---- Filter Pills ----
        Row(
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            for (tab in PackFilter.entries) {
                val count = when (tab) {
                    PackFilter.ALL -> allPacks.size
                    PackFilter.ACTIVE -> allPacks.count { it.enabled && it.status != "error" }
                    PackFilter.DISABLED -> allPacks.count { !it.enabled }
                    PackFilter.ERRORS -> allPacks.count { it.status == "error" || it.errors.isNotEmpty() }
                    PackFilter.JAR -> allPacks.count { it.kind == "jar" }
                    PackFilter.KTS -> allPacks.count { it.kind == "kts" }
                }
                val selected = filter == tab
                val accent = if (tab == PackFilter.ERRORS && count > 0) LiteGraphTheme.AccentRed else LiteGraphTheme.AccentBlue
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .background(if (selected) accent.copy(alpha = 0.24f) else Color(0xFF212226))
                        .border(1.dp, if (selected) accent else LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                        .clickable { filter = tab }
                        .padding(horizontal = 6.dp, vertical = 3.dp),
                ) {
                    Text(
                        text = if (tab == PackFilter.ERRORS && count == 0) tab.label else "${tab.label} $count",
                        color = if (selected) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                    )
                }
            }
        }

        // ---- Pack List with Scrollbar ----
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            if (filteredPacks.isEmpty()) {
                Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
                    Text(
                        text = if (allPacks.isEmpty()) {
                            "No custom node packs found in custom_nodes/.\nUse + New KTS or Install... above."
                        } else {
                            "No packs match your current filter."
                        },
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 11.5.sp,
                    )
                }
            } else {
                LazyColumn(
                    state = listState,
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                    contentPadding = PaddingValues(end = 10.dp),
                    modifier = Modifier.fillMaxSize(),
                ) {
                    items(filteredPacks, key = { it.id }) { pack ->
                        CustomNodePackCard(
                            pack = pack,
                            expanded = expandedPackIds[pack.id] == true,
                            confirmingDelete = confirmDeleteId == pack.id,
                            busy = state.customNodesBusy,
                            onToggleExpand = {
                                expandedPackIds[pack.id] = !(expandedPackIds[pack.id] ?: false)
                                if (confirmDeleteId == pack.id) confirmDeleteId = null
                            },
                            onToggleEnabled = { next ->
                                confirmDeleteId = null
                                state.toggleCustomNodePack(pack.id, next)
                            },
                            onReload = {
                                confirmDeleteId = null
                                state.reloadCustomNodePack(pack.id)
                            },
                            onEditScript = {
                                openInSystemDesktop(File(pack.path))
                            },
                            onDeleteClick = {
                                if (confirmDeleteId == pack.id) {
                                    confirmDeleteId = null
                                    state.deleteCustomNodePack(pack.id)
                                } else {
                                    confirmDeleteId = pack.id
                                }
                            },
                            onSpawnNode = { classType, displayName ->
                                val center = state.screenToWorld(
                                    Offset(viewportSize.width * 0.5f, viewportSize.height * 0.5f)
                                )
                                val created = state.addNode(classType, center.x - 120f, center.y - 60f)
                                state.selectedNodeIds.clear()
                                state.selectedNodeIds.add(created.id)
                                state.statusMessage = "Added $displayName"
                                state.requestCanvasFocus()
                            },
                        )
                    }
                }
                VerticalScrollbar(
                    adapter = rememberScrollbarAdapter(listState),
                    modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                    style = LiteGraphTheme.ScrollbarStyleDark,
                )
            }
        }

        // ---- Footer Directory Info ----
        HorizontalDivider(color = LiteGraphTheme.PanelBorder)
        Text(
            text = inv?.customNodesDir ?: ai.quirkyui.core.FolderPaths.customNodesDir.absolutePath,
            color = LiteGraphTheme.TextSecondary,
            fontSize = 9.5.sp,
            fontFamily = FontFamily.Monospace,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@OptIn(ExperimentalComposeUiApi::class, ExperimentalLayoutApi::class)
@Composable
private fun CustomNodePackCard(
    pack: CustomNodePackDto,
    expanded: Boolean,
    confirmingDelete: Boolean,
    busy: Boolean,
    onToggleExpand: () -> Unit,
    onToggleEnabled: (Boolean) -> Unit,
    onReload: () -> Unit,
    onEditScript: () -> Unit,
    onDeleteClick: () -> Unit,
    onSpawnNode: (classType: String, displayName: String) -> Unit,
) {
    var hovered by remember { mutableStateOf(false) }
    val statusColor = when {
        pack.status == "error" || pack.errors.isNotEmpty() -> LiteGraphTheme.AccentRed
        pack.enabled -> LiteGraphTheme.AccentGreen
        else -> Color(0xFF6B7280)
    }
    val kindColor = if (pack.kind == "kts") Color(0xFF38BDF8) else Color(0xFFC084FC)

    val summaryParts = buildList {
        if (pack.nodeCount > 0) add("${pack.nodeCount} node${if (pack.nodeCount == 1) "" else "s"}")
        if (pack.samplers.isNotEmpty()) add("${pack.samplers.size} sampler${if (pack.samplers.size == 1) "" else "s"}")
        if (pack.schedulers.isNotEmpty()) add("${pack.schedulers.size} sched")
        if (pack.loaders.isNotEmpty()) add("${pack.loaders.size} loader${if (pack.loaders.size == 1) "" else "s"}")
        if (isEmpty()) {
            add(if (!pack.enabled) "disabled" else if (pack.errors.isNotEmpty()) "load error" else "0 nodes")
        }
    }

    Column(
        verticalArrangement = Arrangement.spacedBy(3.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(6.dp))
            .background(if (hovered) Color(0xFF26282F) else Color(0xFF202227))
            .border(
                width = 1.dp,
                color = when {
                    pack.errors.isNotEmpty() -> LiteGraphTheme.AccentRed.copy(alpha = 0.6f)
                    expanded -> LiteGraphTheme.AccentBlue.copy(alpha = 0.55f)
                    else -> LiteGraphTheme.WidgetBorder
                },
                shape = RoundedCornerShape(6.dp),
            )
            .onPointerEvent(PointerEventType.Enter) { hovered = true }
            .onPointerEvent(PointerEventType.Exit) { hovered = false }
            .padding(horizontal = 8.dp, vertical = 5.dp),
    ) {
        // Row 1: expand chevron + status dot + name + kind pill + ON/OFF toggle
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier
                .fillMaxWidth()
                .clickable(onClick = onToggleExpand),
        ) {
            Text(
                text = if (expanded) "▾" else "▸",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 11.sp,
            )
            Box(
                modifier = Modifier
                    .size(7.dp)
                    .clip(CircleShape)
                    .background(statusColor),
            )
            Text(
                text = pack.name,
                color = if (pack.enabled) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                fontSize = 11.5.sp,
                lineHeight = 14.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(3.dp))
                    .background(kindColor.copy(alpha = 0.16f))
                    .padding(horizontal = 4.dp, vertical = 1.dp),
            ) {
                Text(
                    text = pack.kind.uppercase(),
                    color = kindColor,
                    fontSize = 8.5.sp,
                    lineHeight = 10.sp,
                    fontWeight = FontWeight.Bold,
                )
            }
            Box(
                contentAlignment = Alignment.Center,
                modifier = Modifier
                    .clip(RoundedCornerShape(4.dp))
                    .background(
                        if (pack.enabled) LiteGraphTheme.AccentGreen.copy(alpha = 0.2f)
                        else Color(0xFF2D3038)
                    )
                    .border(
                        1.dp,
                        if (pack.enabled) LiteGraphTheme.AccentGreen.copy(alpha = 0.7f) else LiteGraphTheme.WidgetBorder,
                        RoundedCornerShape(4.dp),
                    )
                    .clickable(enabled = !busy) { onToggleEnabled(!pack.enabled) }
                    .padding(horizontal = 6.dp, vertical = 1.5.dp),
            ) {
                Text(
                    text = if (pack.enabled) "ON" else "OFF",
                    color = if (pack.enabled) LiteGraphTheme.AccentGreen else LiteGraphTheme.TextSecondary,
                    fontSize = 9.sp,
                    lineHeight = 11.sp,
                    fontWeight = FontWeight.Bold,
                )
            }
        }

        // Row 2: metadata line
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth().padding(start = 15.dp),
        ) {
            Text(
                text = "${pack.id}  •  ${summaryParts.joinToString(" · ")}",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 9.5.sp,
                lineHeight = 12.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            val sizeKb = (pack.sizeBytes / 1024L).coerceAtLeast(1L)
            val timing = if (pack.enabled && pack.loadTimeMs > 0L) " · ${pack.loadTimeMs}ms" else ""
            Text(
                text = "${sizeKb}KB$timing",
                color = LiteGraphTheme.TextSecondary.copy(alpha = 0.75f),
                fontSize = 9.sp,
                lineHeight = 12.sp,
                fontFamily = FontFamily.Monospace,
            )
        }

        // Inline error preview even when collapsed
        if (!expanded && pack.errors.isNotEmpty()) {
            Text(
                text = pack.errors.first(),
                color = LiteGraphTheme.AccentRed,
                fontSize = 10.sp,
                fontFamily = FontFamily.Monospace,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.padding(start = 15.dp),
            )
        }

        // Expanded details: Actions + Errors + Hooks + Clickable Node List
        if (expanded) {
            HorizontalDivider(color = LiteGraphTheme.PanelBorder)

            Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
                if (pack.enabled) {
                    SmallPackButton("Reload", enabled = !busy, onClick = onReload)
                }
                if (pack.kind == "kts") {
                    SmallPackButton("Open Script", onClick = onEditScript)
                }
                Spacer(Modifier.weight(1f))
                SmallPackButton(
                    label = if (confirmingDelete) "Confirm Delete?" else "Delete",
                    danger = true,
                    enabled = !busy,
                    onClick = onDeleteClick,
                )
            }

            if (pack.errors.isNotEmpty()) {
                Column(
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(4.dp))
                        .background(Color(0x33EF4444))
                        .border(1.dp, LiteGraphTheme.AccentRed.copy(alpha = 0.5f), RoundedCornerShape(4.dp))
                        .padding(6.dp),
                ) {
                    Text("ERRORS", color = LiteGraphTheme.AccentRed, fontSize = 9.5.sp, fontWeight = FontWeight.Bold)
                    for (err in pack.errors) {
                        Text(err, color = Color(0xFFFCA5A5), fontSize = 10.sp, fontFamily = FontFamily.Monospace)
                    }
                }
            }

            if (pack.loaders.isNotEmpty()) {
                HookChipSection("MODEL LOADERS", pack.loaders, Color(0xFF34D399))
            }
            if (pack.samplers.isNotEmpty()) {
                HookChipSection("SAMPLERS", pack.samplers, Color(0xFF60A5FA))
            }
            if (pack.schedulers.isNotEmpty()) {
                HookChipSection("SCHEDULERS", pack.schedulers, Color(0xFFFBBF24))
            }

            if (pack.nodes.isNotEmpty()) {
                Text(
                    "NODES (${pack.nodes.size}) — click to add",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 9.5.sp,
                    fontWeight = FontWeight.SemiBold,
                )
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    for (n in pack.nodes) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(3.dp))
                                .background(Color(0xFF191B20))
                                .clickable { onSpawnNode(n.classType, n.displayName) }
                                .padding(horizontal = 6.dp, vertical = 3.dp),
                        ) {
                            Text(
                                text = n.displayName,
                                color = LiteGraphTheme.TextPrimary,
                                fontSize = 10.5.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                text = n.category,
                                color = LiteGraphTheme.TextSecondary.copy(alpha = 0.75f),
                                fontSize = 9.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun HookChipSection(title: String, items: List<String>, tint: Color) {
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(title, color = LiteGraphTheme.TextSecondary, fontSize = 9.5.sp, fontWeight = FontWeight.SemiBold)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            for (item in items) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(3.dp))
                        .background(tint.copy(alpha = 0.14f))
                        .border(1.dp, tint.copy(alpha = 0.35f), RoundedCornerShape(3.dp))
                        .padding(horizontal = 5.dp, vertical = 1.5.dp),
                ) {
                    Text(item, color = tint, fontSize = 9.5.sp, fontFamily = FontFamily.Monospace)
                }
            }
        }
    }
}

@Composable
private fun SmallPackButton(
    label: String,
    danger: Boolean = false,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .clip(RoundedCornerShape(4.dp))
            .background(if (danger) LiteGraphTheme.AccentRed.copy(alpha = 0.18f) else LiteGraphTheme.WidgetBg)
            .border(
                1.dp,
                if (danger) LiteGraphTheme.AccentRed.copy(alpha = 0.6f) else LiteGraphTheme.WidgetBorder,
                RoundedCornerShape(4.dp),
            )
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 7.dp, vertical = 3.dp),
    ) {
        Text(
            text = label,
            color = if (danger) Color(0xFFFCA5A5) else LiteGraphTheme.TextPrimary,
            fontSize = 10.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}
