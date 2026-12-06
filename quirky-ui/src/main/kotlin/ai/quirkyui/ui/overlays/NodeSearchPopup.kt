package ai.quirkyui.ui.overlays

import ai.quirkyui.ui.client.RemoteInputDef
import ai.quirkyui.ui.client.RemoteNodeSchema
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.UiNode
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.key.*
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.onPointerEvent
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.*
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlin.math.max
import kotlin.math.roundToInt

private val FOLDER_PANE_WIDTH = 178.dp
private val SEARCH_PANE_WIDTH = 264.dp
private val PREVIEW_PANE_WIDTH = 286.dp
private val POPUP_TOTAL_WIDTH = FOLDER_PANE_WIDTH + SEARCH_PANE_WIDTH + PREVIEW_PANE_WIDTH + 2.dp
private val POPUP_TOTAL_HEIGHT = 408.dp

private val DarkScrollbarStyle = ScrollbarStyle(
    minimalHeight = 24.dp,
    thickness = 6.dp,
    shape = RoundedCornerShape(3.dp),
    hoverDurationMillis = 200,
    unhoverColor = Color(0x44FFFFFF),
    hoverColor = Color(0x88FFFFFF),
)

private data class AddNodeEntry(
    val classType: String,
    val displayName: String,
    val category: String,
    val schema: RemoteNodeSchema?,
    val isSubgraph: Boolean = false,
)

private data class CategoryFolderNode(
    val name: String,
    val fullPath: String,
    val depth: Int,
    val count: Int,
    val children: List<CategoryFolderNode>,
)

private fun buildCategoryTree(entries: List<AddNodeEntry>): List<CategoryFolderNode> {
    class MutableNode(val name: String, val fullPath: String, val depth: Int) {
        var count: Int = 0
        val children = linkedMapOf<String, MutableNode>()
    }

    val roots = linkedMapOf<String, MutableNode>()
    for (e in entries) {
        val parts = e.category.split('/').map { it.trim() }.filter { it.isNotEmpty() }.ifEmpty { listOf("misc") }
        var curMap = roots
        var pathAcc = ""
        for ((depth, part) in parts.withIndex()) {
            pathAcc = if (pathAcc.isEmpty()) part else "$pathAcc/$part"
            val node = curMap.getOrPut(part) { MutableNode(part, pathAcc, depth) }
            node.count++
            curMap = node.children
        }
    }

    fun freeze(m: MutableNode): CategoryFolderNode = CategoryFolderNode(
        name = m.name,
        fullPath = m.fullPath,
        depth = m.depth,
        count = m.count,
        children = m.children.values.sortedBy { it.name.lowercase() }.map(::freeze),
    )

    return roots.values.sortedBy { it.name.lowercase() }.map(::freeze)
}

/**
 * Cursor-anchored 3-pane Add Node context popup:
 * - Anchored so the **top-left corner of the Search box** sits right at the cursor!
 * - Left pane: Cozy collapsible category folder tree with scrollbar
 * - Center pane: Auto-focused search + compact single-line node list with scrollbar & keyboard nav
 * - Right pane: Authentic LiteGraph Nodes 1.0 preview (hollow rings, ◀/▶ steppers, ▾ combos, etc.) + Location
 */
@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun NodeSearchOverlay(
    state: GraphEditorState,
    viewportSize: IntSize,
) {
    if (!state.showSearchBox) return
    val density = LocalDensity.current
    val popupW = with(density) { POPUP_TOTAL_WIDTH.roundToPx() }
    val popupH = with(density) { POPUP_TOTAL_HEIGHT.roundToPx() }
    val searchOffsetX = with(density) { (FOLDER_PANE_WIDTH + 9.dp).roundToPx() }
    val searchOffsetY = with(density) { 8.dp.roundToPx() }
    val margin = with(density) { 10.dp.roundToPx() }

    // Anchor so the top-left corner of the Search input lands near the cursor, clamped cleanly inside the viewport
    val anchorX = state.searchAnchorScreenPos.x.roundToInt()
    val anchorY = state.searchAnchorScreenPos.y.roundToInt()
    val maxX = max(margin, viewportSize.width - popupW - margin)
    val maxY = max(margin, viewportSize.height - popupH - margin)
    val posX = (anchorX - searchOffsetX).coerceIn(margin, maxX)
    val posY = (anchorY - searchOffsetY).coerceIn(margin, maxY)

    // Transparent click-away catcher (context-menu feel, no full-screen dim!)
    Box(
        modifier = Modifier
            .fillMaxSize()
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) {
                state.showSearchBox = false
                state.pendingLinkConnection = null
                state.requestCanvasFocus()
            },
    ) {
        NodeSearchPopupCard(
            state = state,
            modifier = Modifier
                .offset { IntOffset(posX, posY) }
                .size(POPUP_TOTAL_WIDTH, POPUP_TOTAL_HEIGHT),
        )
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun NodeSearchPopupCard(
    state: GraphEditorState,
    modifier: Modifier = Modifier,
) {
    var query by remember { mutableStateOf("") }
    var selectedCategory by remember { mutableStateOf<String?>(null) }
    val expandedFolders = remember { mutableStateMapOf<String, Boolean>() }
    var activeIndex by remember { mutableStateOf(0) }
    val searchFocusRequester = remember { FocusRequester() }
    val listState = rememberLazyListState()
    val folderScroll = rememberScrollState()
    val previewScroll = rememberScrollState()

    val pendingLink = state.pendingLinkConnection
    var filterByPendingLink by remember(pendingLink) { mutableStateOf(pendingLink != null) }

    val extRev = state.frontendExtensions.revision
    val allEntries = remember(state.schemas, state.subgraphs.size, extRev) {
        val sgEntries = state.subgraphs.values.map { sg ->
            AddNodeEntry(sg.id, sg.name, "subgraphs", schema = null, isSubgraph = true)
        }
        val base = state.schemas.values
            .filterNot { state.frontendExtensions.isHiddenFromSearch(it.classType) }
            .sortedBy { it.displayName.lowercase() }
            .map { schema ->
                AddNodeEntry(schema.classType, schema.displayName, schema.category.ifBlank { "misc" }, schema = schema)
            }
        val schemaTypes = state.schemas.keys
        val virtuals = state.frontendExtensions.virtualNodes()
            .filterNot { it.classType in schemaTypes || state.frontendExtensions.isHiddenFromSearch(it.classType) }
            .map { spec ->
                AddNodeEntry(spec.classType, spec.displayName, spec.category.ifBlank { "utils" }, schema = null)
            }
        sgEntries + base + virtuals
    }

    /** Returns match priority for [pendingLink]: 0 = direct slot match, 1 = convertible widget match, 2 = wildcard/Reroute, -1 = incompatible. */
    fun compatibilityRank(entry: AddNodeEntry): Int {
        val link = if (filterByPendingLink) pendingLink else null
        if (link == null || link.type == "*") return 0
        if (entry.isSubgraph) {
            val sg = state.subgraphs[entry.classType] ?: return -1
            val slots = if (link.isFromOutput) sg.inputs else sg.outputs
            return when {
                slots.any { it.type == link.type } -> 0
                slots.any { it.type == "*" } -> 2
                else -> -1
            }
        }
        val vSpec = state.frontendExtensions.virtualNode(entry.classType)
        if (entry.schema == null && vSpec != null) {
            val slots = if (link.isFromOutput) vSpec.inputs else vSpec.outputs
            return when {
                slots.any { it.type == link.type } -> 0
                slots.any { it.type == "*" || it.type.equals("ANY", ignoreCase = true) } -> 2
                else -> -1
            }
        }
        val sc = entry.schema ?: return -1
        return if (link.isFromOutput) {
            when {
                sc.linkInputs().any { inp ->
                    inp.type == link.type || inp.allowedTypes.any { it.equals(link.type, ignoreCase = true) }
                } -> 0
                sc.widgetInputs().any { it.type == link.type } -> 1
                sc.linkInputs().any { it.type == "*" || it.matchGroup != null } -> 2
                else -> -1
            }
        } else {
            when {
                sc.outputs.any { it.type == link.type } -> 0
                sc.outputs.any { it.type == "*" || it.matchGroup != null } -> 2
                else -> -1
            }
        }
    }

    val compatibleEntries = remember(allEntries, pendingLink, filterByPendingLink) {
        if (!filterByPendingLink || pendingLink == null) allEntries
        else allEntries.filter { compatibilityRank(it) >= 0 }
    }

    val categoryTree = remember(compatibleEntries) { buildCategoryTree(compatibleEntries) }

    val filtered = remember(query, selectedCategory, compatibleEntries, pendingLink, filterByPendingLink) {
        val q = query.trim()
        val cat = selectedCategory
        val base = compatibleEntries.filter { e ->
            val catOk = cat == null || e.category.equals(cat, ignoreCase = true) ||
                e.category.startsWith("$cat/", ignoreCase = true)
            if (!catOk) return@filter false
            if (q.isEmpty()) true
            else e.displayName.contains(q, ignoreCase = true) ||
                e.classType.contains(q, ignoreCase = true) ||
                e.category.contains(q, ignoreCase = true) ||
                e.schema?.searchAliases?.any { it.contains(q, ignoreCase = true) } == true
        }
        if (q.isEmpty()) {
            if (filterByPendingLink && pendingLink != null) {
                base.sortedWith(compareBy({ compatibilityRank(it) }, { it.displayName.lowercase() }))
            } else base
        } else {
            base.sortedWith(
                compareBy<AddNodeEntry>(
                    {
                        when {
                            it.displayName.equals(q, ignoreCase = true) || it.classType.equals(q, ignoreCase = true) -> 0
                            it.displayName.startsWith(q, ignoreCase = true) || it.classType.startsWith(q, ignoreCase = true) -> 1
                            it.displayName.contains(q, ignoreCase = true) -> 2
                            else -> 3
                        }
                    },
                    { compatibilityRank(it).coerceAtLeast(0) },
                    { it.displayName.lowercase() },
                )
            )
        }
    }

    LaunchedEffect(filtered.size) {
        activeIndex = if (filtered.isEmpty()) -1 else activeIndex.coerceIn(0, filtered.lastIndex)
    }

    LaunchedEffect(activeIndex) {
        if (activeIndex in filtered.indices) {
            val visible = listState.layoutInfo.visibleItemsInfo
            val firstVis = visible.firstOrNull()?.index ?: 0
            val lastVis = visible.lastOrNull()?.index ?: 0
            if (activeIndex < firstVis || activeIndex > lastVis) {
                listState.scrollToItem(activeIndex)
            }
        }
    }

    LaunchedEffect(Unit) {
        runCatching { searchFocusRequester.requestFocus() }
    }

    val previewEntry = filtered.getOrNull(activeIndex) ?: filtered.firstOrNull()

    // Auto-expand ancestor folders of the currently hovered/selected node so its tree location is visible
    LaunchedEffect(previewEntry?.category) {
        val cat = previewEntry?.category ?: return@LaunchedEffect
        val parts = cat.split('/').map { it.trim() }.filter { it.isNotEmpty() }
        var acc = ""
        for (i in 0 until max(0, parts.size - 1)) {
            acc = if (acc.isEmpty()) parts[i] else "$acc/${parts[i]}"
            expandedFolders[acc] = true
        }
    }

    fun spawnEntry(entry: AddNodeEntry) {
        val link = state.pendingLinkConnection
        val spawnY = if (link != null) state.searchSpawnWorldPos.y - 45f else state.searchSpawnWorldPos.y
        val added = state.recordUndoable("Add ${entry.displayName}") {
            val node = state.addNode(entry.classType, state.searchSpawnWorldPos.x, spawnY)
            if (link != null) {
                if (!link.isFromOutput) {
                    // Dragged from an input slot -> place spawned producer to the left of the drop point
                    node.x = state.searchSpawnWorldPos.x - node.width
                }
                if (link.isFromOutput) {
                    var targetSlot = node.inputs.indexOfFirst { it.type == link.type }
                    if (targetSlot < 0) {
                        val hidden = state.frontendExtensions.rendererFor(node.type)?.hiddenWidgetNames(node).orEmpty()
                        val matchWidget = node.widgets.firstOrNull {
                            it.type == link.type && it.name !in hidden
                        }
                        if (matchWidget != null) {
                            targetSlot = state.convertWidgetToInput(node.id, matchWidget.name) ?: -1
                        }
                    }
                    if (targetSlot < 0) {
                        targetSlot = node.inputs.indexOfFirst { it.type == "*" || link.type == "*" }
                    }
                    if (targetSlot >= 0) {
                        state.connect(link.fromNodeId, link.fromSlotIndex, node.id, targetSlot)
                    }
                } else {
                    val outSlot = node.outputs.indexOfFirst { it.type == link.type }
                        .takeIf { it >= 0 }
                        ?: node.outputs.indexOfFirst { it.type == "*" || link.type == "*" }
                    if (outSlot >= 0) {
                        state.connect(node.id, outSlot, link.fromNodeId, link.fromSlotIndex)
                    }
                }
            }
            node
        }
        state.pendingLinkConnection = null
        state.selectedNodeIds.clear()
        state.selectedNodeIds.add(added.id)
        state.showSearchBox = false
        state.requestCanvasFocus()
    }

    val shape = RoundedCornerShape(7.dp)
    Row(
        modifier = modifier
            .shadow(16.dp, shape)
            .clip(shape)
            .background(Color(0xFA1D1F24))
            .border(1.dp, Color(0xFF424752), shape)
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) {}
            .onPreviewKeyEvent { ev ->
                if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                when (ev.key) {
                    Key.Escape -> {
                        state.showSearchBox = false
                        state.pendingLinkConnection = null
                        state.requestCanvasFocus()
                        true
                    }
                    Key.DirectionDown -> {
                        if (filtered.isNotEmpty()) {
                            activeIndex = (activeIndex + 1).coerceAtMost(filtered.lastIndex)
                        }
                        true
                    }
                    Key.DirectionUp -> {
                        if (filtered.isNotEmpty()) {
                            activeIndex = (activeIndex - 1).coerceAtLeast(0)
                        }
                        true
                    }
                    Key.Enter -> {
                        previewEntry?.let { spawnEntry(it) }
                        true
                    }
                    else -> false
                }
            },
    ) {
        // ==================== LEFT PANE: COZY CATEGORY FOLDER TREE ====================
        Column(
            modifier = Modifier
                .width(FOLDER_PANE_WIDTH)
                .fillMaxHeight()
                .background(Color(0xFF16181D))
                .padding(top = 7.dp, bottom = 6.dp, start = 5.dp, end = 2.dp),
        ) {
            Text(
                text = "FOLDERS",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 9.5.sp,
                lineHeight = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 0.6.sp,
                modifier = Modifier.padding(horizontal = 5.dp, vertical = 2.dp),
            )
            Spacer(Modifier.height(3.dp))

            Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                Column(
                    verticalArrangement = Arrangement.spacedBy(0.dp),
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(end = 8.dp)
                        .verticalScroll(folderScroll),
                ) {
                    FolderRowItem(
                        label = "All Nodes",
                        count = compatibleEntries.size,
                        depth = 0,
                        hasChildren = false,
                        expanded = false,
                        selected = selectedCategory == null,
                        containsPreview = false,
                        onToggleExpand = {},
                        onClick = {
                            selectedCategory = null
                            activeIndex = 0
                        },
                    )

                    val previewCat = previewEntry?.category.orEmpty()

                    @Composable
                    fun renderFolder(node: CategoryFolderNode) {
                        val isExp = expandedFolders[node.fullPath] == true
                        val isSelected = selectedCategory.equals(node.fullPath, ignoreCase = true)
                        val isPreviewOwner = previewCat.equals(node.fullPath, ignoreCase = true) ||
                            previewCat.startsWith("${node.fullPath}/", ignoreCase = true)
                        FolderRowItem(
                            label = node.name,
                            count = node.count,
                            depth = node.depth,
                            hasChildren = node.children.isNotEmpty(),
                            expanded = isExp,
                            selected = isSelected,
                            containsPreview = isPreviewOwner,
                            onToggleExpand = { expandedFolders[node.fullPath] = !isExp },
                            onClick = {
                                selectedCategory = if (isSelected) null else node.fullPath
                                if (node.children.isNotEmpty()) expandedFolders[node.fullPath] = true
                                activeIndex = 0
                            },
                        )
                        if (isExp) {
                            for (child in node.children) {
                                renderFolder(child)
                            }
                        }
                    }

                    for (root in categoryTree) {
                        renderFolder(root)
                    }
                }

                VerticalScrollbar(
                    adapter = rememberScrollbarAdapter(folderScroll),
                    style = DarkScrollbarStyle,
                    modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                )
            }
        }

        Box(Modifier.width(1.dp).fillMaxHeight().background(Color(0xFF2D313A)))

        // ==================== CENTER PANE: SEARCH + COZY NODE LIST ====================
        Column(
            modifier = Modifier
                .width(SEARCH_PANE_WIDTH)
                .fillMaxHeight()
                .padding(top = 7.dp, bottom = 6.dp, start = 7.dp, end = 3.dp),
        ) {
            // Search box (anchored near cursor top-left!)
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(end = 4.dp)
                    .height(29.dp)
                    .clip(RoundedCornerShape(5.dp))
                    .background(Color(0xFF121419))
                    .border(1.dp, LiteGraphTheme.AccentBlue.copy(alpha = 0.8f), RoundedCornerShape(5.dp))
                    .padding(horizontal = 7.dp),
            ) {
                Text("⌕", color = LiteGraphTheme.TextSecondary, fontSize = 12.sp, modifier = Modifier.padding(end = 5.dp))
                Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                    if (query.isEmpty()) {
                        Text("Search nodes...", color = Color(0x70FFFFFF), fontSize = 11.5.sp, lineHeight = 13.sp, maxLines = 1)
                    }
                    BasicTextField(
                        value = query,
                        onValueChange = {
                            query = it
                            activeIndex = 0
                        },
                        singleLine = true,
                        textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 12.sp, lineHeight = 14.sp),
                        cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                        modifier = Modifier
                            .fillMaxWidth()
                            .focusRequester(searchFocusRequester)
                            .onFocusChanged { state.isTextInputFocused = it.isFocused },
                    )
                }
                if (query.isNotEmpty()) {
                    Text(
                        text = "✕",
                        color = LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                        modifier = Modifier
                            .clickable {
                                query = ""
                                activeIndex = 0
                            }
                            .padding(start = 5.dp),
                    )
                }
            }

            // Compact filter pills (active wire type + folder) + count bar
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 4.dp, bottom = 3.dp, end = 4.dp),
            ) {
                if (filterByPendingLink && pendingLink != null) {
                    val slotCol = LiteGraphTheme.slotColor(pendingLink.type)
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(3.dp),
                        modifier = Modifier
                            .clip(RoundedCornerShape(3.dp))
                            .background(slotCol.copy(alpha = 0.20f))
                            .border(0.8.dp, slotCol.copy(alpha = 0.65f), RoundedCornerShape(3.dp))
                            .clickable {
                                filterByPendingLink = false
                                selectedCategory = null
                                activeIndex = 0
                            }
                            .padding(horizontal = 5.dp, vertical = 1.dp),
                    ) {
                        Box(Modifier.size(6.dp).clip(CircleShape).background(slotCol))
                        Text(
                            text = if (pendingLink.isFromOutput) "${pendingLink.type} →" else "→ ${pendingLink.type}",
                            color = Color.White,
                            fontSize = 9.5.sp,
                            lineHeight = 11.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                        )
                        Text("✕", color = Color(0xCCFFFFFF), fontSize = 8.5.sp, lineHeight = 10.sp)
                    }
                    Spacer(Modifier.width(4.dp))
                }
                if (selectedCategory != null) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .clip(RoundedCornerShape(3.dp))
                            .background(LiteGraphTheme.AccentBlue.copy(alpha = 0.22f))
                            .border(1.dp, LiteGraphTheme.AccentBlue.copy(alpha = 0.5f), RoundedCornerShape(3.dp))
                            .clickable {
                                selectedCategory = null
                                activeIndex = 0
                            }
                            .padding(horizontal = 5.dp, vertical = 1.dp),
                    ) {
                        Text(
                            text = selectedCategory!!,
                            color = Color(0xFF93C5FD),
                            fontSize = 9.5.sp,
                            lineHeight = 11.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Spacer(Modifier.width(3.dp))
                        Text("✕", color = Color(0xFF93C5FD), fontSize = 8.5.sp, lineHeight = 10.sp)
                    }
                    Spacer(Modifier.width(5.dp))
                }
                Text(
                    text = "${filtered.size} node${if (filtered.size == 1) "" else "s"}",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 9.5.sp,
                    lineHeight = 11.sp,
                    modifier = Modifier.weight(1f),
                )
                Text(
                    text = "↑↓ • Enter",
                    color = Color(0x55FFFFFF),
                    fontSize = 9.sp,
                    lineHeight = 11.sp,
                )
            }

            // Scrollable cozy single-line node list + scrollbar
            Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                if (filtered.isEmpty()) {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
                        Text("No matching nodes", color = LiteGraphTheme.TextSecondary, fontSize = 11.5.sp)
                    }
                } else {
                    LazyColumn(
                        state = listState,
                        verticalArrangement = Arrangement.spacedBy(1.dp),
                        modifier = Modifier.fillMaxSize().padding(end = 8.dp),
                    ) {
                        itemsIndexed(filtered, key = { _, e -> "${e.isSubgraph}:${e.classType}" }) { idx, entry ->
                            val isActive = idx == activeIndex
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(23.dp)
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(if (isActive) LiteGraphTheme.AccentBlue.copy(alpha = 0.28f) else Color.Transparent)
                                    .border(
                                        width = if (isActive) 0.8.dp else 0.dp,
                                        color = if (isActive) LiteGraphTheme.AccentBlue.copy(alpha = 0.65f) else Color.Transparent,
                                        shape = RoundedCornerShape(4.dp),
                                    )
                                    .onPointerEvent(PointerEventType.Enter) { activeIndex = idx }
                                    .clickable { spawnEntry(entry) }
                                    .padding(horizontal = 6.dp),
                            ) {
                                Text(
                                    text = entry.displayName,
                                    color = if (isActive) Color.White else LiteGraphTheme.TextPrimary,
                                    fontSize = 11.5.sp,
                                    lineHeight = 13.sp,
                                    fontWeight = if (isActive) FontWeight.SemiBold else FontWeight.Normal,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f),
                                )
                                if (entry.isSubgraph) {
                                    Text(
                                        text = "SG",
                                        color = Color(0xFF38BDF8),
                                        fontSize = 8.5.sp,
                                        lineHeight = 10.sp,
                                        fontWeight = FontWeight.Bold,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(3.dp))
                                            .background(Color(0xFF153447))
                                            .padding(horizontal = 3.5.dp, vertical = 0.5.dp),
                                    )
                                }
                            }
                        }
                    }

                    VerticalScrollbar(
                        adapter = rememberScrollbarAdapter(listState),
                        style = DarkScrollbarStyle,
                        modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                    )
                }
            }
        }

        Box(Modifier.width(1.dp).fillMaxHeight().background(Color(0xFF2D313A)))

        // ==================== RIGHT PANE: AUTHENTIC NODE PREVIEW + SCROLLBAR ====================
        Column(
            modifier = Modifier
                .width(PREVIEW_PANE_WIDTH)
                .fillMaxHeight()
                .background(Color(0xFF16181D))
                .padding(top = 7.dp, bottom = 6.dp, start = 9.dp, end = 3.dp),
        ) {
            Text(
                text = "NODE PREVIEW",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 9.5.sp,
                lineHeight = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 0.6.sp,
                modifier = Modifier.padding(vertical = 2.dp),
            )
            Spacer(Modifier.height(5.dp))

            Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                if (previewEntry != null) {
                    Column(
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(end = 9.dp)
                            .verticalScroll(previewScroll),
                    ) {
                        AuthenticLiteGraphNodePreview(entry = previewEntry, state = state)

                        // Category location & class info card
                        Column(
                            verticalArrangement = Arrangement.spacedBy(2.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(5.dp))
                                .background(Color(0xFF1C1F27))
                                .border(1.dp, Color(0xFF2B2F39), RoundedCornerShape(5.dp))
                                .padding(horizontal = 8.dp, vertical = 6.dp),
                        ) {
                            Text(
                                text = "Location",
                                color = LiteGraphTheme.TextSecondary,
                                fontSize = 9.sp,
                                lineHeight = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                            Text(
                                text = previewEntry.category.replace("/", " › "),
                                color = Color(0xFF93C5FD),
                                fontSize = 10.5.sp,
                                lineHeight = 13.sp,
                                fontWeight = FontWeight.Medium,
                            )
                            Text(
                                text = previewEntry.classType,
                                color = LiteGraphTheme.TextSecondary,
                                fontSize = 9.5.sp,
                                lineHeight = 12.sp,
                                fontFamily = FontFamily.Monospace,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            val desc = previewEntry.schema?.description.orEmpty()
                            if (desc.isNotBlank()) {
                                Spacer(Modifier.height(2.dp))
                                Text(
                                    text = desc,
                                    color = Color(0xCCDDDDDD),
                                    fontSize = 10.sp,
                                    lineHeight = 13.sp,
                                )
                            }
                        }
                    }

                    VerticalScrollbar(
                        adapter = rememberScrollbarAdapter(previewScroll),
                        style = DarkScrollbarStyle,
                        modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                    )
                } else {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
                        Text("Hover a node to preview", color = LiteGraphTheme.TextSecondary, fontSize = 11.sp)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
private fun FolderRowItem(
    label: String,
    count: Int,
    depth: Int,
    hasChildren: Boolean,
    expanded: Boolean,
    selected: Boolean,
    containsPreview: Boolean,
    onToggleExpand: () -> Unit,
    onClick: () -> Unit,
) {
    var hovered by remember { mutableStateOf(false) }
    val bg = when {
        selected -> LiteGraphTheme.AccentBlue.copy(alpha = 0.28f)
        containsPreview -> Color(0xFF232B3A)
        hovered -> Color(0xFF20232B)
        else -> Color.Transparent
    }
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .height(21.dp)
            .clip(RoundedCornerShape(3.dp))
            .background(bg)
            .onPointerEvent(PointerEventType.Enter) { hovered = true }
            .onPointerEvent(PointerEventType.Exit) { hovered = false }
            .clickable(onClick = onClick)
            .padding(start = (5 + depth * 11).dp, end = 5.dp),
    ) {
        if (hasChildren) {
            Text(
                text = if (expanded) "▾" else "▸",
                color = if (selected || containsPreview) Color(0xFF93C5FD) else LiteGraphTheme.TextSecondary,
                fontSize = 9.5.sp,
                lineHeight = 11.sp,
                modifier = Modifier
                    .width(12.dp)
                    .clickable(onClick = onToggleExpand),
            )
        } else {
            Box(
                modifier = Modifier
                    .padding(end = 5.dp, start = 2.dp)
                    .size(4.5.dp)
                    .clip(CircleShape)
                    .background(
                        when {
                            selected -> LiteGraphTheme.AccentBlue
                            containsPreview -> Color(0xFF60A5FA)
                            else -> Color(0xFF4B5260)
                        }
                    ),
            )
        }
        Text(
            text = label,
            color = when {
                selected -> Color.White
                containsPreview -> Color(0xFFBFDBFE)
                else -> LiteGraphTheme.TextPrimary
            },
            fontSize = 11.sp,
            lineHeight = 12.sp,
            fontWeight = if (selected || containsPreview) FontWeight.SemiBold else FontWeight.Normal,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f),
        )
        Text(
            text = "$count",
            color = if (selected) Color(0xFFBFDBFE) else Color(0xFF69707D),
            fontSize = 9.sp,
            lineHeight = 11.sp,
            fontFamily = FontFamily.Monospace,
        )
    }
}

/**
 * Authentic Nodes 1.0 LiteGraph preview matching `LiteGraphNodeView` in `NodeGraphCanvas.kt`:
 * - Exact `NodeBg` / `NodeHeaderBg` / `NodeBorder` palette & header bar
 * - Hollow unconnected slot rings (`NodeHeaderBg` fill + `1.5.dp` slot-colored border)
 * - Exact widget styling: `◀ label   value ▶` for INT/FLOAT, `label   value ▾` for COMBO,
 *   `control_after_generate` row when enabled, toggle pill for BOOLEAN, multiline box for multiline STRING
 */
@Composable
private fun AuthenticLiteGraphNodePreview(
    entry: AddNodeEntry,
    state: GraphEditorState,
) {
    val sgDef = if (entry.isSubgraph) state.subgraphs[entry.classType] else null
    val schema = entry.schema
    val virtualSpec = state.frontendExtensions.virtualNode(entry.classType)
    val renderer = state.frontendExtensions.rendererFor(entry.classType)

    val inputs: List<Pair<String, String>> = when {
        sgDef != null -> sgDef.inputs.map { it.name to it.type }
        schema != null -> schema.linkInputs().map { it.name to it.type }
        virtualSpec != null -> virtualSpec.inputs.map { it.name to it.type }
        else -> emptyList()
    }
    val outputs: List<Pair<String, String>> = when {
        sgDef != null -> sgDef.outputs.map { it.name to it.type }
        schema != null -> schema.outputs.map { it.name to it.type }
        virtualSpec != null -> virtualSpec.outputs.map { it.name to it.type }
        else -> emptyList()
    }
    val dummyPreviewNode = remember(entry.classType) {
        UiNode(id = -1, type = entry.classType, title = entry.displayName, x = 0f, y = 0f, width = 220f, height = 100f)
    }
    val hiddenWidgetNames = renderer?.hiddenWidgetNames(dummyPreviewNode).orEmpty()
    val widgets: List<RemoteInputDef> = when {
        schema != null -> schema.widgetInputs().filterNot { it.name in hiddenWidgetNames }
        virtualSpec != null -> virtualSpec.widgets.filterNot { it.name in hiddenWidgetNames }.map { w ->
            RemoteInputDef(
                name = w.name,
                type = w.type,
                required = true,
                isWidget = true,
                defaultValue = JsonPrimitive(w.defaultValue),
                comboOptions = w.options,
                min = w.min,
                max = w.max,
                step = w.step,
                multiline = w.multiline,
            )
        }
        else -> emptyList()
    }

    val headerColor = when {
        sgDef != null -> Color(0xFF1F364A)
        virtualSpec?.defaultColor != null -> LiteGraphTheme.parseHexColor(virtualSpec.defaultColor, LiteGraphTheme.NodeHeaderBg)
        else -> LiteGraphTheme.NodeHeaderBg
    }
    val bodyColor = when {
        sgDef != null -> Color(0xFF283A4A)
        virtualSpec?.defaultBgColor != null -> LiteGraphTheme.parseHexColor(virtualSpec.defaultBgColor, LiteGraphTheme.NodeBg)
        else -> LiteGraphTheme.NodeBg
    }
    val cardShape = RoundedCornerShape(7.dp)

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .shadow(4.dp, cardShape)
            .clip(cardShape)
            .background(bodyColor)
            .border(1.dp, LiteGraphTheme.NodeBorder, cardShape),
    ) {
        // Classic LiteGraph Title Bar
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .height(27.dp)
                .background(headerColor)
                .padding(horizontal = 6.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .clip(CircleShape)
                    .background(if (sgDef != null) Color(0xFF38BDF8) else Color(0xFF777777)),
            )
            Spacer(Modifier.width(6.dp))
            Text(
                text = entry.displayName,
                color = LiteGraphTheme.TextPrimary,
                fontSize = 11.sp,
                lineHeight = 13.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            if (sgDef != null) {
                Text(
                    text = "SG",
                    color = Color(0xFF38BDF8),
                    fontSize = 8.5.sp,
                    lineHeight = 10.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .clip(RoundedCornerShape(3.dp))
                        .background(Color(0xFF153447))
                        .padding(horizontal = 3.5.dp, vertical = 1.dp),
                )
            }
        }

        // Typed Input & Output Slots (hollow rings matching unconnected canvas slots!)
        val hasCustomPreview = renderer?.hasSearchPreview == true
        val slotRows = max(inputs.size, outputs.size)
        if (slotRows > 0) {
            Column(
                modifier = Modifier.fillMaxWidth().padding(top = 3.dp, bottom = if (widgets.isEmpty() && !hasCustomPreview) 5.dp else 1.dp),
            ) {
                for (r in 0 until slotRows) {
                    val inp = inputs.getOrNull(r)
                    val out = outputs.getOrNull(r)
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.fillMaxWidth().height(21.dp).padding(horizontal = 5.dp),
                    ) {
                        if (inp != null) {
                            val col = LiteGraphTheme.slotColor(inp.second)
                            Box(
                                modifier = Modifier
                                    .size(9.5.dp)
                                    .clip(CircleShape)
                                    .background(LiteGraphTheme.NodeHeaderBg)
                                    .border(1.5.dp, col, CircleShape),
                            )
                            if (inp.first.isNotEmpty()) {
                                Spacer(Modifier.width(5.dp))
                                Text(
                                    text = inp.first,
                                    color = LiteGraphTheme.TextPrimary,
                                    fontSize = 10.5.sp,
                                    lineHeight = 12.sp,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                        Spacer(Modifier.weight(1f))
                        if (out != null) {
                            if (out.first.isNotEmpty()) {
                                Text(
                                    text = out.first,
                                    color = LiteGraphTheme.TextPrimary,
                                    fontSize = 10.5.sp,
                                    lineHeight = 12.sp,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                Spacer(Modifier.width(5.dp))
                            }
                            val col = LiteGraphTheme.slotColor(out.second)
                            Box(
                                modifier = Modifier
                                    .size(9.5.dp)
                                    .clip(CircleShape)
                                    .background(LiteGraphTheme.NodeHeaderBg)
                                    .border(1.5.dp, col, CircleShape),
                            )
                        }
                    }
                }
            }
        }

        // Authentic LiteGraph Widget Rows matching NodeGraphCanvas.kt
        if (widgets.isNotEmpty()) {
            Column(
                verticalArrangement = Arrangement.spacedBy(3.5.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 7.dp, vertical = 5.dp),
            ) {
                for (w in widgets) {
                    val defStr = when {
                        w.type == "COMBO" -> (w.defaultValue as? JsonPrimitive)?.contentOrNull ?: w.comboOptions.firstOrNull() ?: ""
                        w.defaultValue is JsonPrimitive -> w.defaultValue.content
                        w.type == "INT" -> "0"
                        w.type == "FLOAT" -> "1.0"
                        w.type == "BOOLEAN" -> "false"
                        else -> ""
                    }
                    when {
                        w.type == "COMBO" -> {
                            PreviewWidgetPill {
                                Text(w.name, color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, lineHeight = 12.sp, maxLines = 1)
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = defStr,
                                    color = LiteGraphTheme.TextPrimary,
                                    fontSize = 10.sp,
                                    lineHeight = 12.sp,
                                    fontWeight = FontWeight.Medium,
                                    textAlign = TextAlign.End,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f),
                                )
                                Spacer(Modifier.width(4.dp))
                                Text("▾", color = LiteGraphTheme.TextSecondary, fontSize = 9.sp, lineHeight = 11.sp)
                            }
                        }
                        w.type == "INT" || w.type == "FLOAT" -> {
                            PreviewWidgetPill {
                                Text("◀", color = LiteGraphTheme.TextSecondary, fontSize = 8.sp, lineHeight = 10.sp)
                                Spacer(Modifier.width(4.dp))
                                Text(w.name, color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, lineHeight = 12.sp, maxLines = 1)
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = defStr,
                                    color = LiteGraphTheme.TextPrimary,
                                    fontSize = 10.sp,
                                    lineHeight = 12.sp,
                                    fontWeight = FontWeight.Medium,
                                    fontFamily = FontFamily.Monospace,
                                    textAlign = TextAlign.End,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f),
                                )
                                Spacer(Modifier.width(4.dp))
                                Text("▶", color = LiteGraphTheme.TextSecondary, fontSize = 8.sp, lineHeight = 10.sp)
                            }
                            if (w.controlAfterGenerate) {
                                PreviewWidgetPill {
                                    Text("control_after_generate", color = LiteGraphTheme.TextSecondary, fontSize = 9.5.sp, lineHeight = 11.sp, maxLines = 1)
                                    Spacer(Modifier.width(4.dp))
                                    Text(
                                        text = "randomize",
                                        color = LiteGraphTheme.AccentBlue,
                                        fontSize = 9.5.sp,
                                        lineHeight = 11.sp,
                                        fontWeight = FontWeight.Medium,
                                        textAlign = TextAlign.End,
                                        modifier = Modifier.weight(1f),
                                    )
                                    Spacer(Modifier.width(3.dp))
                                    Text("▾", color = LiteGraphTheme.TextSecondary, fontSize = 9.sp, lineHeight = 11.sp)
                                }
                            }
                        }
                        w.type == "BOOLEAN" -> {
                            val checked = defStr.equals("true", ignoreCase = true)
                            PreviewWidgetPill {
                                Text(w.name, color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, lineHeight = 12.sp, modifier = Modifier.weight(1f))
                                Box(
                                    modifier = Modifier
                                        .size(22.dp, 12.dp)
                                        .clip(RoundedCornerShape(6.dp))
                                        .background(if (checked) LiteGraphTheme.AccentGreen else Color(0xFF444444)),
                                )
                            }
                        }
                        w.type == "STRING" && w.multiline -> {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(48.dp)
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(LiteGraphTheme.WidgetBg)
                                    .border(0.8.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                                    .padding(6.dp),
                            ) {
                                Text(
                                    text = defStr.ifBlank { w.name },
                                    color = if (defStr.isBlank()) Color(0x66FFFFFF) else LiteGraphTheme.TextPrimary,
                                    fontSize = 9.5.sp,
                                    lineHeight = 12.sp,
                                    maxLines = 3,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                        else -> {
                            PreviewWidgetPill {
                                Text(w.name, color = LiteGraphTheme.TextSecondary, fontSize = 10.sp, lineHeight = 12.sp, maxLines = 1)
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = defStr.ifBlank { "\"\"" },
                                    color = LiteGraphTheme.TextPrimary,
                                    fontSize = 10.sp,
                                    lineHeight = 12.sp,
                                    textAlign = TextAlign.End,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f),
                                )
                            }
                        }
                    }
                }
            }
        }

        // Custom hover card mini preview contributed by registered NodeUiRenderer
        if (hasCustomPreview) {
            renderer!!.RenderSearchPreview(entry.classType, Modifier)
        }

        if (slotRows == 0 && widgets.isEmpty() && !hasCustomPreview) {
            Spacer(Modifier.height(10.dp))
        }
    }
}

@Composable
private fun PreviewWidgetPill(content: @Composable RowScope.() -> Unit) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .height(21.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(LiteGraphTheme.WidgetBg)
            .border(0.8.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(10.dp))
            .padding(horizontal = 7.dp),
        content = content,
    )
}
