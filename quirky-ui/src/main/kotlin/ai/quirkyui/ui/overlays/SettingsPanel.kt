package ai.quirkyui.ui.overlays

import ai.quirkyui.core.*
import ai.quirkyui.torch.AttentionBackend
import ai.quirkyui.torch.TorchRuntime
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.SidebarTab
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import java.io.File

private enum class SettingsCategory(val label: String) {
    PATHS("Paths"),
    GPU("GPU"),
    SAMPLING("Sampling"),
    OUTPUT("Output"),
    CANVAS("Canvas"),
    SERVER("Server"),
    EXTENSIONS("Plugins"),
}

@Composable
fun SettingsSidebarPanel(state: GraphEditorState) {
    val scope = rememberCoroutineScope()
    val s = state.settings
    var activeCategory by remember { mutableStateOf(SettingsCategory.PATHS) }
    val scrollState = rememberScrollState()

    LaunchedEffect(Unit) {
        state.refreshModelPaths()
    }

    Column(
        verticalArrangement = Arrangement.spacedBy(8.dp),
        modifier = Modifier
            .width(424.dp)
            .fillMaxHeight()
            .background(LiteGraphTheme.PanelBg)
            .border(1.dp, LiteGraphTheme.PanelBorder)
            .padding(12.dp),
    ) {
        // ---- Header ----
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text(
                "Settings",
                color = LiteGraphTheme.TextPrimary,
                fontWeight = FontWeight.Bold,
                fontSize = 14.sp,
                modifier = Modifier.weight(1f),
            )
            Text(
                "Reset Defaults",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 10.5.sp,
                modifier = Modifier
                    .clip(RoundedCornerShape(4.dp))
                    .clickable {
                        val defaults = QuirkySettingsDto(modelRoots = s.modelRoots)
                        state.updateSettings(defaults)
                        state.statusMessage = "Reset settings to defaults (kept model roots)"
                    }
                    .padding(horizontal = 6.dp, vertical = 2.dp),
            )
            Spacer(Modifier.width(4.dp))
            Text(
                "✕",
                color = LiteGraphTheme.TextSecondary,
                modifier = Modifier.clickable { state.activeSidebarTab = SidebarTab.NONE }.padding(4.dp),
            )
        }

        // ---- Category Tab Bar ----
        Row(
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            for (cat in SettingsCategory.entries) {
                val selected = activeCategory == cat
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(5.dp))
                        .background(if (selected) LiteGraphTheme.AccentBlue.copy(alpha = 0.24f) else Color(0xFF212226))
                        .border(1.dp, if (selected) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                        .clickable { activeCategory = cat }
                        .padding(vertical = 5.dp),
                ) {
                    Text(
                        text = cat.label,
                        color = if (selected) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                        fontSize = 10.5.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                        maxLines = 1,
                    )
                }
            }
        }

        HorizontalDivider(color = LiteGraphTheme.PanelBorder)

        // ---- Scrollable Body with Visible Scrollbar ----
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            Column(
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier
                    .fillMaxSize()
                    .verticalScroll(scrollState)
                    .padding(end = 10.dp),
            ) {
                when (activeCategory) {
                    SettingsCategory.PATHS -> ModelPathsSettingsSection(state, s)
                    SettingsCategory.GPU -> GpuExecutionSettingsSection(state, s)
                    SettingsCategory.SAMPLING -> SamplingSettingsSection(state, s)
                    SettingsCategory.OUTPUT -> OutputSettingsSection(state, s)
                    SettingsCategory.CANVAS -> CanvasSettingsSection(state, s)
                    SettingsCategory.SERVER -> ServerSettingsSection(state)
                    SettingsCategory.EXTENSIONS -> PluginExtensionsSettingsSection(state)
                }
            }
            VerticalScrollbar(
                adapter = rememberScrollbarAdapter(scrollState),
                modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight(),
                style = LiteGraphTheme.ScrollbarStyleDark,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ModelPathsSettingsSection(state: GraphEditorState, s: QuirkySettingsDto) {
    val scope = rememberCoroutineScope()
    val status = state.modelPathsStatus
    var newPath by remember { mutableStateOf("") }
    var newFormat by remember { mutableStateOf(ModelRootFormat.COMFY) }
    var outputOverrideDraft by remember(s.outputDirOverride) { mutableStateOf(s.outputDirOverride) }
    var inputOverrideDraft by remember(s.inputDirOverride) { mutableStateOf(s.inputDirOverride) }

    SettingsSectionTitle("MODEL ROOT DIRECTORIES")
    SettingsHint(
        "Point QuirkyUI at any ComfyUI, A1111/Forge, or SD.Next directory (or its models/ folder) to share checkpoints, UNETs, VAEs, LoRAs, and text encoders without duplicating weights."
    )

    // Auto-detect local ~/ComfyUI
    SettingsToggleRow(
        label = "Auto-detect local ComfyUI installation",
        subtitle = status?.let {
            val tag = if (it.comfyUiExists) "Found" else "Not found"
            "$tag: ${it.comfyUiDir}"
        },
        checked = s.autoDetectLocalComfyUi,
    ) { next ->
        state.updateSettings(s.copy(autoDetectLocalComfyUi = next))
    }

    // Configured custom model roots
    if (s.modelRoots.isNotEmpty()) {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            s.modelRoots.forEachIndexed { idx, root ->
                val rootStatus = status?.roots?.firstOrNull { it.path == root.path }
                val exists = rootStatus?.exists ?: FolderPaths.expandUserPath(root.path).isDirectory
                val curFormat = ModelRootFormat.fromString(root.format)

                Column(
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(6.dp))
                        .background(Color(0xFF1F2127))
                        .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(6.dp))
                        .padding(8.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .clip(CircleShape)
                                .background(
                                    when {
                                        !root.enabled -> Color(0xFF6B7280)
                                        exists -> LiteGraphTheme.AccentGreen
                                        else -> LiteGraphTheme.AccentRed
                                    }
                                ),
                        )
                        Text(
                            text = root.path,
                            color = if (root.enabled) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f),
                        )
                        Text(
                            text = if (exists) "Found" else "Missing",
                            color = if (exists) LiteGraphTheme.AccentGreen else LiteGraphTheme.AccentRed,
                            fontSize = 9.5.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        // 3-way format selector: ComfyUI / A1111 / SD.Next
                        for (fmt in ModelRootFormat.entries) {
                            val active = curFormat == fmt
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(if (active) LiteGraphTheme.AccentBlue.copy(alpha = 0.24f) else LiteGraphTheme.WidgetBg)
                                    .border(1.dp, if (active) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                                    .clickable {
                                        val updated = s.modelRoots.toMutableList()
                                        updated[idx] = root.copy(format = fmt.name)
                                        state.updateSettings(s.copy(modelRoots = updated))
                                    }
                                    .padding(horizontal = 6.dp, vertical = 2.dp),
                            ) {
                                Text(
                                    fmt.shortLabel,
                                    color = if (active) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                                    fontSize = 9.5.sp,
                                    fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                                )
                            }
                        }

                        Spacer(Modifier.weight(1f))

                        // Enable / Disable toggle
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(4.dp))
                                .background(if (root.enabled) LiteGraphTheme.AccentGreen.copy(alpha = 0.18f) else LiteGraphTheme.WidgetBg)
                                .border(
                                    1.dp,
                                    if (root.enabled) LiteGraphTheme.AccentGreen.copy(alpha = 0.65f) else LiteGraphTheme.WidgetBorder,
                                    RoundedCornerShape(4.dp),
                                )
                                .clickable {
                                    val updated = s.modelRoots.toMutableList()
                                    updated[idx] = root.copy(enabled = !root.enabled)
                                    state.updateSettings(s.copy(modelRoots = updated))
                                }
                                .padding(horizontal = 6.dp, vertical = 2.dp),
                        ) {
                            Text(
                                if (root.enabled) "ON" else "OFF",
                                color = if (root.enabled) LiteGraphTheme.AccentGreen else LiteGraphTheme.TextSecondary,
                                fontSize = 9.5.sp,
                                fontWeight = FontWeight.Bold,
                            )
                        }

                        // Remove
                        Text(
                            "✕",
                            color = LiteGraphTheme.AccentRed,
                            fontSize = 11.sp,
                            modifier = Modifier
                                .clickable {
                                    val updated = s.modelRoots.toMutableList().also { it.removeAt(idx) }
                                    state.updateSettings(s.copy(modelRoots = updated))
                                }
                                .padding(horizontal = 4.dp, vertical = 1.dp),
                        )
                    }
                }
            }
        }
    }

    // Add New Model Root Card
    Column(
        verticalArrangement = Arrangement.spacedBy(6.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(6.dp))
            .background(Color(0xFF1C2029))
            .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(6.dp))
            .padding(8.dp),
    ) {
        Text("Add Model Root", color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
            SettingsTextInput(
                value = newPath,
                onValueChange = { newPath = it },
                placeholder = "/path/to/ComfyUI or stable-diffusion-webui",
                state = state,
                modifier = Modifier.weight(1f),
            )
            SidebarActionChip("Browse...") {
                scope.launch {
                    val picked = chooseDirectory("Select Model Root Directory")
                    if (picked != null) newPath = picked.absolutePath
                    state.requestCanvasFocus()
                }
            }
        }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Text("Format:", color = LiteGraphTheme.TextSecondary, fontSize = 10.sp)
            for (fmt in ModelRootFormat.entries) {
                val active = newFormat == fmt
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .background(if (active) LiteGraphTheme.AccentBlue.copy(alpha = 0.24f) else LiteGraphTheme.WidgetBg)
                        .border(1.dp, if (active) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                        .clickable { newFormat = fmt }
                        .padding(horizontal = 7.dp, vertical = 3.dp),
                ) {
                    Text(
                        fmt.label,
                        color = if (active) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                    )
                }
            }
            Spacer(Modifier.weight(1f))
            SidebarActionChip("+ Add", accent = true) {
                val trimmed = newPath.trim()
                if (trimmed.isNotEmpty() && s.modelRoots.none { it.path == trimmed }) {
                    val updated = s.modelRoots + ModelRootEntry(path = trimmed, format = newFormat.name, enabled = true)
                    state.updateSettings(s.copy(modelRoots = updated))
                    newPath = ""
                }
            }
        }
    }

    // Detected Model Index + Rescan
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
        SettingsSectionTitle("INDEXED MODELS")
        Spacer(Modifier.weight(1f))
        SidebarActionChip("Rescan Models", accent = true) {
            state.rescanModels()
        }
    }
    if (status != null && status.folderCounts.isNotEmpty()) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalArrangement = Arrangement.spacedBy(5.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            for ((folder, count) in status.folderCounts) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
                        .padding(horizontal = 7.dp, vertical = 3.dp),
                ) {
                    Text(folder, color = LiteGraphTheme.TextSecondary, fontSize = 10.sp)
                    Text(
                        "$count",
                        color = if (count > 0) LiteGraphTheme.AccentGreen else LiteGraphTheme.TextSecondary,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }
        }
    }

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    // Output & Input Directory Overrides
    SettingsSectionTitle("OUTPUT & INPUT DIRECTORIES")
    DirectoryOverrideRow(
        label = "Output Directory",
        value = outputOverrideDraft,
        activeDefault = status?.outputDir ?: FolderPaths.outputDir.absolutePath,
        state = state,
        onValueChange = { outputOverrideDraft = it },
        onApply = { state.updateSettings(s.copy(outputDirOverride = outputOverrideDraft.trim())) },
        onBrowse = {
            scope.launch {
                chooseDirectory("Select Output Directory", outputOverrideDraft.takeIf { it.isNotBlank() }?.let(::File))?.let { dir ->
                    outputOverrideDraft = dir.absolutePath
                    state.updateSettings(s.copy(outputDirOverride = dir.absolutePath))
                }
                state.requestCanvasFocus()
            }
        },
        onReset = {
            outputOverrideDraft = ""
            state.updateSettings(s.copy(outputDirOverride = ""))
        },
    )

    DirectoryOverrideRow(
        label = "Input Directory",
        value = inputOverrideDraft,
        activeDefault = status?.inputDir ?: FolderPaths.inputDir.absolutePath,
        state = state,
        onValueChange = { inputOverrideDraft = it },
        onApply = { state.updateSettings(s.copy(inputDirOverride = inputOverrideDraft.trim())) },
        onBrowse = {
            scope.launch {
                chooseDirectory("Select Input Directory", inputOverrideDraft.takeIf { it.isNotBlank() }?.let(::File))?.let { dir ->
                    inputOverrideDraft = dir.absolutePath
                    state.updateSettings(s.copy(inputDirOverride = dir.absolutePath))
                }
                state.requestCanvasFocus()
            }
        },
        onReset = {
            inputOverrideDraft = ""
            state.updateSettings(s.copy(inputDirOverride = ""))
        },
    )
}

@Composable
private fun DirectoryOverrideRow(
    label: String,
    value: String,
    activeDefault: String,
    state: GraphEditorState,
    onValueChange: (String) -> Unit,
    onApply: () -> Unit,
    onBrowse: () -> Unit,
    onReset: () -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text(label, color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.Medium, modifier = Modifier.weight(1f))
            if (value.isNotBlank()) {
                Text(
                    "Reset",
                    color = LiteGraphTheme.AccentBlue,
                    fontSize = 10.sp,
                    modifier = Modifier.clickable(onClick = onReset).padding(horizontal = 4.dp),
                )
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
            SettingsTextInput(
                value = value,
                onValueChange = onValueChange,
                placeholder = "Default: $activeDefault",
                state = state,
                modifier = Modifier.weight(1f),
            )
            SidebarActionChip("Browse", onClick = onBrowse)
            SidebarActionChip("Apply", accent = true, onClick = onApply)
        }
    }
}

@Composable
private fun GpuExecutionSettingsSection(state: GraphEditorState, s: QuirkySettingsDto) {
    SettingsSectionTitle("DEFAULT ATTENTION BACKEND")
    val attnBackends = buildList {
        add(AttentionBackend.PYTORCH)
        if (TorchRuntime.int8AttentionAvailable) add(AttentionBackend.COMFY_KITCHEN_INT8)
    }
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        for (backend in attnBackends) {
            SettingsOptionRow(
                label = if (backend == AttentionBackend.COMFY_KITCHEN_INT8) "Comfy Kitchen INT8 Attention" else "PyTorch SDPA (Default)",
                selected = AttentionBackend.fromComfyName(s.defaultAttentionBackend) == backend,
            ) {
                state.updateSettings(s.copy(defaultAttentionBackend = backend.comfyName))
                state.statusMessage = "Default attention: ${backend.comfyName}"
            }
        }
    }

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("VRAM RESERVATION & AIMDO STREAMING")
    SettingsHint(
        "Activation headroom reserved before offloading other models or switching to aimdo VBAR streaming."
    )
    SettingsChipPickerRow(
        label = "VRAM Reserve",
        options = listOf(2048 to "2 GB", 3072 to "3 GB", 4200 to "4.2 GB", 6144 to "6 GB"),
        selected = s.vramReserveMb,
        onSelect = { mb -> state.updateSettings(s.copy(vramReserveMb = mb)) },
    )
    SettingsChipPickerRow(
        label = "aimdo Headroom",
        options = listOf(256 to "256 MB", 512 to "512 MB", 1024 to "1 GB", 2048 to "2 GB"),
        selected = s.aimdoHeadroomMb,
        onSelect = { mb -> state.updateSettings(s.copy(aimdoHeadroomMb = mb)) },
    )

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("MEMORY LIFECYCLE")
    SettingsToggleRow(
        label = "Auto-offload models to CPU after prompt finishes",
        subtitle = "Frees GPU VRAM automatically once queue becomes idle.",
        checked = s.offloadAfterPrompt,
    ) { next ->
        state.updateSettings(s.copy(offloadAfterPrompt = next))
    }
    SettingsToggleRow(
        label = "Clear CUDA allocator cache between nodes",
        subtitle = "Reduces peak VRAM fragmentation at a slight speed cost.",
        checked = s.emptyCacheBetweenNodes,
    ) { next ->
        state.updateSettings(s.copy(emptyCacheBetweenNodes = next))
    }

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("EXECUTION CACHE POLICY")
    SettingsHint("Classic caches the active workflow; LRU retains cross-workflow outputs up to the limit; None always recomputes.")
    val currentCacheMode = ExecutionCacheMode.fromString(s.cacheMode)
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        for (mode in ExecutionCacheMode.entries) {
            SettingsOptionRow(
                label = mode.label,
                selected = currentCacheMode == mode,
            ) {
                state.updateSettings(s.copy(cacheMode = mode.name))
                state.statusMessage = "Cache mode: ${mode.label}"
            }
        }
    }
    if (currentCacheMode == ExecutionCacheMode.LRU) {
        SettingsChipPickerRow(
            label = "LRU Max Entries",
            options = listOf(16 to "16", 32 to "32", 64 to "64", 128 to "128"),
            selected = s.cacheLruLimit,
            onSelect = { lim -> state.updateSettings(s.copy(cacheLruLimit = lim)) },
        )
    }
}

@Composable
private fun SamplingSettingsSection(state: GraphEditorState, s: QuirkySettingsDto) {
    val currentPreview = LatentPreviewMode.fromString(s.previewMode)

    SettingsSectionTitle("LATENT PREVIEW")
    SettingsHint("Disable live preview for maximum it/s and zero GPU sync between steps.")
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        for (mode in LatentPreviewMode.entries) {
            SettingsOptionRow(
                label = mode.label,
                selected = currentPreview == mode,
            ) {
                state.updateSettings(s.copy(previewMode = mode.name))
                state.statusMessage = "Latent preview: ${mode.label}"
            }
        }
    }

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("PREVIEW QUALITY")
    SettingsChipPickerRow(
        label = "Max Preview Size",
        options = listOf(256 to "256px", 384 to "384px", 512 to "512px", 768 to "768px"),
        selected = s.previewMaxSize,
        onSelect = { sz -> state.updateSettings(s.copy(previewMaxSize = sz)) },
    )
    SettingsChipPickerRow(
        label = "JPEG Quality",
        options = listOf(60 to "60%", 75 to "75%", 80 to "80%", 92 to "92%"),
        selected = s.previewJpegQuality,
        onSelect = { q -> state.updateSettings(s.copy(previewJpegQuality = q)) },
    )

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("DEFAULT SEED CONTROL (NEW NODES)")
    SettingsChipPickerRow(
        label = "After Generate",
        options = listOf(
            "randomize" to "Randomize",
            "increment" to "Increment",
            "decrement" to "Decrement",
            "fixed" to "Fixed",
        ),
        selected = s.defaultSeedControl,
        onSelect = { mode -> state.updateSettings(s.copy(defaultSeedControl = mode)) },
    )
}

@Composable
private fun OutputSettingsSection(state: GraphEditorState, s: QuirkySettingsDto) {
    var prefixDraft by remember(s.defaultFilenamePrefix) { mutableStateOf(s.defaultFilenamePrefix) }

    SettingsSectionTitle("PNG METADATA & NAMING")
    SettingsToggleRow(
        label = "Embed workflow & prompt JSON in saved PNGs",
        subtitle = "Disable to export clean images without embedded prompts.",
        checked = s.embedWorkflowMetadata,
    ) { next ->
        state.updateSettings(s.copy(embedWorkflowMetadata = next))
    }

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text("Default SaveImage filename prefix", color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.Medium)
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.fillMaxWidth()) {
            SettingsTextInput(
                value = prefixDraft,
                onValueChange = { prefixDraft = it },
                placeholder = "QuirkyUI",
                state = state,
                modifier = Modifier.weight(1f),
            )
            SidebarActionChip("Apply", accent = true) {
                state.updateSettings(s.copy(defaultFilenamePrefix = prefixDraft.trim().ifBlank { "QuirkyUI" }))
            }
        }
    }

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("WORKFLOW & HISTORY")
    SettingsToggleRow(
        label = "Auto-save named workflow before queueing",
        subtitle = "Automatically saves changes when pressing Queue Prompt.",
        checked = s.autoSaveOnQueue,
    ) { next ->
        state.updateSettings(s.copy(autoSaveOnQueue = next))
    }

    SettingsChipPickerRow(
        label = "Max History Entries",
        options = listOf(50 to "50", 100 to "100", 200 to "200", 500 to "500"),
        selected = s.maxHistoryItems,
        onSelect = { max -> state.updateSettings(s.copy(maxHistoryItems = max)) },
    )
}

@Composable
private fun CanvasSettingsSection(state: GraphEditorState, s: QuirkySettingsDto) {
    val curLinkStyle = LinkRenderStyle.fromString(s.linkStyle)

    SettingsSectionTitle("LINK WIRE STYLE")
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        for (style in LinkRenderStyle.entries) {
            SettingsOptionRow(
                label = style.label,
                selected = curLinkStyle == style,
            ) {
                state.updateSettings(s.copy(linkStyle = style.name))
            }
        }
    }

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("GRID & SNAPPING")
    SettingsToggleRow(label = "Show background grid", checked = s.showGrid) { next ->
        state.updateSettings(s.copy(showGrid = next))
    }
    SettingsToggleRow(label = "Snap nodes to grid on drop", checked = s.snapToGrid) { next ->
        state.updateSettings(s.copy(snapToGrid = next))
    }
    SettingsChipPickerRow(
        label = "Grid Size",
        options = listOf(10 to "10px", 20 to "20px", 25 to "25px", 40 to "40px"),
        selected = s.gridSize,
        onSelect = { px -> state.updateSettings(s.copy(gridSize = px)) },
    )

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("HUD & NAVIGATION")
    SettingsToggleRow(label = "Show node ID badges (#1, #2...)", checked = s.showNodeIds) { next ->
        state.updateSettings(s.copy(showNodeIds = next))
    }
    SettingsToggleRow(label = "Show floating top progress bar", checked = s.showProgressBar) { next ->
        state.updateSettings(s.copy(showProgressBar = next))
    }
    SettingsToggleRow(label = "Show bottom shortcut HUD", checked = s.showZoomHud) { next ->
        state.updateSettings(s.copy(showZoomHud = next))
    }
    SettingsToggleRow(label = "Show canvas minimap", checked = s.showMinimap) { next ->
        state.updateSettings(s.copy(showMinimap = next))
    }
    SettingsToggleRow(label = "Invert scroll-wheel zoom direction", checked = s.invertZoomScroll) { next ->
        state.updateSettings(s.copy(invertZoomScroll = next))
    }
    SettingsChipPickerRow(
        label = "Zoom Speed",
        options = listOf(1.06f to "Gentle", 1.12f to "Normal", 1.22f to "Fast"),
        selected = listOf(1.06f, 1.12f, 1.22f).minBy { kotlin.math.abs(it - s.zoomSensitivity) },
        onSelect = { sens -> state.updateSettings(s.copy(zoomSensitivity = sens)) },
    )
}

@Composable
private fun ServerSettingsSection(state: GraphEditorState) {
    val scope = rememberCoroutineScope()

    SettingsSectionTitle("BACKEND SERVER CONNECTION")
    SettingsHint("Connect to QuirkyUI's embedded native server (default :8189) or any remote ComfyUI-compatible server.")

    SettingsTextInput(
        value = state.serverUrlInput,
        onValueChange = { state.serverUrlInput = it },
        placeholder = "http://127.0.0.1:8189",
        state = state,
        modifier = Modifier.fillMaxWidth(),
    )

    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.fillMaxWidth()) {
        SidebarActionChip("Connect", accent = true, modifier = Modifier.weight(1f)) {
            state.connectTo(state.serverUrlInput)
        }
        SidebarActionChip("Local (:8189)", modifier = Modifier.weight(0.9f)) {
            state.connectTo("http://127.0.0.1:8189")
        }
        SidebarActionChip("Refresh", modifier = Modifier.weight(0.8f)) {
            scope.launch { state.refreshFromServer() }
        }
    }

    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

    SettingsSectionTitle("SYSTEM STATUS")
    Column(
        verticalArrangement = Arrangement.spacedBy(4.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(6.dp))
            .background(Color(0xFF1F2127))
            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(6.dp))
            .padding(9.dp),
    ) {
        StatusKvRow("Connection", if (state.connected) "Connected (${state.systemStats.serverLabel})" else "Disconnected")
        StatusKvRow("Device", state.systemStats.deviceName)
        if (state.systemStats.vramTotalMb > 0) {
            val used = (state.systemStats.vramTotalMb - state.systemStats.vramFreeMb).coerceAtLeast(0)
            StatusKvRow("VRAM", "$used / ${state.systemStats.vramTotalMb} MB" + if (state.systemStats.aimdoActive) " [aimdo]" else "")
        }
        StatusKvRow("Registered Nodes", "${state.schemas.size}")
        state.customNodesInventory?.let { inv ->
            StatusKvRow("Custom Node Packs", "${inv.enabledPacks} active / ${inv.totalPacks} total")
        }
    }
}

@Composable
private fun StatusKvRow(k: String, v: String) {
    Row(modifier = Modifier.fillMaxWidth()) {
        Text(k, color = LiteGraphTheme.TextSecondary, fontSize = 10.5.sp, modifier = Modifier.width(126.dp))
        Text(
            v,
            color = LiteGraphTheme.TextPrimary,
            fontSize = 10.5.sp,
            fontFamily = FontFamily.Monospace,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
private fun SettingsHint(text: String) {
    Text(
        text = text,
        color = LiteGraphTheme.TextSecondary,
        fontSize = 10.5.sp,
        lineHeight = 13.5.sp,
    )
}

@Composable
private fun SettingsTextInput(
    value: String,
    onValueChange: (String) -> Unit,
    placeholder: String,
    state: GraphEditorState,
    modifier: Modifier = Modifier,
) {
    Box(
        contentAlignment = Alignment.CenterStart,
        modifier = modifier
            .height(27.dp)
            .clip(RoundedCornerShape(4.dp))
            .background(LiteGraphTheme.WidgetBg)
            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
            .padding(horizontal = 8.dp),
    ) {
        if (value.isEmpty()) {
            Text(
                placeholder,
                color = LiteGraphTheme.TextSecondary.copy(alpha = 0.6f),
                fontSize = 10.5.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        BasicTextField(
            value = value,
            onValueChange = onValueChange,
            singleLine = true,
            textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, fontFamily = FontFamily.Monospace),
            cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
            modifier = Modifier
                .fillMaxWidth()
                .onFocusChanged { state.isTextInputFocused = it.isFocused },
        )
    }
}

@Composable
private fun <T> SettingsChipPickerRow(
    label: String,
    options: List<Pair<T, String>>,
    selected: T,
    onSelect: (T) -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.fillMaxWidth()) {
        Text(label, color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.Medium)
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
            for ((optVal, optLabel) in options) {
                val active = selected == optVal
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(5.dp))
                        .background(if (active) LiteGraphTheme.AccentBlue.copy(alpha = 0.24f) else LiteGraphTheme.WidgetBg)
                        .border(1.dp, if (active) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                        .clickable { onSelect(optVal) }
                        .padding(vertical = 5.dp),
                ) {
                    Text(
                        text = optLabel,
                        color = if (active) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                        fontSize = 10.5.sp,
                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                    )
                }
            }
        }
    }
}

@Composable
private fun PluginExtensionsSettingsSection(state: GraphEditorState) {
    @Suppress("UNUSED_VARIABLE")
    val extRev = state.frontendExtensions.revision
    val specs = state.frontendExtensions.pluginSettings()
    if (specs.isEmpty()) {
        Text(
            "No custom plugin settings registered yet.",
            color = LiteGraphTheme.TextSecondary,
            fontSize = 11.sp,
        )
        return
    }
    val grouped = specs.groupBy { it.category }
    for ((cat, items) in grouped) {
        SettingsSectionTitle(cat.uppercase())
        for (spec in items) {
            val curVal = state.getPluginSetting(spec.id, spec.defaultValue)
            when (spec.type.uppercase()) {
                "BOOLEAN" -> {
                    SettingsToggleRow(
                        label = spec.label,
                        checked = curVal.equals("true", ignoreCase = true),
                        subtitle = spec.description.ifBlank { null },
                    ) { checked ->
                        state.setPluginSetting(spec, checked.toString())
                    }
                }
                "COMBO" -> {
                    SettingsChipPickerRow(
                        label = spec.label,
                        options = spec.options.map { it to it },
                        selected = curVal,
                    ) { chosen ->
                        state.setPluginSetting(spec, chosen)
                    }
                }
                else -> {
                    Column(verticalArrangement = Arrangement.spacedBy(3.dp), modifier = Modifier.fillMaxWidth()) {
                        Text(spec.label, color = LiteGraphTheme.TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.Medium)
                        if (spec.description.isNotBlank()) {
                            Text(spec.description, color = LiteGraphTheme.TextSecondary, fontSize = 9.5.sp)
                        }
                        SettingsTextInput(
                            value = curVal,
                            onValueChange = { state.setPluginSetting(spec, it) },
                            placeholder = spec.defaultValue,
                            state = state,
                        )
                    }
                }
            }
        }
    }
}
