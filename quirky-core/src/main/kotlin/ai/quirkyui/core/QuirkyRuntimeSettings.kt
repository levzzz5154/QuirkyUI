package ai.quirkyui.core

import ai.quirkyui.torch.AimdoManager
import ai.quirkyui.torch.VramCoordinator
import kotlinx.serialization.Serializable

@Serializable
enum class LatentPreviewMode(val label: String) {
    NONE("None (Fastest, no GPU sync)"),
    FAST_EVERY_2("Fast RGB (Every 2 steps)"),
    FAST_EVERY_STEP("Fast RGB (Every step)"),
    TAESD("TAESD Neural (Auto-fallback to Fast RGB)");

    companion object {
        fun fromString(s: String): LatentPreviewMode = when (s.trim().uppercase()) {
            "NONE", "OFF", "DISABLED" -> NONE
            "FAST_EVERY_STEP", "EVERY_STEP", "ALWAYS" -> FAST_EVERY_STEP
            "TAESD", "NEURAL", "AUTO" -> TAESD
            else -> FAST_EVERY_2
        }
    }
}

@Serializable
enum class ExecutionCacheMode(val label: String) {
    CLASSIC("Classic (Current Workflow)"),
    LRU("LRU (Cross-Workflow Bounded)"),
    NONE("None (Always Recompute)");

    companion object {
        fun fromString(s: String): ExecutionCacheMode = when (s.trim().uppercase()) {
            "LRU" -> LRU
            "NONE", "OFF", "DISABLED" -> NONE
            else -> CLASSIC
        }
    }
}

@Serializable
enum class ModelRootFormat(val label: String, val shortLabel: String) {
    COMFY("ComfyUI", "ComfyUI"),
    A1111("A1111 / Forge", "A1111"),
    SDNEXT("SD.Next", "SD.Next");

    companion object {
        fun fromString(s: String): ModelRootFormat = when (s.trim().uppercase()) {
            "A1111", "AUTOMATIC1111", "FORGE", "WEBUI" -> A1111
            "SDNEXT", "SD.NEXT", "SD_NEXT", "VLAD" -> SDNEXT
            else -> COMFY
        }
    }
}

@Serializable
data class ModelRootEntry(
    val path: String,
    val format: String = ModelRootFormat.COMFY.name,
    val enabled: Boolean = true,
    val label: String = "",
)

@Serializable
enum class LinkRenderStyle(val label: String) {
    SPLINE("Bezier Spline"),
    LINEAR("Straight Line"),
    ORTHOGONAL("Orthogonal (90°)");

    companion object {
        fun fromString(s: String): LinkRenderStyle = when (s.trim().uppercase()) {
            "LINEAR", "STRAIGHT" -> LINEAR
            "ORTHOGONAL", "STEP", "MANHATTAN" -> ORTHOGONAL
            else -> SPLINE
        }
    }
}

@Serializable
data class QuirkySettingsDto(
    // Sampling & Previews
    val previewMode: String = LatentPreviewMode.FAST_EVERY_2.name,
    val previewMaxSize: Int = 384,
    val previewJpegQuality: Int = 80,
    val defaultSeedControl: String = "randomize",

    // Execution & GPU / VRAM
    val defaultAttentionBackend: String = "pytorch attention",
    val vramReserveMb: Int = 4200,
    val aimdoHeadroomMb: Int = 512,
    val offloadAfterPrompt: Boolean = false,
    val emptyCacheBetweenNodes: Boolean = false,
    val cacheMode: String = ExecutionCacheMode.CLASSIC.name,
    val cacheLruLimit: Int = 64,
    val enableCorsHeader: String = "",

    // Model Paths & Directories
    val autoDetectLocalComfyUi: Boolean = true,
    val modelRoots: List<ModelRootEntry> = emptyList(),
    val outputDirOverride: String = "",
    val inputDirOverride: String = "",

    // Output & Metadata
    val embedWorkflowMetadata: Boolean = true,
    val defaultFilenamePrefix: String = "QuirkyUI",
    val autoSaveOnQueue: Boolean = false,
    val maxHistoryItems: Int = 200,

    // Canvas & UI
    val linkStyle: String = LinkRenderStyle.SPLINE.name,
    val showGrid: Boolean = true,
    val snapToGrid: Boolean = false,
    val gridSize: Int = 20,
    val showNodeIds: Boolean = true,
    val showProgressBar: Boolean = true,
    val showZoomHud: Boolean = true,
    val showMinimap: Boolean = true,
    val invertZoomScroll: Boolean = false,
    val zoomSensitivity: Float = 1.12f,
)

/**
 * Shared runtime settings updated by the UI Settings panel (and `POST /quirky/settings`).
 */
object QuirkyRuntimeSettings {
    @Volatile var previewMode: LatentPreviewMode = LatentPreviewMode.FAST_EVERY_2
    @Volatile var previewMaxSize: Int = 384
    @Volatile var previewJpegQuality: Int = 80
    @Volatile var defaultSeedControl: String = "randomize"

    @Volatile var defaultAttentionBackend: String = "pytorch attention"
    @Volatile var vramReserveMb: Int = 4200
    @Volatile var aimdoHeadroomMb: Int = 512
    @Volatile var offloadAfterPrompt: Boolean = false
    @Volatile var emptyCacheBetweenNodes: Boolean = false
    @Volatile var cacheMode: ExecutionCacheMode = ExecutionCacheMode.CLASSIC
    @Volatile var cacheLruLimit: Int = 64
    @Volatile var enableCorsHeader: String = ""

    @Volatile var autoDetectLocalComfyUi: Boolean = true
    @Volatile var modelRoots: List<ModelRootEntry> = emptyList()
    @Volatile var outputDirOverride: String = ""
    @Volatile var inputDirOverride: String = ""

    @Volatile var embedWorkflowMetadata: Boolean = true
    @Volatile var defaultFilenamePrefix: String = "QuirkyUI"
    @Volatile var autoSaveOnQueue: Boolean = false
    @Volatile var maxHistoryItems: Int = 200

    @Volatile var linkStyle: LinkRenderStyle = LinkRenderStyle.SPLINE
    @Volatile var showGrid: Boolean = true
    @Volatile var snapToGrid: Boolean = false
    @Volatile var gridSize: Int = 20
    @Volatile var showNodeIds: Boolean = true
    @Volatile var showProgressBar: Boolean = true
    @Volatile var showZoomHud: Boolean = true
    @Volatile var showMinimap: Boolean = true
    @Volatile var invertZoomScroll: Boolean = false
    @Volatile var zoomSensitivity: Float = 1.12f

    fun toDto(): QuirkySettingsDto = QuirkySettingsDto(
        previewMode = previewMode.name,
        previewMaxSize = previewMaxSize,
        previewJpegQuality = previewJpegQuality,
        defaultSeedControl = defaultSeedControl,
        defaultAttentionBackend = defaultAttentionBackend,
        vramReserveMb = vramReserveMb,
        aimdoHeadroomMb = aimdoHeadroomMb,
        offloadAfterPrompt = offloadAfterPrompt,
        emptyCacheBetweenNodes = emptyCacheBetweenNodes,
        cacheMode = cacheMode.name,
        cacheLruLimit = cacheLruLimit,
        enableCorsHeader = enableCorsHeader,
        autoDetectLocalComfyUi = autoDetectLocalComfyUi,
        modelRoots = modelRoots,
        outputDirOverride = outputDirOverride,
        inputDirOverride = inputDirOverride,
        embedWorkflowMetadata = embedWorkflowMetadata,
        defaultFilenamePrefix = defaultFilenamePrefix,
        autoSaveOnQueue = autoSaveOnQueue,
        maxHistoryItems = maxHistoryItems,
        linkStyle = linkStyle.name,
        showGrid = showGrid,
        snapToGrid = snapToGrid,
        gridSize = gridSize,
        showNodeIds = showNodeIds,
        showProgressBar = showProgressBar,
        showZoomHud = showZoomHud,
        showMinimap = showMinimap,
        invertZoomScroll = invertZoomScroll,
        zoomSensitivity = zoomSensitivity,
    )

    fun apply(dto: QuirkySettingsDto, reloadFolders: Boolean = true) {
        val pathsChanged = autoDetectLocalComfyUi != dto.autoDetectLocalComfyUi ||
            modelRoots != dto.modelRoots ||
            outputDirOverride != dto.outputDirOverride.trim() ||
            inputDirOverride != dto.inputDirOverride.trim()

        previewMode = LatentPreviewMode.fromString(dto.previewMode)
        previewMaxSize = dto.previewMaxSize.coerceIn(128, 1024)
        previewJpegQuality = dto.previewJpegQuality.coerceIn(30, 100)
        defaultSeedControl = dto.defaultSeedControl.takeIf {
            it in setOf("randomize", "increment", "decrement", "fixed")
        } ?: "randomize"

        defaultAttentionBackend = dto.defaultAttentionBackend
        vramReserveMb = dto.vramReserveMb.coerceIn(512, 24_576)
        aimdoHeadroomMb = dto.aimdoHeadroomMb.coerceIn(128, 8192)
        offloadAfterPrompt = dto.offloadAfterPrompt
        emptyCacheBetweenNodes = dto.emptyCacheBetweenNodes
        cacheMode = ExecutionCacheMode.fromString(dto.cacheMode)
        cacheLruLimit = dto.cacheLruLimit.coerceIn(4, 1024)
        enableCorsHeader = dto.enableCorsHeader.trim()

        VramCoordinator.defaultReserveBytes = vramReserveMb.toLong() * 1024L * 1024L
        AimdoManager.setSimpleVramHeadroom(aimdoHeadroomMb.toLong() * 1024L * 1024L)

        autoDetectLocalComfyUi = dto.autoDetectLocalComfyUi
        modelRoots = dto.modelRoots.map {
            it.copy(
                path = it.path.trim(),
                format = ModelRootFormat.fromString(it.format).name,
                label = it.label.trim(),
            )
        }.filter { it.path.isNotBlank() }
        outputDirOverride = dto.outputDirOverride.trim()
        inputDirOverride = dto.inputDirOverride.trim()

        embedWorkflowMetadata = dto.embedWorkflowMetadata
        defaultFilenamePrefix = dto.defaultFilenamePrefix.trim().ifBlank { "QuirkyUI" }
        autoSaveOnQueue = dto.autoSaveOnQueue
        maxHistoryItems = dto.maxHistoryItems.coerceIn(10, 2000)

        linkStyle = LinkRenderStyle.fromString(dto.linkStyle)
        showGrid = dto.showGrid
        snapToGrid = dto.snapToGrid
        gridSize = dto.gridSize.coerceIn(5, 100)
        showNodeIds = dto.showNodeIds
        showProgressBar = dto.showProgressBar
        showZoomHud = dto.showZoomHud
        showMinimap = dto.showMinimap
        invertZoomScroll = dto.invertZoomScroll
        zoomSensitivity = dto.zoomSensitivity.coerceIn(1.03f, 1.40f)

        if (reloadFolders && pathsChanged) {
            FolderPaths.reloadPaths()
        }
    }
}
