package ai.quirkyui.core

import kotlinx.serialization.Serializable

@Serializable
data class CustomNodeSummaryDto(
    val classType: String,
    val displayName: String,
    val category: String,
)

@Serializable
data class CustomNodePackDto(
    val id: String,
    val name: String,
    val kind: String, // "jar" or "kts"
    val filename: String,
    val path: String,
    val enabled: Boolean,
    val status: String, // "loaded", "disabled", "error"
    val nodeCount: Int,
    val nodes: List<CustomNodeSummaryDto> = emptyList(),
    val samplers: List<String> = emptyList(),
    val schedulers: List<String> = emptyList(),
    val loaders: List<String> = emptyList(),
    val errors: List<String> = emptyList(),
    val sizeBytes: Long = 0L,
    val lastModified: Long = 0L,
    val loadTimeMs: Long = 0L,
)

@Serializable
data class CustomNodesInventoryDto(
    val customNodesDir: String,
    val totalPacks: Int,
    val enabledPacks: Int,
    val disabledPacks: Int,
    val errorPacks: Int,
    val totalCustomNodes: Int,
    val totalRegisteredNodes: Int,
    val packs: List<CustomNodePackDto>,
)

@Serializable
data class ModelRootStatusDto(
    val path: String,
    val resolvedPath: String,
    val format: String,
    val enabled: Boolean,
    val exists: Boolean,
    val label: String = "",
)

@Serializable
data class ModelPathsStatusDto(
    val quirkyRootDir: String,
    val comfyUiDir: String,
    val comfyUiExists: Boolean,
    val autoDetectLocalComfyUi: Boolean,
    val outputDir: String,
    val inputDir: String,
    val roots: List<ModelRootStatusDto> = emptyList(),
    val folderCounts: Map<String, Int> = emptyMap(),
)
