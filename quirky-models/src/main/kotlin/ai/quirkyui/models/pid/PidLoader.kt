package ai.quirkyui.models.pid

import ai.quirkyui.models.samplers.ModelSamplingDiscreteFlow
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.DType
import ai.quirkyui.torch.SafetensorEntry
import ai.quirkyui.torch.SafetensorsFile
import org.slf4j.LoggerFactory
import java.io.File

/**
 * Loader for PiD (Pixel Diffusion Decoder) checkpoints (`pid_1.5_*` and `pid_1.0_*`),
 * auto-detecting prefix (`net.` / `model.diffusion_model.`), variant (16-ch Flux/QwenImage vs 128-ch Flux2),
 * and quantization (BF16 / INT8-ConvRot / FP8).
 */
object PidLoader {
    private val logger = LoggerFactory.getLogger(PidLoader::class.java)

    private val candidatePrefixes = listOf("", "net.", "model.diffusion_model.", "model.diffusion_model.net.")

    fun isPidDiffusion(entries: Map<String, SafetensorEntry>): Boolean =
        candidatePrefixes.any { p -> "${p}lq_proj.latent_proj.0.weight" in entries }

    fun loadPidModel(file: File): PidModel {
        logger.info("Loading PiD Pixel Diffusion Decoder model: {}", file.name)
        SafetensorsFile(file).use { st ->
            val keyPrefix = candidatePrefixes.firstOrNull { p -> "${p}lq_proj.latent_proj.0.weight" in st.entries } ?: ""

            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyRename = { k -> k.removePrefix(keyPrefix) },
                floatTargetDtype = DType.BFLOAT16,
            )

            val lqConv0Shape = weights.logicalShape("lq_proj.latent_proj.0.weight")
                ?: weights["lq_proj.latent_proj.0.weight"].shape
            val lqHiddenDim = lqConv0Shape[0].toInt()
            val lqProjInCh = lqConv0Shape[1].toInt()

            val patchDepth = weights.keys
                .filter { it.startsWith("patch_blocks.") }
                .mapNotNull { it.removePrefix("patch_blocks.").substringBefore('.').toIntOrNull() }
                .maxOrNull()?.plus(1) ?: 14
            val pixelDepth = weights.keys
                .filter { it.startsWith("pixel_blocks.") }
                .mapNotNull { it.removePrefix("pixel_blocks.").substringBefore('.').toIntOrNull() }
                .maxOrNull()?.plus(1) ?: 2

            val numGates = weights.keys
                .filter { it.startsWith("lq_proj.gate_modules.") }
                .mapNotNull { it.removePrefix("lq_proj.gate_modules.").substringBefore('.').toIntOrNull() }
                .distinct().size
            val lqInterval = if (numGates > 0) (patchDepth + numGates - 1) / numGates else 2

            val pidV15 = weights.contains("lq_proj.pit_head.weight")
            val (lqLatentChannels, latentSpatialDownFactor, lqLatentUnpatchifyFactor) = if (pidV15) {
                when (lqProjInCh) {
                    16 -> Triple(16, 8, 1)
                    32 -> Triple(128, 16, 2)
                    else -> Triple(lqProjInCh, 8, 1)
                }
            } else {
                when (lqProjInCh) {
                    16 -> Triple(16, 8, 1)
                    64 -> Triple(16, 8, 1)
                    128 -> Triple(128, 16, 1)
                    else -> Triple(lqProjInCh, 8, 1)
                }
            }

            val hiddenSize = (weights.logicalShape("s_embedder.proj.weight") ?: weights["s_embedder.proj.weight"].shape)[0].toInt()
            val headDim = weights.opt("patch_blocks.0.attn.q_norm_x.weight")?.size(0)?.toInt() ?: 64
            val numGroups = hiddenSize / headDim
            val pixelHiddenSize = weights.opt("final_layer.norm.weight")?.size(0)?.toInt() ?: 16
            val pixelAttnHiddenSize = (weights.logicalShape("pixel_blocks.0.compress_to_attn.weight")
                ?: weights["pixel_blocks.0.compress_to_attn.weight"].shape)[0].toInt()
            val pixelAttnHeadDim = weights.opt("pixel_blocks.0.attn.q_norm.weight")?.size(0)?.toInt() ?: 72
            val pixelNumGroups = pixelAttnHiddenSize / pixelAttnHeadDim
            val txtEmbedDim = (weights.logicalShape("y_embedder.proj.weight") ?: weights["y_embedder.proj.weight"].shape)[1].toInt()
            val txtMaxLength = weights.opt("y_pos_embedding")?.size(1)?.toInt() ?: 300

            val lqNumResBlocks = weights.keys
                .filter { it.startsWith("lq_proj.latent_proj.") && it.contains(".block.") }
                .mapNotNull { it.removePrefix("lq_proj.latent_proj.").substringBefore('.').toIntOrNull() }
                .distinct().size.coerceAtLeast(1)

            logger.info(
                "Detected PiD '{}' (v1.5={}): patch={}, pixel={}, hidden={}, lqCh={}, lqHidden={}, interval={}, quantized={} ({} MB)",
                file.name, pidV15, patchDepth, pixelDepth, hiddenSize, lqLatentChannels, lqHiddenDim, lqInterval,
                weights.isQuantized, weights.estimatedVramBytes / (1024 * 1024),
            )

            return PidModel(
                weights = weights,
                hiddenSize = hiddenSize,
                numGroups = numGroups,
                pixelHiddenSize = pixelHiddenSize,
                pixelAttnHiddenSize = pixelAttnHiddenSize,
                pixelNumGroups = pixelNumGroups,
                patchDepth = patchDepth,
                pixelDepth = pixelDepth,
                txtEmbedDim = txtEmbedDim,
                txtMaxLength = txtMaxLength,
                lqLatentChannels = lqLatentChannels,
                lqHiddenDim = lqHiddenDim,
                lqNumResBlocks = lqNumResBlocks,
                lqInterval = lqInterval,
                latentSpatialDownFactor = latentSpatialDownFactor,
                lqLatentUnpatchifyFactor = lqLatentUnpatchifyFactor,
                lqConvPaddingMode = if (pidV15) "replicate" else "zeros",
                pitLqInject = pidV15,
                modelSampling = ModelSamplingDiscreteFlow(shift = 1.5f, multiplier = 1000.0f),
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (PiD${if (pidV15) " v1.5" else ""}${if (weights.isQuantized) " INT8-ConvRot" else ""})",
            )
        }
    }
}
