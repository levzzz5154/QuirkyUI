package ai.quirkyui.models.flux2

import ai.quirkyui.models.samplers.ModelSamplingDiscreteFlow
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.DType
import ai.quirkyui.torch.SafetensorEntry
import ai.quirkyui.torch.SafetensorsFile
import org.slf4j.LoggerFactory
import java.io.File

/**
 * Loaders for Flux 2 / Flux 2 Klein diffusion models and Qwen3-8B / Qwen3-4B Klein text encoders.
 */
object Flux2Loader {
    private val logger = LoggerFactory.getLogger(Flux2Loader::class.java)

    fun isFlux2Diffusion(entries: Map<String, SafetensorEntry>): Boolean {
        val prefixes = listOf("", "model.diffusion_model.")
        return prefixes.any { p ->
            "${p}double_stream_modulation_img.lin.weight" in entries &&
                "${p}img_in.weight" in entries &&
                "${p}single_blocks.0.linear1.weight" in entries
        }
    }

    fun isQwen3KleinTextEncoder(entries: Map<String, SafetensorEntry>, clipType: String): Boolean {
        if (clipType.equals("flux2", ignoreCase = true) || clipType.equals("klein", ignoreCase = true)) return true
        val has36Layers = entries.keys.any { it.contains("layers.35.self_attn.q_proj.weight") }
        val hasLinearAttn = entries.keys.any { it.contains("linear_attn.A_log") }
        val hasVisual = entries.keys.any { it.startsWith("model.visual.") || it.startsWith("visual.") }
        val hiddenDim = entries["model.norm.weight"]?.shape?.getOrNull(0)
            ?: entries["norm.weight"]?.shape?.getOrNull(0)
        // Pure Qwen3-8B (hidden=4096, 36 layers, no visual tower, no linear_attn) is Flux 2 Klein 9B's encoder
        return has36Layers && !hasLinearAttn && !hasVisual && hiddenDim == 4096L
    }

    fun loadFlux2Model(file: File): Flux2KleinModel {
        logger.info("Loading Flux 2 / Klein diffusion model: {}", file.name)
        SafetensorsFile(file).use { st ->
            val keyPrefix = if ("model.diffusion_model.double_stream_modulation_img.lin.weight" in st.entries) {
                "model.diffusion_model."
            } else ""

            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyRename = { k -> k.removePrefix(keyPrefix) },
                floatTargetDtype = DType.BFLOAT16,
            )

            val imgInShape = weights.logicalShape("img_in.weight") ?: weights["img_in.weight"].shape
            val hiddenSize = imgInShape[0].toInt()
            val inChannels = imgInShape[1].toInt()
            val outChannels = (weights.logicalShape("final_layer.linear.weight") ?: weights["final_layer.linear.weight"].shape)[0].toInt()
            val headDim = (weights.opt("double_blocks.0.img_attn.norm.query_norm.scale")
                ?: weights.opt("double_blocks.0.img_attn.norm.query_norm.weight"))?.size(0)?.toInt() ?: 128
            val numHeads = hiddenSize / headDim

            val depth = weights.keys
                .filter { it.startsWith("double_blocks.") }
                .mapNotNull { it.removePrefix("double_blocks.").substringBefore('.').toIntOrNull() }
                .maxOrNull()?.plus(1) ?: 8
            val depthSingle = weights.keys
                .filter { it.startsWith("single_blocks.") }
                .mapNotNull { it.removePrefix("single_blocks.").substringBefore('.').toIntOrNull() }
                .maxOrNull()?.plus(1) ?: 24

            val mlpOutDim = (weights.logicalShape("double_blocks.0.img_mlp.0.weight")
                ?: weights["double_blocks.0.img_mlp.0.weight"].shape)[0].toInt()
            // With SwiGLU (mlp_silu_act=true), img_mlp.0 outputs 2 * mlpRatio * hiddenSize
            val mlpRatio = (mlpOutDim / 2).toFloat() / hiddenSize.toFloat()
            val guidanceEmbed = weights.contains("guidance_in.in_layer.weight")

            logger.info(
                "Detected Flux 2 Klein '{}': double={}, single={}, hidden={}, heads={}, inCh={}, mlpRatio={}, guidance={}, quantized={} ({} MB)",
                file.name, depth, depthSingle, hiddenSize, numHeads, inChannels, mlpRatio, guidanceEmbed,
                weights.isQuantized, weights.estimatedVramBytes / (1024 * 1024),
            )

            return Flux2KleinModel(
                weights = weights,
                hiddenSize = hiddenSize,
                numHeads = numHeads,
                depth = depth,
                depthSingleBlocks = depthSingle,
                mlpRatio = mlpRatio,
                inChannels = inChannels,
                outChannels = outChannels,
                patchSize = 1,
                axesDim = intArrayOf(32, 32, 32, 32),
                theta = 2000.0,
                txtIdsDims = intArrayOf(3),
                globalModulation = true,
                mlpSiluAct = true,
                guidanceEmbed = guidanceEmbed,
                refIndexScale = 10.0f,
                modelSampling = ModelSamplingDiscreteFlow(shift = 2.02f, multiplier = 1.0f),
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Flux 2 Klein${if (weights.isQuantized) " Quant" else ""})",
            )
        }
    }

    fun loadQwen3KleinTextEncoder(file: File): Qwen3KleinTextEncoder {
        logger.info("Loading Flux 2 Klein Qwen3 text encoder: {}", file.name)
        SafetensorsFile(file).use { st ->
            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyFilter = { k -> !k.startsWith("lm_head.") && !k.startsWith("model.visual.") && !k.startsWith("visual.") },
                keyRename = { k ->
                    when {
                        k.startsWith("model.language_model.") -> "model." + k.removePrefix("model.language_model.")
                        k.startsWith("model.") -> k
                        else -> "model.$k"
                    }
                },
                floatTargetDtype = DType.BFLOAT16,
            )

            val numLayers = weights.keys
                .filter { it.startsWith("model.layers.") }
                .mapNotNull { it.removePrefix("model.layers.").substringBefore('.').toIntOrNull() }
                .maxOrNull()?.plus(1) ?: 36
            val hiddenSize = weights.opt("model.norm.weight")?.size(0)?.toInt() ?: 4096
            val headDim = weights.opt("model.layers.0.self_attn.q_norm.weight")?.size(0)?.toInt() ?: 128
            val numHeads = (weights.logicalShape("model.layers.0.self_attn.q_proj.weight")?.getOrNull(0)?.toInt() ?: 4096) / headDim
            val numKvHeads = (weights.logicalShape("model.layers.0.self_attn.k_proj.weight")?.getOrNull(0)?.toInt() ?: 1024) / headDim

            logger.info(
                "Loaded Flux 2 Klein Qwen3 '{}': layers={}, hidden={}, heads={}/{}, quantized={} ({} MB)",
                file.name, numLayers, hiddenSize, numHeads, numKvHeads,
                weights.isQuantized, weights.estimatedVramBytes / (1024 * 1024),
            )

            return Qwen3KleinTextEncoder(
                weights = weights,
                numLayers = numLayers,
                hiddenSize = hiddenSize,
                numHeads = numHeads,
                numKvHeads = numKvHeads,
                headDim = headDim,
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Flux 2 Klein Qwen3${if (weights.isQuantized) " Quant" else ""})",
            )
        }
    }
}
