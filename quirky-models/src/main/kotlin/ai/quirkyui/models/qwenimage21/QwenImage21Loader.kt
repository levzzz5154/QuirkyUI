package ai.quirkyui.models.qwenimage21

import ai.quirkyui.models.samplers.ModelSamplingDiscreteFlow
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.DType
import ai.quirkyui.torch.SafetensorEntry
import ai.quirkyui.torch.SafetensorsFile
import org.slf4j.LoggerFactory
import java.io.File

/**
 * Loaders for Qwen-Image 2.1 DiT diffusion models, Qwen-Image 2.1 64-ch VAE,
 * and Qwen3-VL-8B text encoders.
 */
object QwenImage21Loader {
    private val logger = LoggerFactory.getLogger(QwenImage21Loader::class.java)

    fun isQwenImage21Diffusion(entries: Map<String, SafetensorEntry>): Boolean {
        val prefixes = listOf("", "model.diffusion_model.")
        return prefixes.any { p ->
            "${p}txt_in.text_norm.weight" in entries &&
                "${p}modulation.1.weight" in entries &&
                "${p}transformer_blocks.0.attn.norm_q.weight" in entries &&
                "${p}img_in.weight" in entries &&
                "${p}proj_out.weight" in entries
        }
    }

    fun isQwenImage21Vae(entries: Map<String, SafetensorEntry>): Boolean {
        val hasWan22 = "decoder.middle.0.residual.0.gamma" in entries &&
            "decoder.upsamples.0.upsamples.0.residual.2.weight" in entries
        if (!hasWan22) return false
        val head = entries["decoder.head.2.weight"] ?: return false
        return head.shape.size == 5 && head.shape[2] == 1L
    }

    fun isQwen3VL8BTextEncoder(entries: Map<String, SafetensorEntry>, clipType: String): Boolean {
        if (clipType.equals("qwen_image21", ignoreCase = true) || clipType.equals("qwen_image_2.1", ignoreCase = true)) {
            return true
        }
        val has36Layers = entries.keys.any { it.contains("layers.35.self_attn.q_proj.weight") }
        val hasLinearAttn = entries.keys.any { it.contains("linear_attn.A_log") }
        val hasVisual = entries.keys.any { it.startsWith("model.visual.") || it.startsWith("visual.") }
        val hiddenDim = entries["model.language_model.norm.weight"]?.shape?.getOrNull(0)
            ?: entries["model.norm.weight"]?.shape?.getOrNull(0)
        return has36Layers && !hasLinearAttn && hasVisual && hiddenDim == 4096L
    }

    fun loadQwenImage21Model(file: File): QwenImage21Model {
        logger.info("Loading Qwen-Image 2.1 diffusion model: {}", file.name)
        SafetensorsFile(file).use { st ->
            val keyPrefix = if ("model.diffusion_model.txt_in.text_norm.weight" in st.entries) {
                "model.diffusion_model."
            } else ""

            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyRename = { k -> k.removePrefix(keyPrefix) },
                floatTargetDtype = DType.BFLOAT16,
            )

            val headDim = weights["transformer_blocks.0.attn.norm_q.weight"].size(0).toInt()
            val imgInShape = weights.logicalShape("img_in.weight") ?: weights["img_in.weight"].shape
            val innerDim = imgInShape[0].toInt()
            val inChannels = imgInShape[1].toInt()
            val outChannels = (weights.logicalShape("proj_out.weight") ?: weights["proj_out.weight"].shape)[0].toInt()
            val numLayers = weights.keys
                .filter { it.startsWith("transformer_blocks.") }
                .mapNotNull { it.removePrefix("transformer_blocks.").substringBefore('.').toIntOrNull() }
                .maxOrNull()?.plus(1) ?: 32
            val numHeads = innerDim / headDim
            val contextInDim = weights["txt_in.text_norm.weight"].size(0).toInt()
            val fusedMlp = weights.contains("transformer_blocks.0.img_mlp.gate_up.weight")
            val mlpRatio = if (fusedMlp) {
                ((weights.logicalShape("transformer_blocks.0.img_mlp.gate_up.weight")
                    ?: weights["transformer_blocks.0.img_mlp.gate_up.weight"].shape)[0].toInt() / 2) / innerDim
            } else {
                ((weights.logicalShape("transformer_blocks.0.img_mlp.proj.weight")
                    ?: weights["transformer_blocks.0.img_mlp.proj.weight"].shape)[0].toInt()) / innerDim
            }

            logger.info(
                "Detected Qwen-Image 2.1 '{}': layers={}, inner={}, heads={}, inCh={}, mlpRatio={}, fusedMlp={}, quantized={} ({} MB)",
                file.name, numLayers, innerDim, numHeads, inChannels, mlpRatio, fusedMlp,
                weights.isQuantized, weights.estimatedVramBytes / (1024 * 1024),
            )

            return QwenImage21Model(
                weights = weights,
                inChannels = inChannels,
                outChannels = outChannels,
                numLayers = numLayers,
                attentionHeadDim = headDim,
                numAttentionHeads = numHeads,
                contextInDim = contextInDim,
                mlpRatio = mlpRatio,
                fusedMlp = fusedMlp,
                modelSampling = ModelSamplingDiscreteFlow(shift = 0.69f, multiplier = 1.0f),
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Qwen-Image 2.1${if (weights.isQuantized) " INT8-ConvRot" else ""})",
            )
        }
    }

    fun loadQwenImage21Vae(file: File): QwenImage21Vae {
        logger.info("Loading Qwen-Image 2.1 VAE: {}", file.name)
        SafetensorsFile(file).use { st ->
            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                floatTargetDtype = DType.BFLOAT16,
            )
            val encDim = weights["encoder.conv1.weight"].size(0).toInt()
            val decDim = weights["decoder.head.0.gamma"].size(0).toInt()
            val imageChannels = weights["decoder.head.2.weight"].size(0).toInt()
            logger.info(
                "Loaded Qwen-Image 2.1 VAE '{}': encDim={}, decDim={}, imageChannels={} ({} MB)",
                file.name, encDim, decDim, imageChannels, weights.estimatedVramBytes / (1024 * 1024),
            )
            return QwenImage21Vae(
                weights = weights,
                encDim = encDim,
                decDim = decDim,
                imageChannels = imageChannels,
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Qwen-Image 2.1 VAE)",
            )
        }
    }

    fun loadQwen3VL8BTextEncoder(file: File): QwenImage21TextEncoder {
        logger.info("Loading Qwen-Image 2.1 Qwen3-VL-8B text encoder: {}", file.name)
        SafetensorsFile(file).use { st ->
            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyFilter = { k ->
                    !k.startsWith("model.visual.") && !k.startsWith("visual.") && !k.startsWith("lm_head.")
                },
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
                "Loaded Qwen-Image 2.1 Qwen3-VL-8B '{}': layers={}, hidden={}, heads={}/{}, quantized={} ({} MB)",
                file.name, numLayers, hiddenSize, numHeads, numKvHeads,
                weights.isQuantized, weights.estimatedVramBytes / (1024 * 1024),
            )

            return QwenImage21TextEncoder(
                weights = weights,
                numLayers = numLayers,
                hiddenSize = hiddenSize,
                numHeads = numHeads,
                numKvHeads = numKvHeads,
                headDim = headDim,
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Qwen3-VL-8B${if (weights.isQuantized) " INT8" else ""})",
            )
        }
    }
}
