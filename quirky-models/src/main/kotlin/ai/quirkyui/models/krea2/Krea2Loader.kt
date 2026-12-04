package ai.quirkyui.models.krea2

import ai.quirkyui.models.samplers.ModelSamplingFlux
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.DType
import ai.quirkyui.torch.SafetensorEntry
import ai.quirkyui.torch.SafetensorsFile
import org.slf4j.LoggerFactory
import java.io.File

/**
 * Loaders for Krea 2 (K2) SingleStreamDiT diffusion models and Qwen3-VL-4B 12-layer text encoders.
 */
object Krea2Loader {
    private val logger = LoggerFactory.getLogger(Krea2Loader::class.java)

    fun isKrea2Diffusion(entries: Map<String, SafetensorEntry>): Boolean =
        "txtfusion.projector.weight" in entries || "model.diffusion_model.txtfusion.projector.weight" in entries

    fun isQwen3VL4B(entries: Map<String, SafetensorEntry>, clipType: String): Boolean {
        if (clipType.equals("krea2", ignoreCase = true)) return true
        val has36Layers = entries.keys.any { it.contains("layers.35.self_attn.q_proj.weight") }
        val hasLinearAttn = entries.keys.any { it.contains("linear_attn.A_log") }
        val hiddenDim = entries["model.language_model.norm.weight"]?.shape?.getOrNull(0)
            ?: entries["model.norm.weight"]?.shape?.getOrNull(0)
        return has36Layers && !hasLinearAttn && hiddenDim == 2560L
    }

    fun loadKrea2Model(file: File): Krea2Model {
        logger.info("Loading Krea 2 diffusion model: {}", file.name)
        SafetensorsFile(file).use { st ->
            val keyPrefix = if ("model.diffusion_model.txtfusion.projector.weight" in st.entries) {
                "model.diffusion_model."
            } else ""

            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyFilter = { k ->
                    val stripped = k.removePrefix(keyPrefix)
                    // Skip unused training artifacts if present (e.g. last.down / last.up)
                    stripped != "last.down.weight" && stripped != "last.up.weight"
                },
                keyRename = { k -> k.removePrefix(keyPrefix) },
                floatTargetDtype = DType.BFLOAT16,
            )

            val headDim = 128
            val firstShape = weights["first.weight"].shape
            val features = firstShape[0].toInt()
            val patch = 2
            val channels = firstShape[1].toInt() / (patch * patch)
            val layers = weights.keys
                .filter { it.startsWith("blocks.") }
                .mapNotNull { it.removePrefix("blocks.").substringBefore('.').toIntOrNull() }
                .maxOrNull()?.plus(1) ?: 28
            val heads = weights["blocks.0.attn.wq.weight"].size(0).toInt() / headDim
            val kvheads = weights["blocks.0.attn.wk.weight"].size(0).toInt() / headDim
            val txtlayers = weights["txtfusion.projector.weight"].size(1).toInt()
            val txtdim = weights["txtfusion.layerwise_blocks.0.prenorm.scale"].size(0).toInt()
            val txtheads = weights["txtfusion.layerwise_blocks.0.attn.wq.weight"].size(0).toInt() / headDim
            val txtkvheads = weights["txtfusion.layerwise_blocks.0.attn.wk.weight"].size(0).toInt() / headDim
            val tdim = weights["tmlp.0.weight"].size(1).toInt()

            logger.info(
                "Detected Krea 2 '{}': layers={}, features={}, heads={}/{}, txtlayers={}, txtdim={}, quantized={} ({} MB)",
                file.name, layers, features, heads, kvheads, txtlayers, txtdim, weights.isQuantized,
                weights.estimatedVramBytes / (1024 * 1024),
            )

            return Krea2Model(
                weights = weights,
                features = features,
                tdim = tdim,
                txtdim = txtdim,
                heads = heads,
                kvheads = kvheads,
                layers = layers,
                patch = patch,
                channels = channels,
                txtlayers = txtlayers,
                txtheads = txtheads,
                txtkvheads = txtkvheads,
                modelSampling = ModelSamplingFlux(shift = 1.15f),
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Krea 2${if (weights.isQuantized) " INT8-ConvRot" else ""})",
            )
        }
    }

    fun loadQwen3VL4BTextEncoder(file: File): Qwen3VLKrea2TextEncoder {
        logger.info("Loading Krea 2 Qwen3-VL-4B text encoder: {}", file.name)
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

            val layerIndices = weights.keys
                .filter { it.startsWith("model.layers.") }
                .mapNotNull { it.removePrefix("model.layers.").substringBefore('.').toIntOrNull() }
            val numLayers = (layerIndices.maxOrNull() ?: 35) + 1
            val hiddenSize = weights.opt("model.norm.weight")?.size(0)?.toInt() ?: 2560
            val numHeads = (weights.opt("model.layers.0.self_attn.q_proj.weight")?.size(0)?.toInt() ?: 4096) / 128
            val numKvHeads = (weights.opt("model.layers.0.self_attn.k_proj.weight")?.size(0)?.toInt() ?: 1024) / 128

            logger.info(
                "Loaded Qwen3-VL-4B text encoder '{}': layers={}, hidden={}, heads={}/{}, quantized={} ({} MB)",
                file.name, numLayers, hiddenSize, numHeads, numKvHeads, weights.isQuantized,
                weights.estimatedVramBytes / (1024 * 1024),
            )

            return Qwen3VLKrea2TextEncoder(
                weights = weights,
                numLayers = numLayers,
                hiddenSize = hiddenSize,
                numHeads = numHeads,
                numKvHeads = numKvHeads,
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Qwen3-VL-4B${if (weights.isQuantized) " INT8" else ""})",
            )
        }
    }
}
