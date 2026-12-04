package ai.quirkyui.models.anima

import ai.quirkyui.models.samplers.*
import ai.quirkyui.models.sdxl.SdxlLoader
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File

object AnimaLoader {
    private val logger = LoggerFactory.getLogger(AnimaLoader::class.java)

    fun loadDiffusionModel(file: File, weightDtype: String = "default"): AnimaModel {
        logger.info("Loading Anima diffusion model: {}", file.name)
        SafetensorsFile(file).use { st ->
            val prefix = when {
                st.keys.any { it.startsWith("net.blocks.") } -> "net."
                st.keys.any { it.startsWith("model.diffusion_model.blocks.") } -> "model.diffusion_model."
                else -> ""
            }
            val blockIndices = st.keys
                .filter { it.startsWith("${prefix}blocks.") }
                .mapNotNull { it.removePrefix("${prefix}blocks.").substringBefore('.').toIntOrNull() }
            val numBlocks = (blockIndices.maxOrNull() ?: 27) + 1
            val xEmbShape = st.entries["${prefix}x_embedder.proj.1.weight"]?.shape
            val modelChannels = xEmbShape?.getOrNull(0)?.toInt() ?: 2048
            val numHeads = if (modelChannels == 5120) 40 else 16

            val targetDtype = when (weightDtype.lowercase()) {
                "fp16", "float16" -> DType.FLOAT16
                "fp32", "float32" -> DType.FLOAT32
                else -> DType.BFLOAT16
            }

            logger.info("Detected Anima DiT '{}': prefix='{}', blocks={}, channels={}, heads={}, dtype={}",
                file.name, prefix, numBlocks, modelChannels, numHeads, targetDtype)

            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                floatTargetDtype = targetDtype,
            )
            return AnimaModel(
                weights = weights,
                prefix = prefix,
                numBlocks = numBlocks,
                modelChannels = modelChannels,
                numHeads = numHeads,
                modelSampling = ModelSamplingDiscreteFlow(shift = 3.0f, multiplier = 1.0f),
                computeDtype = targetDtype,
                name = "${file.name} (Anima${if (weights.isQuantized) " INT8-ConvRot" else ""})",
            )
        }
    }

    fun loadQwen3TextEncoder(file: File): Qwen3AnimaTextEncoder {
        logger.info("Loading Qwen3-0.6B text encoder for Anima: {}", file.name)
        SafetensorsFile(file).use { st ->
            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyRename = { k ->
                    when {
                        k.startsWith("model.") -> k
                        k.startsWith("transformer.model.") -> k.removePrefix("transformer.")
                        else -> "model.$k"
                    }
                },
                floatTargetDtype = DType.BFLOAT16,
            )
            return Qwen3AnimaTextEncoder(
                weights = weights,
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Anima Qwen3)",
            )
        }
    }

    fun loadVaeAuto(file: File): VaeModel {
        val (_, entries) = SafetensorsFile.inspectKeys(file)
        return if ("decoder.middle.0.residual.0.gamma" in entries) {
            logger.info("Loading Wan 2.1 VAE: {}", file.name)
            SafetensorsFile(file).use { st ->
                val weights = WeightStore.loadFromSafetensors(st, file.name, floatTargetDtype = DType.BFLOAT16)
                Wan21Vae(weights, DType.BFLOAT16, file.name)
            }
        } else {
            SdxlLoader.loadStandaloneVae(file)
        }
    }
}
