package ai.komfyui.models.sdxl

import ai.komfyui.models.samplers.*
import ai.komfyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File

data class LoadedCheckpoint(
    val model: DiffusionModel,
    val clip: TextEncoderModel,
    val vae: VaeModel,
)

object SdxlLoader {
    private val logger = LoggerFactory.getLogger(SdxlLoader::class.java)

    /**
     * Loads a single-file SDXL `.safetensors` checkpoint (auto-detecting `v_pred` + `ztsnr` and FP16/BF16).
     * Weights stay on CPU mmap-backed until [VramCoordinator] stages each component on GPU!
     */
    fun loadCheckpoint(file: File): LoadedCheckpoint {
        logger.info("Loading SDXL checkpoint: {}", file.name)
        SafetensorsFile(file).use { st ->
            val isVPred = "v_pred" in st.keys
            val isZsnr = "ztsnr" in st.keys
            val sampleUnetDtype = st.entries["model.diffusion_model.input_blocks.0.0.weight"]?.dtype ?: DType.FLOAT16
            val computeDtype = if (sampleUnetDtype == DType.BFLOAT16) DType.BFLOAT16 else DType.FLOAT16

            logger.info("Detected SDXL checkpoint '{}': v_pred={}, zsnr={}, dtype={}", file.name, isVPred, isZsnr, computeDtype)

            val unetStore = WeightStore.loadFromSafetensors(st, "${file.name}:UNet", keyFilter = { it.startsWith("model.diffusion_model.") })
            val clipLStore = WeightStore.loadFromSafetensors(st, "${file.name}:CLIP-L", keyFilter = { it.startsWith("conditioner.embedders.0.") })
            val clipGStore = WeightStore.loadFromSafetensors(st, "${file.name}:CLIP-G", keyFilter = { it.startsWith("conditioner.embedders.1.") })
            val vaeStore = WeightStore.loadFromSafetensors(st, "${file.name}:VAE", keyFilter = { it.startsWith("first_stage_model.") })

            val sampling = ModelSamplingDiscrete(
                predictionType = if (isVPred) PredictionType.V_PREDICTION else PredictionType.EPS,
                zsnr = isZsnr,
            )

            val unet = SdxlUnet(
                weights = unetStore,
                modelSampling = sampling,
                computeDtype = computeDtype,
                name = "${file.name} (SDXL${if (isVPred) " v-pred" else ""})",
            )
            val clip = SdxlClipEncoder(
                clipLWeights = clipLStore,
                clipGWeights = clipGStore,
                computeDtype = computeDtype,
                name = "${file.name} Dual-CLIP",
            )
            val vae = SdxlVae(
                weights = vaeStore,
                prefix = "first_stage_model.",
                computeDtype = DType.BFLOAT16,
                name = "${file.name} VAE",
            )
            return LoadedCheckpoint(unet, clip, vae)
        }
    }

    /** Loads a standalone SDXL VAE `.safetensors` file (e.g. `sdxlVAE_sdxlVAE.safetensors`). */
    fun loadStandaloneVae(file: File): SdxlVae {
        logger.info("Loading standalone SDXL VAE: {}", file.name)
        SafetensorsFile(file).use { st ->
            val hasPrefix = st.keys.any { it.startsWith("first_stage_model.") }
            val vaeStore = WeightStore.loadFromSafetensors(st, file.name)
            return SdxlVae(
                weights = vaeStore,
                prefix = if (hasPrefix) "first_stage_model." else "",
                computeDtype = DType.BFLOAT16,
                name = file.name,
            )
        }
    }

    /**
     * Applies a Kohya/Diffusers `.safetensors` LoRA to an SDXL UNet & Dual-CLIP without mutating the base weights.
     */
    fun applyLora(
        model: DiffusionModel,
        clip: TextEncoderModel?,
        loraFile: File,
        strengthModel: Float,
        strengthClip: Float,
    ): Pair<DiffusionModel, TextEncoderModel?> {
        if (model !is SdxlUnet) return model to clip
        val newUnetWeights = model.weights.shallowCloneForLora()
        val newClipL = (clip as? SdxlClipEncoder)?.clipLWeights?.shallowCloneForLora()
        val newClipG = (clip as? SdxlClipEncoder)?.clipGWeights?.shallowCloneForLora()

        // Build normalized Kohya-style lookup tables (dots -> underscores)
        val unetLookup = newUnetWeights.keys
            .filter { it.endsWith(".weight") }
            .associateBy { it.removePrefix("model.diffusion_model.").removeSuffix(".weight").replace('.', '_') }
        val clipLLookup = newClipL?.keys
            ?.filter { it.endsWith(".weight") }
            ?.associateBy { it.removePrefix("conditioner.embedders.0.transformer.").removeSuffix(".weight").replace('.', '_') }
            ?: emptyMap()
        val clipGLookup = newClipG?.keys
            ?.filter { it.endsWith(".weight") }
            ?.associateBy { it.removePrefix("conditioner.embedders.1.model.").removeSuffix(".weight").replace('.', '_') }
            ?: emptyMap()

        SafetensorsFile(loraFile).use { st ->
            val downKeys = st.keys.filter { it.endsWith(".lora_down.weight") }
            var appliedUnet = 0
            var appliedClip = 0
            for (downKey in downKeys) {
                val base = downKey.removeSuffix(".lora_down.weight")
                val upKey = "$base.lora_up.weight"
                if (upKey !in st.keys) continue
                val alphaKey = "$base.alpha"

                val resolved: Triple<WeightStore, String, Float>? = when {
                    base.startsWith("lora_unet_") -> {
                        val k = unetLookup[base.removePrefix("lora_unet_")]
                        if (k != null) Triple(newUnetWeights, k, strengthModel) else null
                    }
                    base.startsWith("lora_te1_") && newClipL != null -> {
                        val k = clipLLookup[base.removePrefix("lora_te1_")]
                        if (k != null) Triple(newClipL, k, strengthClip) else null
                    }
                    base.startsWith("lora_te2_") && newClipG != null -> {
                        val k = clipGLookup[base.removePrefix("lora_te2_")]
                        if (k != null) Triple(newClipG, k, strengthClip) else null
                    }
                    else -> null
                }
                val (store, targetKey, strength) = resolved ?: continue
                if (strength == 0f) continue

                tensorScope {
                    val down = st.loadTensor(downKey, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = true)
                    val up = st.loadTensor(upKey, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = true)
                    val rank = down.size(0).toDouble()
                    val alpha = if (alphaKey in st.keys) {
                        st.loadTensor(alphaKey, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = true).itemDouble()
                    } else rank
                    val scale = (alpha / rank).toFloat() * strength

                    val delta = if (up.ndim == 2 && down.ndim == 2) {
                        up.matmul(down)
                    } else if (up.ndim == 4 && down.ndim == 4) {
                        val outCh = up.size(0); val r = up.size(1)
                        val inCh = down.size(1); val kh = down.size(2); val kw = down.size(3)
                        up.reshape(outCh, r).matmul(down.reshape(r, inCh * kh * kw)).reshape(outCh, inCh, kh, kw)
                    } else return@tensorScope

                    store.applyLoraDelta(targetKey, delta, scale)
                    if (store === newUnetWeights) appliedUnet++ else appliedClip++
                }
            }
            logger.info("Applied LoRA '{}': {} UNet keys, {} CLIP keys", loraFile.name, appliedUnet, appliedClip)
        }

        val patchedModel = SdxlUnet(newUnetWeights, model.modelSampling, model.computeDtype, "${model.name}+${loraFile.name}")
        val patchedClip = if (clip is SdxlClipEncoder && newClipL != null && newClipG != null) {
            SdxlClipEncoder(newClipL, newClipG, clip.tokenizer, clip.computeDtype, "${clip.name}+${loraFile.name}")
        } else clip
        return patchedModel to patchedClip
    }
}
