package ai.quirkyui.models.moss

import ai.quirkyui.models.anima.AnimaLoader
import ai.quirkyui.models.anima.AnimaModel
import ai.quirkyui.models.flux2.Flux2Loader
import ai.quirkyui.models.krea2.Krea2Loader
import ai.quirkyui.models.krea2.Krea2Model
import ai.quirkyui.models.krea2.Qwen3VLKrea2TextEncoder
import ai.quirkyui.models.pid.PidLoader
import ai.quirkyui.models.qwenimage21.QwenImage21Loader
import ai.quirkyui.models.samplers.*
import ai.quirkyui.models.sdxl.SdxlLoader
import ai.quirkyui.models.sdxl.SdxlUnet
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File

/**
 * Unified auto-detecting model loaders for Krea 2, MOSS-Image, Anima (BF16 + INT8-ConvRot),
 * Qwen3-VL-4B, Qwen3.5-9B, Qwen3-0.6B, Flux2 VAE, Wan2.1 VAE, and SDXL VAE!
 */
object MossLoader {
    private val logger = LoggerFactory.getLogger(MossLoader::class.java)

    fun loadDiffusionModelAuto(file: File, weightDtype: String = "default"): DiffusionModel {
        val loaded = if (GgufFile.isGgufFile(file)) {
            loadDiffusionModelFromGguf(file)
        } else {
            val (_, entries) = SafetensorsFile.inspectKeys(file)
            ModelLoaderRegistry.tryLoadDiffusion(file, entries, weightDtype) ?: when {
                Flux2Loader.isFlux2Diffusion(entries) -> Flux2Loader.loadFlux2Model(file)
                QwenImage21Loader.isQwenImage21Diffusion(entries) -> QwenImage21Loader.loadQwenImage21Model(file)
                PidLoader.isPidDiffusion(entries) -> PidLoader.loadPidModel(file)
                Krea2Loader.isKrea2Diffusion(entries) -> Krea2Loader.loadKrea2Model(file)
                "shared_block_modulation.weight" in entries && "layers.0.proj.ffn_up_gate.weight" in entries -> loadMossImage(file)
                else -> AnimaLoader.loadDiffusionModel(file, weightDtype)
            }
        }
        val fp8Target = when (weightDtype.trim().lowercase()) {
            "fp8_e4m3fn", "fp8_e4m3fn_fast" -> DType.FLOAT8_E4M3FN
            "fp8_e5m2" -> DType.FLOAT8_E5M2
            else -> null
        }
        if (fp8Target != null) {
            loaded.weightStore?.let { WeightStore.quantizeLinearsToFp8InPlace(it, fp8Target) }
        }
        return loaded
    }

    private fun loadDiffusionModelFromGguf(file: File): DiffusionModel {
        logger.info("Loading GGUF diffusion model: {}", file.name)
        GgufFile(file).use { gguf ->
            val keys = gguf.keys
            val ws = WeightStore.loadFromGguf(gguf, file.name, floatTargetDtype = DType.BFLOAT16)
            return when {
                "shared_block_modulation.weight" in keys && "layers.0.proj.ffn_up_gate.weight" in keys -> {
                    val layerIndices = keys.filter { it.startsWith("layers.") }
                        .mapNotNull { it.removePrefix("layers.").substringBefore('.').toIntOrNull() }
                    val numLayers = (layerIndices.maxOrNull() ?: 41) + 1
                    val dim = ws.logicalShape("video_embedder.weight")?.getOrNull(0)?.toInt() ?: 3072
                    val latentCh = ws.logicalShape("video_embedder.weight")?.getOrNull(1)?.toInt() ?: 128
                    val ffnDim = ws.logicalShape("layers.0.proj.ffn_down.weight")?.getOrNull(1)?.toInt() ?: 8192
                    MossImageModel(
                        weights = ws, dim = dim, ffnDim = ffnDim, numHeads = dim / 128,
                        numLayers = numLayers, latentChannels = latentCh,
                        fusedQkv = "layers.0.proj.qkv.weight" in keys,
                        modelSampling = ModelSamplingDiscreteFlow(shift = 5.0f, multiplier = 1.0f),
                        computeDtype = DType.BFLOAT16, name = "${file.name} (MOSS-Image GGUF)",
                    )
                }
                else -> AnimaModel(
                    weights = ws,
                    modelSampling = ModelSamplingDiscreteFlow(shift = 3.0f, multiplier = 1.0f),
                    computeDtype = DType.BFLOAT16,
                    name = "${file.name} (GGUF)",
                )
            }
        }
    }

    fun loadMossImage(file: File): MossImageModel {
        logger.info("Loading MOSS-Image diffusion model: {}", file.name)
        SafetensorsFile(file).use { st ->
            val layerIndices = st.keys
                .filter { it.startsWith("layers.") }
                .mapNotNull { it.removePrefix("layers.").substringBefore('.').toIntOrNull() }
            val numLayers = (layerIndices.maxOrNull() ?: 41) + 1
            val fusedQkv = "layers.0.proj.qkv.weight" in st.keys
            val dim = st.entries["video_embedder.weight"]?.shape?.getOrNull(0)?.toInt() ?: 3072
            val latentCh = st.entries["video_embedder.weight"]?.shape?.getOrNull(1)?.toInt() ?: 128
            val ffnDim = (st.entries["layers.0.proj.ffn_down.weight"]?.shape?.getOrNull(1)?.toInt()) ?: 8192
            val numHeads = dim / 128

            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyFilter = { it != "rope.bands" },
                floatTargetDtype = DType.BFLOAT16,
            )

            logger.info(
                "Detected MOSS-Image '{}': layers={}, dim={}, ffn={}, heads={}, fusedQkv={}, quantized={} ({} MB)",
                file.name, numLayers, dim, ffnDim, numHeads, fusedQkv, weights.isQuantized,
                weights.estimatedVramBytes / (1024 * 1024),
            )

            return MossImageModel(
                weights = weights,
                dim = dim,
                ffnDim = ffnDim,
                numHeads = numHeads,
                numLayers = numLayers,
                latentChannels = latentCh,
                fusedQkv = fusedQkv,
                modelSampling = ModelSamplingDiscreteFlow(shift = 5.0f, multiplier = 1.0f),
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (MOSS-Image${if (weights.isQuantized) " INT8-ConvRot" else ""})",
            )
        }
    }

    fun loadTextEncoderAuto(file: File, clipType: String = "auto"): TextEncoderModel {
        if (GgufFile.isGgufFile(file)) {
            logger.info("Loading GGUF text encoder: {}", file.name)
            GgufFile(file).use { gguf ->
                val isQwen35 = clipType.equals("moss_image", ignoreCase = true) ||
                    gguf.keys.any { it.contains("linear_attn.A_log") }
                val isLlamaCppNaming = "token_embd.weight" in gguf.keys || gguf.keys.any { it.startsWith("blk.") }
                val ws = WeightStore.loadFromGguf(
                    gguf = gguf,
                    name = file.name,
                    keyFilter = { k ->
                        !k.startsWith("model.visual.") && !k.startsWith("mtp.") &&
                            !k.startsWith("lm_head.") && k != "output.weight"
                    },
                    keyRename = { k ->
                        if (isLlamaCppNaming) mapLlamaCppGgufKey(k)
                        else when {
                            k.startsWith("model.language_model.") -> "model." + k.removePrefix("model.language_model.")
                            k.startsWith("model.") -> k
                            else -> "model.$k"
                        }
                    },
                    floatTargetDtype = DType.BFLOAT16,
                )
                return if (isQwen35) {
                    val layerIndices = ws.keys.filter { it.startsWith("model.layers.") }
                        .mapNotNull { it.removePrefix("model.layers.").substringBefore('.').toIntOrNull() }
                    val numLayers = (layerIndices.maxOrNull() ?: 31) + 1
                    val hiddenSize = ws.opt("model.norm.weight")?.size(0)?.toInt() ?: 4096
                    Qwen35MossTextEncoder(ws, numLayers = numLayers, hiddenSize = hiddenSize, computeDtype = DType.BFLOAT16, name = "${file.name} (Qwen3.5 GGUF)")
                } else {
                    ai.quirkyui.models.anima.Qwen3AnimaTextEncoder(ws, computeDtype = DType.BFLOAT16, name = "${file.name} (Qwen3 GGUF)")
                }
            }
        }
        val (_, entries) = SafetensorsFile.inspectKeys(file)
        ModelLoaderRegistry.tryLoadTextEncoder(file, entries, clipType)?.let { return it }
        val isQwen35 = clipType.equals("moss_image", ignoreCase = true) ||
            entries.keys.any { it.contains("linear_attn.A_log") }
        return when {
            isQwen35 -> loadQwen35TextEncoder(file)
            QwenImage21Loader.isQwen3VL8BTextEncoder(entries, clipType) -> QwenImage21Loader.loadQwen3VL8BTextEncoder(file)
            Flux2Loader.isQwen3KleinTextEncoder(entries, clipType) -> Flux2Loader.loadQwen3KleinTextEncoder(file)
            Krea2Loader.isQwen3VL4B(entries, clipType) -> Krea2Loader.loadQwen3VL4BTextEncoder(file)
            else -> AnimaLoader.loadQwen3TextEncoder(file)
        }
    }

    private fun mapLlamaCppGgufKey(k: String): String {
        if (k == "token_embd.weight") return "model.embed_tokens.weight"
        if (k == "output_norm.weight") return "model.norm.weight"
        val m = Regex("""^blk\.(\d+)\.(.+)$""").matchEntire(k) ?: return if (k.startsWith("model.")) k else "model.$k"
        val i = m.groupValues[1]
        val rest = m.groupValues[2]
        val mapped = when (rest) {
            "attn_q.weight" -> "self_attn.q_proj.weight"
            "attn_q.bias" -> "self_attn.q_proj.bias"
            "attn_k.weight" -> "self_attn.k_proj.weight"
            "attn_k.bias" -> "self_attn.k_proj.bias"
            "attn_v.weight" -> "self_attn.v_proj.weight"
            "attn_v.bias" -> "self_attn.v_proj.bias"
            "attn_output.weight" -> "self_attn.o_proj.weight"
            "attn_output.bias" -> "self_attn.o_proj.bias"
            "attn_q_norm.weight" -> "self_attn.q_norm.weight"
            "attn_k_norm.weight" -> "self_attn.k_norm.weight"
            "attn_norm.weight" -> "input_layernorm.weight"
            "ffn_norm.weight" -> "post_attention_layernorm.weight"
            "ffn_gate.weight" -> "mlp.gate_proj.weight"
            "ffn_up.weight" -> "mlp.up_proj.weight"
            "ffn_down.weight" -> "mlp.down_proj.weight"
            else -> rest
        }
        return "model.layers.$i.$mapped"
    }

    fun loadQwen35TextEncoder(file: File): Qwen35MossTextEncoder {
        logger.info("Loading Qwen3.5-9B text encoder: {}", file.name)
        SafetensorsFile(file).use { st ->
            // Skip vision encoder, lm_head, and MTP speculative layers to save ~2 GB RAM
            val weights = WeightStore.loadFromSafetensors(
                st = st,
                name = file.name,
                keyFilter = { k ->
                    !k.startsWith("model.visual.") && !k.startsWith("mtp.") && !k.startsWith("lm_head.")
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
            val numLayers = (layerIndices.maxOrNull() ?: 31) + 1
            val hiddenSize = weights.opt("model.norm.weight")?.size(0)?.toInt() ?: 4096

            logger.info(
                "Loaded Qwen3.5 text encoder '{}': layers={}, hidden={}, quantized={} ({} MB)",
                file.name, numLayers, hiddenSize, weights.isQuantized,
                weights.estimatedVramBytes / (1024 * 1024),
            )
            return Qwen35MossTextEncoder(
                weights = weights,
                numLayers = numLayers,
                hiddenSize = hiddenSize,
                computeDtype = DType.BFLOAT16,
                name = "${file.name} (Qwen3.5-9B${if (weights.isQuantized) " INT8" else ""})",
            )
        }
    }

    fun loadVaeAuto(file: File): VaeModel {
        val (_, entries) = SafetensorsFile.inspectKeys(file)
        ModelLoaderRegistry.tryLoadVae(file, entries)?.let { return it }
        return when {
            "bn.running_mean" in entries -> {
                logger.info("Loading Flux 2 VAE: {}", file.name)
                SafetensorsFile(file).use { st ->
                    val weights = WeightStore.loadFromSafetensors(st, file.name, floatTargetDtype = DType.BFLOAT16)
                    Flux2Vae(weights, DType.BFLOAT16, file.name)
                }
            }
            QwenImage21Loader.isQwenImage21Vae(entries) -> QwenImage21Loader.loadQwenImage21Vae(file)
            "decoder.middle.0.residual.0.gamma" in entries -> AnimaLoader.loadVaeAuto(file)
            else -> SdxlLoader.loadStandaloneVae(file)
        }
    }

    /**
     * Unified LoRA loader supporting SDXL (merged delta) AND DiT/LLM models (Krea 2, MOSS-Image, Anima, Qwen3-VL-4B)
     * via zero-dequant runtime low-rank [LoraAdapter]s!
     */
    fun applyLoraAuto(
        model: DiffusionModel?,
        clip: TextEncoderModel?,
        loraFile: File,
        strengthModel: Float,
        strengthClip: Float,
    ): Pair<DiffusionModel?, TextEncoderModel?> {
        ModelLoaderRegistry.tryApplyLora(model, clip, loraFile, strengthModel, strengthClip)?.let { return it }

        val baseModel = model?.unwrapBaseModel()
        if (baseModel is SdxlUnet) {
            return SdxlLoader.applyLora(baseModel, clip, loraFile, strengthModel, strengthClip)
        }

        val modelStore: WeightStore? = when (baseModel) {
            is Krea2Model -> baseModel.weights
            is MossImageModel -> baseModel.weights
            is AnimaModel -> baseModel.weights
            else -> model?.weightStore
        }
        val clipStore: WeightStore? = when (clip) {
            is Qwen3VLKrea2TextEncoder -> clip.weights
            is Qwen35MossTextEncoder -> clip.weights
            else -> clip?.weightStore
        }

        val modelAdapters = LinkedHashMap<String, MutableList<LoraAdapter>>()
        val clipAdapters = LinkedHashMap<String, MutableList<LoraAdapter>>()

        fun lookupPrefix(store: WeightStore, rawLayer: String): String? {
            val candidates = listOf(
                rawLayer,
                rawLayer.removePrefix("diffusion_model."),
                rawLayer.removePrefix("model.diffusion_model."),
                rawLayer.removePrefix("base_model.model."),
                rawLayer.removePrefix("transformer."),
                "model." + rawLayer.removePrefix("model.language_model.").removePrefix("language_model.").removePrefix("model."),
            )
            for (c in candidates) {
                if (store.contains("$c.weight")) return c
            }
            // Kohya underscore-flattened fallback
            val normalized = rawLayer.removePrefix("lora_unet_").removePrefix("lora_te_").replace('.', '_')
            return store.keys.firstOrNull {
                it.endsWith(".weight") && it.removeSuffix(".weight").replace('.', '_') == normalized
            }?.removeSuffix(".weight")
        }

        val resolvedTargets = LinkedHashMap<String, Pair<Boolean, String>>() // base -> (isModel, targetPrefix)
        val parsedPatches = LycorisCodec.parseSafetensors(loraFile) { base ->
            val targetModel = if (modelStore != null && strengthModel != 0f) lookupPrefix(modelStore, base) else null
            val targetClip = if (targetModel == null && clipStore != null && strengthClip != 0f) lookupPrefix(clipStore, base) else null
            when {
                targetModel != null -> { resolvedTargets[base] = true to targetModel; strengthModel }
                targetClip != null -> { resolvedTargets[base] = false to targetClip; strengthClip }
                else -> null
            }
        }

        var appliedModel = 0
        var appliedClip = 0
        for (patch in parsedPatches) {
            val (isModel, targetPrefix) = resolvedTargets[patch.baseKey] ?: continue
            val adapter: LoraAdapter? = when (patch) {
                is LycorisCodec.ParsedLayerPatch.LowRank -> {
                    if (patch.down.ndim == 2 && patch.up.ndim == 2) {
                        LoraAdapter(down = patch.down, up = patch.up, scale = patch.scale, doraScale = patch.doraScale)
                    } else {
                        patch.down.close(); patch.up.close(); patch.doraScale?.close()
                        null
                    }
                }
                is LycorisCodec.ParsedLayerPatch.DenseDelta -> {
                    if (!patch.isBias && patch.delta.ndim == 2) {
                        LoraAdapter(deltaWeight = patch.delta, scale = patch.scale, doraScale = patch.doraScale)
                    } else {
                        patch.delta.close(); patch.doraScale?.close()
                        null
                    }
                }
                is LycorisCodec.ParsedLayerPatch.Orthogonal -> {
                    val baseW = (if (isModel) modelStore else clipStore)?.opt("$targetPrefix.weight")
                    val delta = if (baseW != null && baseW.ndim == 2) {
                        val rotated = LycorisCodec.applyOrthogonal(baseW, patch.blocks, patch.rescale, patch.scale)
                        val diff = untrackedScope { (rotated.float32() - baseW.float32()).to(DType.BFLOAT16) }
                        rotated.close()
                        diff
                    } else null
                    patch.blocks.close(); patch.rescale?.close()
                    delta?.let { LoraAdapter(deltaWeight = it, scale = 1f) }
                }
                is LycorisCodec.ParsedLayerPatch.GLora -> {
                    val baseW = (if (isModel) modelStore else clipStore)?.opt("$targetPrefix.weight")
                    val delta = if (baseW != null && baseW.ndim == 2) {
                        val merged = LycorisCodec.applyGLora(baseW, patch.a1, patch.a2, patch.b1, patch.b2, patch.scale)
                        val diff = untrackedScope { (merged.float32() - baseW.float32()).to(DType.BFLOAT16) }
                        merged.close()
                        diff
                    } else null
                    patch.a1.close(); patch.a2.close(); patch.b1.close(); patch.b2.close()
                    delta?.let { LoraAdapter(deltaWeight = it, scale = 1f) }
                }
                is LycorisCodec.ParsedLayerPatch.Multiplicative -> {
                    val baseW = (if (isModel) modelStore else clipStore)?.opt("$targetPrefix.weight")
                    val delta = if (baseW != null && baseW.ndim == 2) {
                        val scaled = LycorisCodec.applyIa3(baseW, patch.vector, patch.onInput, patch.scale)
                        val diff = untrackedScope { (scaled.float32() - baseW.float32()).to(DType.BFLOAT16) }
                        scaled.close()
                        diff
                    } else null
                    patch.vector.close()
                    delta?.let { LoraAdapter(deltaWeight = it, scale = 1f) }
                }
            }
            if (adapter == null) continue
            if (isModel) {
                modelAdapters.getOrPut(targetPrefix) { mutableListOf() }.add(adapter)
                appliedModel++
            } else {
                clipAdapters.getOrPut(targetPrefix) { mutableListOf() }.add(adapter)
                appliedClip++
            }
        }
        logger.info("Applied runtime LoRA/LyCORIS '{}': {} model layers, {} clip layers", loraFile.name, appliedModel, appliedClip)

        val outModel: DiffusionModel? = if (modelAdapters.isNotEmpty() && model != null) {
            val suffix = "+${loraFile.nameWithoutExtension}"
            model.withWeightStore(modelStore!!.withLoraAdapters(modelAdapters, suffix), suffix) ?: when (baseModel) {
                is Krea2Model -> Krea2Model(
                    weights = baseModel.weights.withLoraAdapters(modelAdapters, suffix),
                    features = baseModel.features, tdim = baseModel.tdim, txtdim = baseModel.txtdim,
                    heads = baseModel.heads, kvheads = baseModel.kvheads, layers = baseModel.layers,
                    patch = baseModel.patch, channels = baseModel.channels, theta = baseModel.theta,
                    txtlayers = baseModel.txtlayers, txtheads = baseModel.txtheads, txtkvheads = baseModel.txtkvheads,
                    defaultRefMethod = baseModel.defaultRefMethod, modelSampling = model.modelSampling,
                    computeDtype = baseModel.computeDtype, name = "${model.name}$suffix",
                )
                is MossImageModel -> MossImageModel(
                    weights = baseModel.weights.withLoraAdapters(modelAdapters, suffix),
                    dim = baseModel.dim, ffnDim = baseModel.ffnDim, numHeads = baseModel.numHeads,
                    numLayers = baseModel.numLayers, latentChannels = baseModel.latentChannels,
                    fusedQkv = baseModel.fusedQkv, modelSampling = model.modelSampling,
                    computeDtype = baseModel.computeDtype, name = "${model.name}$suffix",
                )
                is AnimaModel -> AnimaModel(
                    weights = baseModel.weights.withLoraAdapters(modelAdapters, suffix),
                    modelSampling = model.modelSampling, computeDtype = baseModel.computeDtype,
                    name = "${model.name}$suffix",
                )
                else -> model
            }
        } else model

        val outClip: TextEncoderModel? = if (clipAdapters.isNotEmpty() && clip != null) {
            val suffix = "+${loraFile.nameWithoutExtension}"
            clip.withWeightStore(clipStore!!.withLoraAdapters(clipAdapters, suffix), suffix) ?: when (clip) {
                is Qwen3VLKrea2TextEncoder -> Qwen3VLKrea2TextEncoder(
                    weights = clip.weights.withLoraAdapters(clipAdapters, suffix),
                    tokenizer = clip.tokenizer, numLayers = clip.numLayers, hiddenSize = clip.hiddenSize,
                    numHeads = clip.numHeads, numKvHeads = clip.numKvHeads, headDim = clip.headDim,
                    computeDtype = clip.computeDtype, name = "${clip.name}$suffix",
                )
                is Qwen35MossTextEncoder -> Qwen35MossTextEncoder(
                    weights = clip.weights.withLoraAdapters(clipAdapters, suffix),
                    tokenizer = clip.tokenizer, numLayers = clip.numLayers, hiddenSize = clip.hiddenSize,
                    numHeads = clip.numHeads, numKvHeads = clip.numKvHeads, headDim = clip.headDim,
                    rotaryDim = clip.rotaryDim, linearNumKeyHeads = clip.linearNumKeyHeads,
                    linearNumValueHeads = clip.linearNumValueHeads, linearHeadDim = clip.linearHeadDim,
                    computeDtype = clip.computeDtype, name = "${clip.name}$suffix",
                )
                else -> clip
            }
        } else clip

        return outModel to outClip
    }
}
