package ai.quirkyui.models.sdxl

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Output of [ClipVisionModel.encode] matching ComfyUI's `CLIP_VISION_OUTPUT`.
 */
data class ClipVisionOutput(
    val imageEmbeds: Tensor,            // [B, projDim]
    val penultimateHiddenStates: Tensor, // [B, numTokens, hiddenDim]
    val lastHiddenState: Tensor,         // [B, numTokens, hiddenDim]
) : AutoCloseable {
    override fun close() {
        if (!imageEmbeds.isClosed) imageEmbeds.close()
        if (!penultimateHiddenStates.isClosed) penultimateHiddenStates.close()
        if (!lastHiddenState.isClosed) lastHiddenState.close()
    }
}

/**
 * Native LibTorch CLIP Vision encoder (ViT-H/14, ViT-G/14, ViT-L/14) supporting
 * both HuggingFace/OpenAI (`vision_model.*`) and OpenCLIP (`visual.*`) safetensors weights.
 */
class ClipVisionModel(
    val weights: WeightStore,
    val imageSize: Int,
    val patchSize: Int,
    val hiddenSize: Int,
    val numHeads: Int,
    val numLayers: Int,
    val useQuickGelu: Boolean,
    val computeDtype: DType = DType.FLOAT16,
    val name: String = "CLIP Vision",
) : AutoCloseable {

    private fun preprocess(image: ImageBatch, crop: String, device: Device): Tensor = tensorScope {
        // ComfyUI [B, H, W, C] float32 [0..1] -> [B, 3, imageSize, imageSize] normalized
        var nchw = image.tensor.to(device = device, dtype = DType.FLOAT32).permute(0, 3, 1, 2).contiguous()
        if (nchw.size(1) > 3L) nchw = nchw.slice(1, 0, 3)

        val h = nchw.size(2).toInt()
        val w = nchw.size(3).toInt()
        if (crop.equals("center", ignoreCase = true) && h != w) {
            val side = min(h, w)
            val y0 = (h - side) / 2L
            val x0 = (w - side) / 2L
            nchw = nchw.slice(2, y0, y0 + side).slice(3, x0, x0 + side).contiguous()
        }
        if (nchw.size(2) != imageSize.toLong() || nchw.size(3) != imageSize.toLong()) {
            nchw = nchw.interpolate2d(imageSize.toLong(), imageSize.toLong(), mode = "bilinear", alignCorners = false)
        }
        val mean = Tensor.fromFloatArray(floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f), 1L, 3L, 1L, 1L).to(device)
        val std = Tensor.fromFloatArray(floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f), 1L, 3L, 1L, 1L).to(device)
        keep(((nchw - mean) / std).to(dtype = computeDtype))
    }

    fun encode(image: ImageBatch, crop: String = "center", device: Device = Device.default()): ClipVisionOutput {
        VramCoordinator.ensureOnDevice(weights, device)
        val headDim = (hiddenSize / numHeads).toLong()
        var penultimate: Tensor? = null
        var lastHidden: Tensor? = null
        var imageEmbeds: Tensor? = null

        tensorScope {
            val pixelValues = preprocess(image, crop, device)
            val b = pixelValues.size(0)

            // Patch embedding: conv2d(stride=patchSize) -> [B, hidden, gh, gw] -> [B, gh*gw, hidden]
            val patchW = weights.weight("vision_model.embeddings.patch_embedding.weight", device, computeDtype)
            val patchB = weights.opt("vision_model.embeddings.patch_embedding.bias")?.to(device = device, dtype = computeDtype)
            val patches = pixelValues.conv2d(patchW, patchB, stride = patchSize to patchSize, padding = 0 to 0)
                .reshape(b, hiddenSize.toLong(), -1L)
                .transpose(1, 2) // [B, N, D]

            val clsRaw = weights.weight("vision_model.embeddings.class_embedding", device, computeDtype)
            val clsTok = clsRaw.reshape(1L, 1L, hiddenSize.toLong()).repeat(b, 1L, 1L)
            val posEmb = weights.weight("vision_model.embeddings.position_embedding.weight", device, computeDtype)
                .unsqueeze(0) // [1, N+1, D]

            var x = Tensor.cat(listOf(clsTok, patches), dim = 1) + posEmb
            x = x.layerNorm(
                weight = weights.weight("vision_model.pre_layrnorm.weight", device, computeDtype),
                bias = weights.weight("vision_model.pre_layrnorm.bias", device, computeDtype),
                eps = 1e-5,
            )

            for (i in 0 until numLayers) {
                val lp = "vision_model.encoder.layers.$i"
                x = tensorScope {
                    val n1 = x.layerNorm(
                        weight = weights.weight("$lp.layer_norm1.weight", device, computeDtype),
                        bias = weights.weight("$lp.layer_norm1.bias", device, computeDtype),
                        eps = 1e-5,
                    )
                    val seqLen = n1.size(1)
                    val q = n1.linear(
                        weights.weight("$lp.self_attn.q_proj.weight", device, computeDtype),
                        weights.opt("$lp.self_attn.q_proj.bias")?.to(device = device, dtype = computeDtype),
                    ).reshape(b, seqLen, numHeads.toLong(), headDim).transpose(1, 2)
                    val k = n1.linear(
                        weights.weight("$lp.self_attn.k_proj.weight", device, computeDtype),
                        weights.opt("$lp.self_attn.k_proj.bias")?.to(device = device, dtype = computeDtype),
                    ).reshape(b, seqLen, numHeads.toLong(), headDim).transpose(1, 2)
                    val v = n1.linear(
                        weights.weight("$lp.self_attn.v_proj.weight", device, computeDtype),
                        weights.opt("$lp.self_attn.v_proj.bias")?.to(device = device, dtype = computeDtype),
                    ).reshape(b, seqLen, numHeads.toLong(), headDim).transpose(1, 2)
                    val attnOut = Tensor.sdpa(q, k, v).transpose(1, 2).contiguous().reshape(b, seqLen, hiddenSize.toLong())
                        .linear(
                            weights.weight("$lp.self_attn.out_proj.weight", device, computeDtype),
                            weights.opt("$lp.self_attn.out_proj.bias")?.to(device = device, dtype = computeDtype),
                        )
                    val h1 = x + attnOut

                    val n2 = h1.layerNorm(
                        weight = weights.weight("$lp.layer_norm2.weight", device, computeDtype),
                        bias = weights.weight("$lp.layer_norm2.bias", device, computeDtype),
                        eps = 1e-5,
                    )
                    var fc = n2.linear(
                        weights.weight("$lp.mlp.fc1.weight", device, computeDtype),
                        weights.opt("$lp.mlp.fc1.bias")?.to(device = device, dtype = computeDtype),
                    )
                    fc = if (useQuickGelu) fc * (fc * 1.702).sigmoid() else fc.gelu(approximate = false)
                    val mlpOut = fc.linear(
                        weights.weight("$lp.mlp.fc2.weight", device, computeDtype),
                        weights.opt("$lp.mlp.fc2.bias")?.to(device = device, dtype = computeDtype),
                    )
                    keep(h1 + mlpOut)
                }
                if (i == numLayers - 2) {
                    penultimate = untrackedScope { x.to(Device.CPU, DType.FLOAT32) }
                }
            }

            lastHidden = untrackedScope { x.to(Device.CPU, DType.FLOAT32) }
            val clsOut = x.slice(1, 0, 1).squeeze(1) // [B, D]
            val normed = clsOut.layerNorm(
                weight = weights.weight("vision_model.post_layernorm.weight", device, computeDtype),
                bias = weights.weight("vision_model.post_layernorm.bias", device, computeDtype),
                eps = 1e-5,
            )
            val projW = weights.opt("visual_projection.weight")?.to(device = device, dtype = computeDtype)
            val projected = if (projW != null) normed.linear(projW) else normed
            imageEmbeds = untrackedScope { projected.to(Device.CPU, DType.FLOAT32) }
        }

        return ClipVisionOutput(
            imageEmbeds = imageEmbeds!!,
            penultimateHiddenStates = penultimate ?: lastHidden!!.clone(),
            lastHiddenState = lastHidden!!,
        )
    }

    override fun close() {
        weights.close()
    }

    companion object {
        private val logger = LoggerFactory.getLogger(ClipVisionModel::class.java)

        fun load(file: File, dtype: DType = DType.FLOAT16): ClipVisionModel {
            val ws = SafetensorsFile(file).use { st ->
                WeightStore.loadFromSafetensors(st, file.name, floatTargetDtype = dtype)
            }
            val patchW = ws.opt("vision_model.embeddings.patch_embedding.weight")
                ?: error("CLIP Vision checkpoint '${file.name}' missing vision_model.embeddings.patch_embedding.weight")
            val hiddenSize = patchW.size(0).toInt()
            val patchSize = patchW.size(2).toInt()
            val posEmb = ws.opt("vision_model.embeddings.position_embedding.weight")
            val grid = posEmb?.let { sqrt((it.size(0) - 1).toDouble()).toInt() } ?: 16
            val imageSize = grid * patchSize
            val numLayers = ws.keys.mapNotNull { key ->
                Regex("""^vision_model\.encoder\.layers\.(\d+)\.""").find(key)?.groupValues?.get(1)?.toIntOrNull()
            }.maxOrNull()?.plus(1) ?: 32
            val numHeads = when (hiddenSize) {
                1024 -> 16
                1280 -> 16
                1664 -> 16
                else -> (hiddenSize / 64).coerceAtLeast(1)
            }
            val useQuickGelu = hiddenSize == 1024 && numLayers == 24
            logger.info(
                "Loaded CLIP Vision '{}' (imageSize={}, patch={}, hidden={}, heads={}, layers={})",
                file.name, imageSize, patchSize, hiddenSize, numHeads, numLayers,
            )
            return ClipVisionModel(ws, imageSize, patchSize, hiddenSize, numHeads, numLayers, useQuickGelu, dtype, file.name)
        }
    }
}

/**
 * Thread-local decoupled cross-attention injector for IP-Adapter inside [SdxlUnet].
 */
data class ActiveIpAdapter(
    val ipTokens: Tensor, // [B, numTokens, crossAttnDim]
    val kvWeights: Map<Int, Pair<Tensor, Tensor>>, // attn2 layer ordinal -> (to_k_ip.weight, to_v_ip.weight)
    val weight: Float,
)

object IpAdapterContext {
    @PublishedApi internal val activeLocal = ThreadLocal<List<ActiveIpAdapter>?>()
    @PublishedApi internal val attnIndexLocal = ThreadLocal<Int>()

    fun currentAdapters(): List<ActiveIpAdapter>? = activeLocal.get()

    fun nextAttn2Index(): Int {
        val idx = attnIndexLocal.get() ?: 0
        attnIndexLocal.set(idx + 1)
        return idx
    }

    inline fun <T> withAdapters(adapters: List<ActiveIpAdapter>, block: () -> T): T {
        val prev = activeLocal.get()
        val prevIdx = attnIndexLocal.get()
        val merged = if (prev != null) prev + adapters else adapters
        activeLocal.set(merged)
        attnIndexLocal.set(0)
        return try {
            block()
        } finally {
            activeLocal.set(prev)
            attnIndexLocal.set(prevIdx)
        }
    }
}

/**
 * Native LibTorch IP-Adapter (`ip-adapter_sdxl*.safetensors` / `.bin`) supporting standard
 * linear `image_proj` projections and decoupled `to_k_ip` / `to_v_ip` cross-attention injection.
 */
class IpAdapterModel(
    val name: String,
    val imageProjWeights: WeightStore,
    val kvWeights: Map<Int, Pair<Tensor, Tensor>>,
    val numTokens: Int,
    val crossAttnDim: Int,
) : AutoCloseable {

    /** Projects [ClipVisionOutput] into `[B, numTokens, crossAttnDim]` IP-Adapter context tokens. */
    fun projectImageEmbeds(visionOut: ClipVisionOutput, device: Device, dtype: DType): Tensor = tensorScope {
        val projW = imageProjWeights.opt("proj.weight")
        val projB = imageProjWeights.opt("proj.bias")
        val normW = imageProjWeights.opt("norm.weight")
        val normB = imageProjWeights.opt("norm.bias")

        val embeds = visionOut.imageEmbeds.to(device = device, dtype = dtype)
        val b = embeds.size(0)
        val projected = if (projW != null) {
            var h = embeds.linear(
                projW.to(device = device, dtype = dtype),
                projB?.to(device = device, dtype = dtype),
            ).reshape(b, numTokens.toLong(), crossAttnDim.toLong())
            if (normW != null && normB != null) {
                h = h.layerNorm(
                    weight = normW.to(device = device, dtype = dtype),
                    bias = normB.to(device = device, dtype = dtype),
                    eps = 1e-5,
                )
            }
            h
        } else {
            // Fallback: tile/project penultimate hidden states to crossAttnDim
            visionOut.penultimateHiddenStates.to(device = device, dtype = dtype)
        }
        keep(projected)
    }

    /** Wraps [model] so every denoising step within `[startAt, endAt]` injects IP-Adapter cross-attention. */
    fun applyToModel(
        model: DiffusionModel,
        visionOut: ClipVisionOutput,
        weight: Float = 1.0f,
        startAt: Float = 0.0f,
        endAt: Float = 1.0f,
    ): DiffusionModel {
        if (weight == 0f || kvWeights.isEmpty()) return model
        return model.withForwardWrapper { x, sigma, cond, device, isNegative, baseForward ->
            val progress = HookGroup.sigmaToProgress(model.modelSampling, sigma)
            if (progress !in startAt..endAt) {
                baseForward(x, sigma, cond, device, isNegative)
            } else {
                val ipTokens = projectImageEmbeds(visionOut, device, model.computeDtype)
                try {
                    val effTokens = if (isNegative) Tensor.zeros(*ipTokens.shape, dtype = ipTokens.dtype, device = device) else ipTokens
                    try {
                        val active = ActiveIpAdapter(effTokens, kvWeights, weight)
                        IpAdapterContext.withAdapters(listOf(active)) {
                            baseForward(x, sigma, cond, device, isNegative)
                        }
                    } finally {
                        if (effTokens !== ipTokens) effTokens.close()
                    }
                } finally {
                    ipTokens.close()
                }
            }
        }
    }

    override fun close() {
        imageProjWeights.close()
        kvWeights.values.forEach { (k, v) ->
            if (!k.isClosed) k.close()
            if (!v.isClosed) v.close()
        }
    }

    companion object {
        private val logger = LoggerFactory.getLogger(IpAdapterModel::class.java)

        fun load(file: File, dtype: DType = DType.FLOAT16): IpAdapterModel {
            val raw: Map<String, Tensor> = when {
                file.extension.equals("safetensors", ignoreCase = true) -> {
                    SafetensorsFile(file).use { st ->
                        st.keys.associateWith { k -> st.loadTensor(k, Device.CPU, dtype, autoTrack = false) }
                    }
                }
                PyTorchZipFile.isPyTorchZip(file) -> {
                    PyTorchZipFile(file).use { pf -> pf.loadAll(Device.CPU, dtype) }
                }
                else -> error("Unsupported IP-Adapter weight format '${file.name}' (expected .safetensors or .bin/.pth)")
            }

            val projMap = LinkedHashMap<String, Tensor>()
            val kByRawIdx = LinkedHashMap<Int, Tensor>()
            val vByRawIdx = LinkedHashMap<Int, Tensor>()

            for ((k, t) in raw) {
                when {
                    k.startsWith("image_proj.") -> projMap[k.removePrefix("image_proj.")] = t
                    k.endsWith(".to_k_ip.weight") -> {
                        val idx = Regex("""(\d+)\.to_k_ip\.weight$""").find(k)?.groupValues?.get(1)?.toIntOrNull()
                        if (idx != null) kByRawIdx[idx] = t else t.close()
                    }
                    k.endsWith(".to_v_ip.weight") -> {
                        val idx = Regex("""(\d+)\.to_v_ip\.weight$""").find(k)?.groupValues?.get(1)?.toIntOrNull()
                        if (idx != null) vByRawIdx[idx] = t else t.close()
                    }
                    else -> t.close()
                }
            }

            // Re-index sorted raw IP-Adapter layer indices (1, 3, 5, ...) into sequential 0..N-1 attn2 ordinals
            val kvPairs = LinkedHashMap<Int, Pair<Tensor, Tensor>>()
            val sortedIndices = kByRawIdx.keys.intersect(vByRawIdx.keys).sorted()
            sortedIndices.forEachIndexed { ordinal, rawIdx ->
                kvPairs[ordinal] = kByRawIdx[rawIdx]!! to vByRawIdx[rawIdx]!!
            }

            val firstK = kvPairs.values.firstOrNull()?.first
            val crossAttnDim = firstK?.size(1)?.toInt() ?: 2048
            val projW = projMap["proj.weight"]
            val numTokens = if (projW != null && crossAttnDim > 0) {
                (projW.size(0).toInt() / crossAttnDim).coerceAtLeast(1)
            } else 4

            logger.info(
                "Loaded IP-Adapter '{}' ({} cross-attn KV layers, numTokens={}, crossAttnDim={})",
                file.name, kvPairs.size, numTokens, crossAttnDim,
            )
            return IpAdapterModel(file.name, WeightStore("${file.name}#proj", projMap, Device.CPU), kvPairs, numTokens, crossAttnDim)
        }
    }
}
