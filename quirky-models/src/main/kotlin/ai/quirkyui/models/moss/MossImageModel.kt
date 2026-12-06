package ai.quirkyui.models.moss

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlin.math.ln
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch MOSS-Image Diffusion Transformer (`moss_image_sft_int8_convrot.safetensors`)
 * matching ComfyUI `comfy/ldm/moss_image/model.py` bit-for-bit.
 *
 * Architecture:
 * - dim=3072, ffn_dim=8192, num_heads=24, head_dim=128, num_layers=42, text_dim=4096, latent_channels=128
 * - TextEmbedder: proj (4096->3072) + 2 TextBlocks with SiTU activation (precomputed once in prepareConditioning!)
 * - 42 single-stream joint image+text Blocks with shared AdaLN modulation, fused RMS-AdaLN,
 *   zero-copy strided Q/K RMSNorm+RoPE, CUTLASS INT8 W8A8 ConvRot GEMMs, fused SiTU+ConvRot256 on ffn_down,
 *   in-place gated residuals, and automatic `comfy_kitchen_int8` attention from checkpoint metadata.
 */
class MossImageModel(
    val weights: WeightStore,
    val dim: Int = 3072,
    val ffnDim: Int = 8192,
    val numHeads: Int = 24,
    val numLayers: Int = 42,
    val latentChannels: Int = 128,
    val fusedQkv: Boolean = true,
    override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 5.0f, multiplier = 1.0f),
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "MOSS-Image INT8-ConvRot",
) : DiffusionModel {

    override val latentFormat: LatentFormat = LatentFormat.Flux2
    override val supportsBatchedCfg: Boolean get() = true
    override val weightStore: WeightStore get() = weights

    private val headDim = dim / numHeads // 128
    private val axisDim = headDim / 4    // 32

    private data class RopeCacheKey(val h: Int, val w: Int, val textLen: Int, val device: Device)
    private val cacheLock = Any()
    private val ropeCache = LinkedHashMap<RopeCacheKey, Tensor>()
    private val timestepFreqsCache = LinkedHashMap<Device, Tensor>()

    init {
        weights.onReleaseDeviceResources { clearDeviceCaches() }
    }

    private fun clearDeviceCaches() {
        synchronized(cacheLock) {
            for (t in ropeCache.values) {
                if (!t.isClosed) t.close()
            }
            ropeCache.clear()
            for (t in timestepFreqsCache.values) {
                if (!t.isClosed) t.close()
            }
            timestepFreqsCache.clear()
        }
    }

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_800_000_000L)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        MossImageModel(weights, dim, ffnDim, numHeads, numLayers, latentChannels, fusedQkv, newSampling, computeDtype, name)

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel =
        MossImageModel(newWeights, dim, ffnDim, numHeads, numLayers, latentChannels, fusedQkv, modelSampling, computeDtype, "$name$suffix")

    private fun getTimestepFreqs(device: Device): Tensor = synchronized(cacheLock) {
        timestepFreqsCache[device]?.let { if (!it.isClosed) return it }
        val half = 128
        val freqs = FloatArray(half) { i ->
            kotlin.math.exp(-ln(10000.0) * i.toDouble() / half.toDouble()).toFloat()
        }
        val t = untrackedScope { Tensor.fromFloatArray(freqs, 1L, half.toLong()).to(device) }
        timestepFreqsCache[device] = t
        t
    }

    /** Flux `timestep_embedding(t, dim=256, max_period=10000, time_factor=1000.0)`. */
    private fun fluxTimestepEmbedding(tVal: Float, batchSize: Int, device: Device): Tensor = tensorScope {
        val scaledT = tVal * 1000.0f
        val ts = CudaGraphCaptureContext.scalarTimestepOnGpu(batchSize, scale = 1000.0)
            ?: Tensor.fromFloatArray(FloatArray(batchSize) { scaledT }, batchSize.toLong(), 1L).to(device)
        val fr = getTimestepFreqs(device)
        val args = ts * fr
        Tensor.cat(listOf(args.cos(), args.sin()), dim = -1).to(dtype = computeDtype)
    }

    /**
     * Exact 4D MOSS-Image RoPE `(r, f, h, w)` -> `[1, N, 1, 64, 2, 2]` (float32).
     * Image tokens `[0..H*W)` sit at `(0, textLen, y - (H-1)/2, x - (W-1)/2)`.
     * Text tokens `[H*W..H*W+textLen)` sit at `(0, idx, 0, 0)`.
     */
    private fun buildMossRope4D(h: Int, w: Int, textLen: Int, device: Device): Tensor = tensorScope {
        val imgN = h * w
        val n = imgN + textLen
        val rPos = FloatArray(n) { 0f }
        val fPos = FloatArray(n)
        val yPos = FloatArray(n)
        val xPos = FloatArray(n)

        val cy = (h - 1) * 0.5f
        val cx = (w - 1) * 0.5f
        var idx = 0
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                fPos[idx] = textLen.toFloat()
                yPos[idx] = yy - cy
                xPos[idx] = xx - cx
                idx++
            }
        }
        for (ti in 0 until textLen) {
            fPos[imgN + ti] = ti.toFloat()
        }

        val halfAxis = axisDim / 2 // 16
        val omega = FloatArray(halfAxis) { i ->
            (1.0 / 10000.0.pow((2.0 * i) / axisDim.toDouble())).toFloat()
        }
        val omegaT = Tensor.fromFloatArray(omega, 1L, halfAxis.toLong()).to(device)

        fun axisRope(posArr: FloatArray): Tensor {
            val pos = Tensor.fromFloatArray(posArr, n.toLong(), 1L).to(device)
            val ang = pos * omegaT // [N, 16]
            val c = ang.cos()
            val s = ang.sin()
            return Tensor.stack(listOf(c, -s, s, c), dim = -1).reshape(1, n.toLong(), halfAxis.toLong(), 2, 2)
        }

        val pe = Tensor.cat(listOf(axisRope(rPos), axisRope(fPos), axisRope(yPos), axisRope(xPos)), dim = 2) // [1, N, 64, 2, 2]
        pe.unsqueeze(2).contiguous() // [1, N, 1, 64, 2, 2] matching [B, N, H, D]
    }

    private fun getOrBuildMossRope4D(h: Int, w: Int, textLen: Int, device: Device): Tensor {
        val key = RopeCacheKey(h, w, textLen, device)
        synchronized(cacheLock) {
            ropeCache[key]?.let { if (!it.isClosed) return it }
            val built = untrackedScope { buildMossRope4D(h, w, textLen, device) }
            if (ropeCache.size >= 6) {
                val oldest = ropeCache.keys.first()
                ropeCache.remove(oldest)?.let { if (!it.isClosed) it.close() }
            }
            ropeCache[key] = built
            return built
        }
    }

    private fun modulatedRmsNorm(x: Tensor, normWeightKey: String, scale: Tensor, shift: Tensor, device: Device): Tensor = tensorScope {
        val nw = weights.weight(normWeightKey, device, computeDtype)
        x.adaRmsNorm(nw, scale, shift, 1e-6)
    }

    private fun runAttention(
        qIn: Tensor,
        kIn: Tensor,
        vIn: Tensor,
        qNormKey: String,
        kNormKey: String,
        pe: Tensor,
        device: Device,
    ): Tensor = tensorScope {
        val b = qIn.size(0); val n = qIn.size(1)
        val nH = numHeads.toLong(); val hD = headDim.toLong()
        val (qFused, kFused) = Tensor.rmsRopeSplitHalfQK(
            q = qIn.reshape(b, n, nH, hD),
            k = kIn.reshape(b, n, nH, hD),
            qWeight = weights.weight(qNormKey, device, computeDtype),
            kWeight = weights.weight(kNormKey, device, computeDtype),
            freqsCis = pe,
            eps = 1e-6,
        )
        val q = qFused.transpose(1, 2)
        val k = kFused.transpose(1, 2)
        val v = vIn.reshape(b, n, nH, hD).transpose(1, 2)
        Tensor.sdpa(q, k, v).transpose(1, 2).contiguous().reshape(b, n, nH * hD)
    }

    private fun runTextEmbedder(context: Tensor, textPe: Tensor, device: Device): Tensor = tensorScope {
        var x = weights.linear("text_embedder.proj", context, device, computeDtype)
        for (i in 0 until 2) {
            val bp = "text_embedder.blocks.$i"
            x = weights.withLayerOnDevice("$bp.", device) {
                tensorScope {
                    val h1 = x.rmsNorm(weights.weight("$bp.norm1.weight", device, computeDtype), 1e-6)
                    val (q, k, v) = weights.linear("$bp.qkv", h1, device, computeDtype).chunk(3, dim = -1)
                    val attn = runAttention(q, k, v, "$bp.q_norm.weight", "$bp.k_norm.weight", textPe, device)
                    val x1 = x + weights.linear("$bp.proj", attn, device, computeDtype)

                    val h2 = x1.rmsNorm(weights.weight("$bp.norm2.weight", device, computeDtype), 1e-6)
                    val up = weights.linear("$bp.ffn_up", h2, device, computeDtype)
                    val gate = weights.linear("$bp.ffn_gate", h2, device, computeDtype)
                    val act = Tensor.situ(up, gate)
                    x1 + weights.linear("$bp.ffn_down", act, device, computeDtype)
                }
            }
        }
        x
    }

    /**
     * Precomputes `text_embedder` (2 full BF16 transformer blocks) ONCE before the denoising loop!
     * Skipped when prompt-weight attention hooks are attached so those hooks can still bias text self-attention.
     */
    override fun prepareConditioning(cond: Conditioning, device: Device): Conditioning {
        if (AttentionContext.currentHook != null) return cond
        prepareForInference(device)
        return cond.map { entry ->
            val hasPromptWeights = entry.metadata.keys.any { it.startsWith("moss_pw_") }
            if (!hasPromptWeights && entry.metadata["moss_text_embedded"] != true) {
                val embedded = untrackedScope {
                    tensorScope {
                        val ctx = entry.cond.to(device = device, dtype = computeDtype)
                        val textLen = ctx.size(1).toInt()
                        val textPe = getOrBuildMossRope4D(0, 0, textLen, device)
                        runTextEmbedder(ctx, textPe, device).cpu()
                    }
                }
                val newMeta = LinkedHashMap<String, Any?>(entry.metadata)
                newMeta["moss_text_embedded"] = true
                ConditioningEntry(cond = embedded, metadata = newMeta)
            } else entry
        }
    }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = tensorScope {
        val b = x.size(0); val h = x.size(2); val w = x.size(3)
        val imgLen = h * w
        val condEntry = cond.first()
        val condOnDev = if (condEntry.cond.device == device && condEntry.cond.dtype == computeDtype) {
            condEntry.cond
        } else {
            condEntry.cond.to(device = device, dtype = computeDtype)
        }
        val context = if (condOnDev.size(0) < b) condOnDev.repeat(b, 1L, 1L) else condOnDev
        val textLen = context.size(1)

        val pe = getOrBuildMossRope4D(h.toInt(), w.toInt(), textLen.toInt(), device)

        // Timestep embedding & shared block/head modulations (computed once for B=1 and broadcast across CFG!)
        val tEmb = fluxTimestepEmbedding(modelSampling.timestep(sigma), 1, device)
        val vec = weights.linear("time_embedding.2", weights.linear("time_embedding.0", tEmb, device, computeDtype).silu(), device, computeDtype)
        val mod = weights.linear("shared_block_modulation", vec, device, computeDtype)
            .reshape(1, 6, 1, dim.toLong())
            .chunk(6, dim = 1)
            .map { it.squeeze(1).contiguous() } // 6 x [1, 1, 3072]
        val headMod = weights.linear("video_head_modulation", vec, device, computeDtype)
            .reshape(1, 2, 1, dim.toLong())
            .chunk(2, dim = 1)
            .map { it.squeeze(1).contiguous() }
        val headShift = headMod[0]
        val headScale = headMod[1]

        // Embed text (usually precomputed in prepareConditioning!) & image tokens -> [B, H*W + textLen, 3072]
        val txt = if (condEntry.metadata["moss_text_embedded"] == true) {
            context
        } else {
            val textPe = pe.slice(1, imgLen, imgLen + textLen)
            runTextEmbedder(context, textPe, device)
        }
        val imgIn = x.to(device = device, dtype = computeDtype)
            .reshape(b, latentChannels.toLong(), imgLen)
            .transpose(1, 2)
        val img = weights.linear("video_embedder", imgIn, device, computeDtype)
        var seq = Tensor.cat(listOf(img, txt), dim = 1)
        seq = TransformerBlockContext.onBoundary(0, numLayers, seq, tokenStart = 0L, tokenEnd = imgLen, patchSize = 1)

        // 42 single-stream transformer blocks (fused RMS-AdaLN + strided RMS+RoPE + fused SiTU+ConvRot256 + in-place residuals!)
        for (i in 0 until numLayers) {
            val bp = "layers.$i"
            weights.withLayerOnDevice("$bp.", device) {
                tensorScope {
                    val y1 = modulatedRmsNorm(seq, "$bp.norm1.weight", mod[1], mod[0], device)
                    val (q, k, v) = if (fusedQkv) {
                        weights.linear("$bp.proj.qkv", y1, device, computeDtype).chunk(3, dim = -1)
                    } else {
                        weights.linearMulti(listOf("$bp.proj.q", "$bp.proj.k", "$bp.proj.v"), y1, device, computeDtype)
                    }
                    val attn = runAttention(q, k, v, "$bp.q_norm.weight", "$bp.k_norm.weight", pe, device)
                    seq.addcmulInplace(mod[2], weights.linear("$bp.proj.o", attn, device, computeDtype))

                    val y2 = modulatedRmsNorm(seq, "$bp.norm2.weight", mod[4], mod[3], device)
                    val upGate = weights.linear("$bp.proj.ffn_up_gate", y2, device, computeDtype)
                    val mlpOut = weights.linear("$bp.proj.ffn_down", upGate, device, computeDtype, inputAct = 3)
                    seq.addcmulInplace(mod[5], mlpOut)
                }
            }
            seq = TransformerBlockContext.onBoundary(i + 1, numLayers, seq, tokenStart = 0L, tokenEnd = imgLen, patchSize = 1)
        }

        // Final head on image tokens only -> [B, 128, H, W]
        val imgSeq = seq.slice(1, 0, imgLen)
        val normedFinal = modulatedRmsNorm(imgSeq, "final_norm_video.weight", headScale, headShift, device)
        val outTokens = weights.linear("final_linear_video", normedFinal, device, computeDtype)
        outTokens.transpose(1, 2).contiguous().reshape(b, latentChannels.toLong(), h, w)
    }
}
