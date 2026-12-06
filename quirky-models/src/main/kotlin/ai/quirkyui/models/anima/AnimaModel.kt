package ai.quirkyui.models.anima

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlin.math.ln
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch Anima Diffusion Transformer (`Anima(MiniTrainDIT)` + `LLMAdapter`)
 * matching ComfyUI `comfy/ldm/anima/model.py` and `comfy/ldm/cosmos/predict2.py`.
 *
 * Architecture (`anima-base-v1.0.safetensors`):
 * - LLMAdapter: 6 blocks, dim=1024, 16 heads, head_dim=64, 1D RoPE (theta=10000), T5-XXL vocab 32128 -> 512 tokens
 * - MiniTrainDIT: 28 blocks, model_channels=2048, 16 heads, head_dim=128, AdaLN-LoRA (dim=256)
 * - PatchEmbed: 16 latent channels + 1 padding mask channel = 17, spatial patch 2x2, temporal patch 1
 * - 3D VideoRoPE: dim_h=42, dim_w=42, dim_t=44, h/w extrapolation ratio = 4.0
 * - Sampling: ModelSamplingDiscreteFlow(shift=3.0, multiplier=1.0), Wan21 16ch latent format
 */
class AnimaModel(
    val weights: WeightStore,
    val prefix: String = "net.",
    val numBlocks: Int = 28,
    val modelChannels: Int = 2048,
    val numHeads: Int = 16,
    override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 3.0f, multiplier = 1.0f),
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Anima DiT",
) : DiffusionModel {

    override val latentFormat: LatentFormat = LatentFormat.Wan21
    override val supportsBatchedCfg: Boolean get() = true
    override val weightStore: WeightStore get() = weights

    private val headDim = modelChannels / numHeads // 128
    private val patchSpatial = 2
    private val patchTemporal = 1

    private data class RopeCacheKey(val t: Int, val h: Int, val w: Int, val device: Device)
    private val ropeCacheLock = Any()
    private val ropeCache = LinkedHashMap<RopeCacheKey, Tensor>()
    private val timestepFreqsCache = LinkedHashMap<Device, Tensor>()

    init {
        weights.onReleaseDeviceResources { clearDeviceCaches() }
    }

    private fun clearDeviceCaches() {
        synchronized(ropeCacheLock) {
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

    private fun k(sub: String): String = "$prefix$sub"

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_400_000_000L)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        AnimaModel(weights, prefix, numBlocks, modelChannels, numHeads, newSampling, computeDtype, name)

    // ==================== LLMAdapter (Qwen3 hidden + T5 IDs -> 512x1024 context) ====================

    private fun adapterRopeCosSin(seqLen: Int, headDim: Int, device: Device, dtype: DType): Pair<Tensor, Tensor> = tensorScope {
        val half = headDim / 2
        val invFreq = FloatArray(half) { i ->
            (1.0 / 10000.0.pow((2.0 * i) / headDim.toDouble())).toFloat()
        }
        val pos = Tensor.arange(seqLen.toLong(), dtype = DType.FLOAT32, device = device).unsqueeze(1)
        val freq = Tensor.fromFloatArray(invFreq, 1L, half.toLong()).to(device)
        val angles = pos * freq
        val emb = Tensor.cat(listOf(angles, angles), dim = -1)
        Pair(
            emb.cos().unsqueeze(0).unsqueeze(0).to(dtype = dtype),
            emb.sin().unsqueeze(0).unsqueeze(0).to(dtype = dtype),
        )
    }

    private fun applyAdapterRope(x: Tensor, cos: Tensor, sin: Tensor): Tensor = tensorScope {
        val half = x.size(-1) / 2
        val x1 = x.slice(-1, 0, half)
        val x2 = x.slice(-1, half, half * 2)
        x * cos + Tensor.cat(listOf(-x2, x1), dim = -1) * sin
    }

    private fun adapterAttention(
        bp: String,
        x: Tensor,
        context: Tensor?,
        cosQ: Tensor,
        sinQ: Tensor,
        cosK: Tensor,
        sinK: Tensor,
        device: Device,
    ): Tensor = tensorScope {
        val ctx = context ?: x
        val b = x.size(0); val lenQ = x.size(1); val lenK = ctx.size(1)
        val nHeads = 16L; val hDim = 64L

        val q = x.linear(weights.weight("$bp.q_proj.weight", device, computeDtype))
            .reshape(b, lenQ, nHeads, hDim)
            .rmsNorm(weights.weight("$bp.q_norm.weight", device, computeDtype), 1e-6)
            .transpose(1, 2)
        val kT = ctx.linear(weights.weight("$bp.k_proj.weight", device, computeDtype))
            .reshape(b, lenK, nHeads, hDim)
            .rmsNorm(weights.weight("$bp.k_norm.weight", device, computeDtype), 1e-6)
            .transpose(1, 2)
        val v = ctx.linear(weights.weight("$bp.v_proj.weight", device, computeDtype))
            .reshape(b, lenK, nHeads, hDim)
            .transpose(1, 2)

        val qR = applyAdapterRope(q, cosQ, sinQ)
        val kR = applyAdapterRope(kT, cosK, sinK)

        val attn = Tensor.sdpa(qR, kR, v).transpose(1, 2).contiguous().reshape(b, lenQ, nHeads * hDim)
        attn.linear(weights.weight("$bp.o_proj.weight", device, computeDtype))
    }

    fun preprocessTextEmbeds(
        qwenHidden: Tensor,
        t5Ids: Tensor,
        t5Weights: Tensor?,
        device: Device,
    ): Tensor = tensorScope {
        val ap = k("llm_adapter")
        val ctx = qwenHidden.to(device = device, dtype = computeDtype)
        val ids = if (t5Ids.ndim == 1) t5Ids.unsqueeze(0) else t5Ids
        val idsDev = ids.to(device = device, dtype = DType.INT64)

        var x = Tensor.embedding(weights.weight("$ap.embed.weight", device, computeDtype), idsDev)
        val (cosTgt, sinTgt) = adapterRopeCosSin(x.size(1).toInt(), 64, device, computeDtype)
        val (cosSrc, sinSrc) = adapterRopeCosSin(ctx.size(1).toInt(), 64, device, computeDtype)

        for (i in 0 until 6) {
            x = tensorScope {
                val bp = "$ap.blocks.$i"
                val n1 = x.rmsNorm(weights.weight("$bp.norm_self_attn.weight", device, computeDtype), 1e-6)
                val x1 = x + adapterAttention("$bp.self_attn", n1, null, cosTgt, sinTgt, cosTgt, sinTgt, device)

                val n2 = x1.rmsNorm(weights.weight("$bp.norm_cross_attn.weight", device, computeDtype), 1e-6)
                val x2 = x1 + adapterAttention("$bp.cross_attn", n2, ctx, cosTgt, sinTgt, cosSrc, sinSrc, device)

                val n3 = x2.rmsNorm(weights.weight("$bp.norm_mlp.weight", device, computeDtype), 1e-6)
                val mlp1 = n3.linear(
                    weights.weight("$bp.mlp.0.weight", device, computeDtype),
                    weights.opt("$bp.mlp.0.bias")?.to(device, computeDtype),
                ).gelu(approximate = false)
                val mlp2 = mlp1.linear(
                    weights.weight("$bp.mlp.2.weight", device, computeDtype),
                    weights.opt("$bp.mlp.2.bias")?.to(device, computeDtype),
                )
                x2 + mlp2
            }
        }

        var out = x.linear(
            weights.weight("$ap.out_proj.weight", device, computeDtype),
            weights.opt("$ap.out_proj.bias")?.to(device, computeDtype),
        ).rmsNorm(weights.weight("$ap.norm.weight", device, computeDtype), 1e-6)

        if (t5Weights != null) {
            val w = if (t5Weights.ndim == 1) t5Weights.unsqueeze(0).unsqueeze(-1) else t5Weights
            out = out * w.to(device = device, dtype = computeDtype)
        }
        val seqLen = out.size(1)
        if (seqLen < 512L) {
            out = out.pad(longArrayOf(0, 0, 0, 512L - seqLen), mode = "constant", value = 0.0)
        }
        out
    }

    override fun prepareConditioning(cond: Conditioning, device: Device): Conditioning {
        prepareForInference(device)
        return cond.map { entry ->
            val t5Ids = entry.metadata["t5xxl_ids"] as? Tensor
            if (t5Ids != null && entry.metadata["anima_preprocessed"] != true) {
                val t5Weights = entry.metadata["t5xxl_weights"] as? Tensor
                val processed = untrackedScope {
                    preprocessTextEmbeds(entry.cond, t5Ids, t5Weights, device).cpu()
                }
                val newMeta = LinkedHashMap<String, Any?>(entry.metadata)
                newMeta["anima_preprocessed"] = true
                ConditioningEntry(cond = processed, metadata = newMeta)
            } else entry
        }
    }

    // ==================== 3D VideoRoPE (Cosmos Predict2 exact) ====================

    private fun buildVideoRope3D(t: Int, h: Int, w: Int, device: Device): Tensor = tensorScope {
        val dimH = (headDim / 6) * 2 // 42
        val dimW = dimH              // 42
        val dimT = headDim - 2 * dimH // 44
        val halfH = dimH / 2 // 21
        val halfW = dimW / 2 // 21
        val halfT = dimT / 2 // 22

        val hNtk = 4.0.pow(dimH.toDouble() / (dimH - 2).toDouble())
        val wNtk = 4.0.pow(dimW.toDouble() / (dimW - 2).toDouble())
        val tNtk = 1.0
        val hTheta = 10000.0 * hNtk
        val wTheta = 10000.0 * wNtk
        val tTheta = 10000.0 * tNtk

        val hFreqs = FloatArray(halfH) { i -> (1.0 / hTheta.pow((2.0 * i) / dimH.toDouble())).toFloat() }
        val wFreqs = FloatArray(halfW) { i -> (1.0 / wTheta.pow((2.0 * i) / dimW.toDouble())).toFloat() }
        val tFreqs = FloatArray(halfT) { i -> (1.0 / tTheta.pow((2.0 * i) / dimT.toDouble())).toFloat() }

        fun axisMatrices(len: Int, freqs: FloatArray): Tensor {
            val seq = Tensor.arange(len.toLong(), dtype = DType.FLOAT32, device = device)
            val f = Tensor.fromFloatArray(freqs, freqs.size.toLong()).to(device)
            val ang = Tensor.outer(seq, f) // [len, half]
            val c = ang.cos()
            val s = ang.sin()
            // [len, half, 4] -> [cos, -sin, sin, cos]
            return Tensor.stack(listOf(c, -s, s, c), dim = -1)
        }

        val embT = axisMatrices(t, tFreqs).reshape(t.toLong(), 1, 1, halfT.toLong(), 4).expand(t.toLong(), h.toLong(), w.toLong(), halfT.toLong(), 4)
        val embH = axisMatrices(h, hFreqs).reshape(1, h.toLong(), 1, halfH.toLong(), 4).expand(t.toLong(), h.toLong(), w.toLong(), halfH.toLong(), 4)
        val embW = axisMatrices(w, wFreqs).reshape(1, 1, w.toLong(), halfW.toLong(), 4).expand(t.toLong(), h.toLong(), w.toLong(), halfW.toLong(), 4)

        val full = Tensor.cat(listOf(embT, embH, embW), dim = -2) // [T, H, W, 64, 4]
        val l = (t * h * w).toLong()
        // Shape [1, L, 1, headDim/2, 2, 2] matching [B, L, H, D]
        full.reshape(1, l, 1, (headDim / 2).toLong(), 2, 2).contiguous()
    }

    private fun getOrBuildVideoRope3D(t: Int, h: Int, w: Int, device: Device): Tensor {
        val key = RopeCacheKey(t, h, w, device)
        synchronized(ropeCacheLock) {
            ropeCache[key]?.let { if (!it.isClosed) return it }
            val built = untrackedScope { buildVideoRope3D(t, h, w, device) }
            if (ropeCache.size >= 4) {
                val oldestKey = ropeCache.keys.first()
                ropeCache.remove(oldestKey)?.let { if (!it.isClosed) it.close() }
            }
            ropeCache[key] = built
            return built
        }
    }

    // ==================== MiniTrainDIT Timesteps & Blocks ====================

    private fun getTimestepFreqs(device: Device): Tensor = synchronized(ropeCacheLock) {
        timestepFreqsCache[device]?.let { if (!it.isClosed) return it }
        val half = modelChannels / 2
        val freqs = FloatArray(half) { i ->
            kotlin.math.exp(-ln(10000.0) * i.toDouble() / half.toDouble()).toFloat()
        }
        val t = untrackedScope { Tensor.fromFloatArray(freqs, 1L, half.toLong()).to(device) }
        timestepFreqsCache[device] = t
        t
    }

    private fun cosmosTimesteps(timestepsBT: FloatArray, b: Int, t: Int, device: Device): Tensor = tensorScope {
        val ts = CudaGraphCaptureContext.scalarTimestepOnGpu(b * t)
            ?: Tensor.fromFloatArray(timestepsBT, (b * t).toLong(), 1L).to(device)
        val fr = getTimestepFreqs(device)
        val emb = ts * fr
        Tensor.cat(listOf(emb.cos(), emb.sin()), dim = -1).reshape(b.toLong(), t.toLong(), modelChannels.toLong()).to(dtype = computeDtype)
    }

    private fun adalnMod(bp: String, emb: Tensor, adalnLora: Tensor, chunks: Int, device: Device): List<Tensor> = tensorScope {
        val m1 = weights.linear("$bp.1", emb.silu(), device, computeDtype)
        val m = weights.linear("$bp.2", m1, device, computeDtype)
        val combined = if (chunks == 2) {
            m + adalnLora.slice(-1, 0, (2 * modelChannels).toLong())
        } else {
            m + adalnLora
        }
        val parts = combined.chunk(chunks, dim = -1)
        parts.map { it.unsqueeze(2).unsqueeze(3) } // [B, T, 1, 1, D]
    }

    private fun ditAttention(
        bp: String,
        x: Tensor,          // [B, L, D]
        context: Tensor?,   // [B, M, C] or null for self-attn
        ropeEmb: Tensor?,   // [1, L, 1, headDim/2, 2, 2]
        device: Device,
    ): Tensor = tensorScope {
        val isSelf = context == null
        val ctx = context ?: x
        val b = x.size(0); val lenQ = x.size(1); val lenK = ctx.size(1)
        val nH = numHeads.toLong(); val hD = headDim.toLong()

        val qRaw: Tensor
        val kRaw: Tensor
        val vRaw: Tensor
        if (isSelf) {
            val qkv = weights.linearMulti(listOf("$bp.q_proj", "$bp.k_proj", "$bp.v_proj"), x, device, computeDtype)
            qRaw = qkv[0]; kRaw = qkv[1]; vRaw = qkv[2]
        } else {
            qRaw = weights.linear("$bp.q_proj", x, device, computeDtype)
            val kv = weights.linearMulti(listOf("$bp.k_proj", "$bp.v_proj"), ctx, device, computeDtype)
            kRaw = kv[0]; vRaw = kv[1]
        }

        val q: Tensor
        val kT: Tensor
        if (isSelf && ropeEmb != null) {
            val (qFused, kFused) = Tensor.rmsRopeSplitHalfQK(
                q = qRaw.reshape(b, lenQ, nH, hD),
                k = kRaw.reshape(b, lenK, nH, hD),
                qWeight = weights.weight("$bp.q_norm.weight", device, computeDtype),
                kWeight = weights.weight("$bp.k_norm.weight", device, computeDtype),
                freqsCis = ropeEmb,
                eps = 1e-6,
            )
            q = qFused
            kT = kFused
        } else {
            q = qRaw.reshape(b, lenQ, nH, hD)
                .rmsNorm(weights.weight("$bp.q_norm.weight", device, computeDtype), 1e-6)
            kT = kRaw.reshape(b, lenK, nH, hD)
                .rmsNorm(weights.weight("$bp.k_norm.weight", device, computeDtype), 1e-6)
        }
        val v = vRaw.reshape(b, lenK, nH, hD)

        val attn = Tensor.sdpa(q.transpose(1, 2), kT.transpose(1, 2), v.transpose(1, 2))
            .transpose(1, 2).contiguous().reshape(b, lenQ, nH * hD)
        weights.linear("$bp.output_proj", attn, device, computeDtype)
    }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = tensorScope {
        val x5d = if (x.ndim == 4) x.unsqueeze(2) else x // [B, 16, T, H, W]
        val origB = x5d.size(0)
        val origT = x5d.size(2)
        val origH = x5d.size(3)
        val origW = x5d.size(4)

        // Pad spatial dims to multiples of patchSpatial=2 if needed
        val padH = ((patchSpatial - (origH % patchSpatial)) % patchSpatial)
        val padW = ((patchSpatial - (origW % patchSpatial)) % patchSpatial)
        var xIn = x5d.to(device = device, dtype = computeDtype)
        if (padH > 0 || padW > 0) {
            xIn = xIn.pad(longArrayOf(0, padW, 0, padH), mode = "constant", value = 0.0)
        }
        val b = xIn.size(0); val t = xIn.size(2); val h = xIn.size(3); val w = xIn.size(4)

        // Concat zero padding mask channel -> [B, 17, T, H, W]
        val padMask = Tensor.zeros(b, 1, t, h, w, dtype = computeDtype, device = device)
        val xCat = Tensor.cat(listOf(xIn, padMask), dim = 1)
        val cIn = xCat.size(1) // 17
        val pH = h / patchSpatial
        val pW = w / patchSpatial

        // PatchEmbed: "b c (t 1) (ph 2) (pw 2) -> b t ph pw (c 1 2 2)"
        val patched = xCat
            .reshape(b, cIn, t, pH, patchSpatial.toLong(), pW, patchSpatial.toLong())
            .permute(0, 2, 3, 5, 1, 4, 6)
            .contiguous()
            .reshape(b, t, pH, pW, cIn * patchSpatial * patchSpatial)
        var hidden = patched.linear(weights.weight(k("x_embedder.proj.1.weight"), device, computeDtype))

        val ropeEmb = getOrBuildVideoRope3D(t.toInt(), pH.toInt(), pW.toInt(), device)

        // Timesteps & AdaLN-LoRA (multiplier=1.0 -> timestep = sigma).
        // When t == 1 (images), all batch elements share the exact same scalar sigma, so compute B=1 and broadcast!
        val tVal = modelSampling.timestep(sigma)
        val bTs = if (t == 1L) 1 else b.toInt()
        val rawTEmb = cosmosTimesteps(FloatArray((bTs * t.toInt())) { tVal }, bTs, t.toInt(), device)
        val adalnLora = rawTEmb
            .linear(weights.weight(k("t_embedder.1.linear_1.weight"), device, computeDtype))
            .silu()
            .linear(weights.weight(k("t_embedder.1.linear_2.weight"), device, computeDtype))
        val tEmb = rawTEmb.rmsNorm(weights.weight(k("t_embedding_norm.weight"), device, computeDtype), 1e-6)

        val condEntry = cond.first()
        var context = if (condEntry.metadata["anima_preprocessed"] == true) {
            if (condEntry.cond.device == device && condEntry.cond.dtype == computeDtype) {
                condEntry.cond
            } else {
                condEntry.cond.to(device = device, dtype = computeDtype)
            }
        } else {
            val t5Ids = condEntry.metadata["t5xxl_ids"] as? Tensor
            if (t5Ids != null) {
                preprocessTextEmbeds(condEntry.cond, t5Ids, condEntry.metadata["t5xxl_weights"] as? Tensor, device)
            } else {
                condEntry.cond.to(device = device, dtype = computeDtype)
            }
        }
        if (context.size(0) < b) {
            context = context.repeat(b, 1L, 1L)
        }

        val seqLen = t * pH * pW
        hidden = TransformerBlockContext.onBoundary(0, numBlocks, hidden, patchSize = patchSpatial)

        for (blockIdx in 0 until numBlocks) {
            val bp = k("blocks.$blockIdx")
            weights.withLayerOnDevice("$bp.", device) {
                tensorScope {
                    val (sSelf, scSelf, gSelf) = adalnMod("$bp.adaln_modulation_self_attn", tEmb, adalnLora, 3, device)
                    val (sCross, scCross, gCross) = adalnMod("$bp.adaln_modulation_cross_attn", tEmb, adalnLora, 3, device)
                    val (sMlp, scMlp, gMlp) = adalnMod("$bp.adaln_modulation_mlp", tEmb, adalnLora, 3, device)

                    // 1. Self-attention (fused AdaLN + shared QKV ConvRot quant + fused RMSNorm+RoPE + in-place residual)
                    val norm1 = hidden.adaLayerNorm(scSelf, sSelf, eps = 1e-6)
                    val saOut = ditAttention("$bp.self_attn", norm1.reshape(b, seqLen, modelChannels.toLong()), null, ropeEmb, device)
                        .reshape(b, t, pH, pW, modelChannels.toLong())
                    hidden.addcmulInplace(gSelf, saOut)

                    // 2. Cross-attention (fused AdaLN + shared KV ConvRot quant + in-place residual)
                    val norm2 = hidden.adaLayerNorm(scCross, sCross, eps = 1e-6)
                    val caOut = ditAttention("$bp.cross_attn", norm2.reshape(b, seqLen, modelChannels.toLong()), context, null, device)
                        .reshape(b, t, pH, pW, modelChannels.toLong())
                    hidden.addcmulInplace(gCross, caOut)

                    // 3. GPT2 FeedForward (fused AdaLN + fused GELU inside layer2 ConvRot quant + in-place residual!)
                    val norm3 = hidden.adaLayerNorm(scMlp, sMlp, eps = 1e-6)
                    val mlpRaw = weights.linear("$bp.mlp.layer1", norm3, device, computeDtype)
                    val mlpOut = weights.linear("$bp.mlp.layer2", mlpRaw, device, computeDtype, inputAct = 1)
                    hidden.addcmulInplace(gMlp, mlpOut)
                }
            }
            hidden = TransformerBlockContext.onBoundary(blockIdx + 1, numBlocks, hidden, patchSize = patchSpatial)
        }

        // FinalLayer
        val (sFinal, scFinal) = adalnMod(k("final_layer.adaln_modulation"), tEmb, adalnLora, 2, device)
        val normFinal = hidden.adaLayerNorm(scFinal, sFinal, eps = 1e-6)
        val projOut = normFinal.linear(weights.weight(k("final_layer.linear.weight"), device, computeDtype))

        // Unpatchify: "B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)"
        val outC = 16L
        val unpatched = projOut
            .reshape(b, t, pH, pW, patchSpatial.toLong(), patchSpatial.toLong(), patchTemporal.toLong(), outC)
            .permute(0, 7, 1, 6, 2, 4, 3, 5)
            .contiguous()
            .reshape(b, outC, t * patchTemporal, pH * patchSpatial, pW * patchSpatial)

        val cropped = if (padH > 0 || padW > 0) {
            unpatched.slice(3, 0, origH).slice(4, 0, origW)
        } else unpatched

        if (x.ndim == 4) cropped.select(2, 0) else cropped
    }
}
