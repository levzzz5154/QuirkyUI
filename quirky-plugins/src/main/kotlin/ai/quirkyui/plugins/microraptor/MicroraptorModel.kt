package ai.quirkyui.plugins.microraptor

import ai.quirkyui.core.Conditioning
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

/** 67-channel 16x spatial downscale latent format for Microraptor Stage 1 (Planner). */
object PlanLatentFormat : LatentFormat() {
    override val latentChannels: Int = 67
    override val latentDimensions: Int = 2
    override val spatialDownscaleRatio: Int = 16

    override fun processIn(latent: Tensor): Tensor = latent.clone()
    override fun processOut(latent: Tensor): Tensor = latent.clone()
}

/** 96-channel 16x spatial downscale latent format for Microraptor Stage 2 & DiNAC3 VAE. */
object Dinac3LatentFormat : LatentFormat() {
    override val latentChannels: Int = 96
    override val latentDimensions: Int = 2
    override val spatialDownscaleRatio: Int = 16

    override fun processIn(latent: Tensor): Tensor = latent.clone()
    override fun processOut(latent: Tensor): Tensor = latent.clone()
}

/**
 * Pure Kotlin + QuirkyTorch Microraptor DiT implementing BOTH:
 * - **Stage 1 Planner** (`split=(3,12,3)`, 67ch plan latent, text_dim=640, 2-layer `TextRefiner`,
 *   cross-attention on even blocks with learnable FP32 `cross_null` + `(text:weight)` logit bias, `shift=4.0`)
 * - **Stage 2 SecondStage** (`split=(2,12,2)`, 96ch DiNAC3 latent + 67ch `reference_latents` plan concat, `shift=2.0`)
 *
 * Uses **Path-Drop Guidance**: when `isNegative == true`, skips the middle blocks (`enc <= i < enc + mid`)
 * and the `mid_out` residual, matching `microraptor_comfyui_custom_node/model.py` bit-for-bit.
 */
class MicroraptorModel(
    val weights: WeightStore,
    val isPlanner: Boolean,
    val width: Int,
    val heads: Int,
    val split: Triple<Int, Int, Int>,
    val inChannels: Int,
    val outChannels: Int,
    val textDim: Int,
    val refinerLayers: Int,
    override val modelSampling: ModelSampling,
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = if (isPlanner) "Microraptor Planner" else "Microraptor Second Stage",
) : DiffusionModel {

    override val latentFormat: LatentFormat = if (isPlanner) PlanLatentFormat else Dinac3LatentFormat
    override val weightStore: WeightStore get() = weights
    private val headDim: Int = width / heads

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 1_500_000_000L)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        MicroraptorModel(weights, isPlanner, width, heads, split, inChannels, outChannels, textDim, refinerLayers, newSampling, computeDtype, name)

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel =
        MicroraptorModel(newWeights, isPlanner, width, heads, split, inChannels, outChannels, textDim, refinerLayers, modelSampling, computeDtype, "$name$suffix")

    /** Affine-free fp32 RMSNorm (keeps output in fp32 matching `rms_norm(x)` in `model.py`). */
    private fun rmsNormFp32(x: Tensor): Tensor = x.float32().rmsNorm(weight = null, eps = 1e-6)

    private fun modulatedNorm(x: Tensor, scale: Tensor, shift: Tensor): Tensor = tensorScope {
        (rmsNormFp32(x) * (scale.float32() + 1.0) + shift.float32()).to(dtype = x.dtype)
    }

    /** `timestep_embedding(t, dim=256, max_period=10000, time_factor=1.0)` matching Flux/Microraptor. */
    private fun timestepEmbedding(tVal: Float, batchSize: Int, device: Device): Tensor = tensorScope {
        val half = 128
        val freqs = FloatArray(half) { i ->
            exp(-ln(10000.0) * i.toDouble() / half.toDouble()).toFloat()
        }
        val ts = Tensor.fromFloatArray(FloatArray(batchSize) { tVal }, batchSize.toLong(), 1L).to(device)
        val fr = Tensor.fromFloatArray(freqs, 1L, half.toLong()).to(device)
        val args = ts * fr
        Tensor.cat(listOf(args.cos(), args.sin()), dim = -1).to(dtype = computeDtype)
    }

    /**
     * Axial 2D split-half RoPE matrix matching `rope_matrix(h, w, head_dim, device).transpose(1, 2)`
     * -> `[1, h*w, 1, head_dim/2, 2, 2]` (float32).
     */
    private fun buildRopeMatrix(h: Int, w: Int, device: Device): Tensor = tensorScope {
        val qDim = headDim / 4
        val freqs = FloatArray(qDim) { i ->
            (1.0 / 10000.0.pow(i.toDouble() / qDim.toDouble())).toFloat()
        }
        val n = h * w
        val ys = FloatArray(n)
        val xs = FloatArray(n)
        var idx = 0
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                ys[idx] = yy.toFloat()
                xs[idx] = xx.toFloat()
                idx++
            }
        }
        val fT = Tensor.fromFloatArray(freqs, 1L, qDim.toLong()).to(device)
        val yT = Tensor.fromFloatArray(ys, n.toLong(), 1L).to(device) * fT
        val xT = Tensor.fromFloatArray(xs, n.toLong(), 1L).to(device) * fT
        val angles = Tensor.cat(listOf(yT, xT), dim = 1) // [N, headDim/2]
        val c = angles.cos()
        val s = angles.sin()
        // Shape [1, N, 1, headDim/2, 2, 2] matching [B, L, heads, headDim]
        Tensor.stack(listOf(c, -s, s, c), dim = -1).reshape(1L, n.toLong(), 1L, (headDim / 2).toLong(), 2L, 2L)
    }

    private fun runSwiGlu(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val parts = weights.linear("$prefix.w12", x, device, computeDtype).chunk(2, dim = -1)
        val act = parts[0].silu() * parts[1]
        weights.linear("$prefix.w3", act, device, computeDtype)
    }

    /**
     * Exact port of `DiT.read_text(context, attention_mask, emphasis)`:
     * returns `(refinedText [B,L,W], crossAttnBias [B,1,1,L+1], pooledCond [B,W])`.
     */
    private fun readText(
        context: Tensor,
        attentionMask: Tensor?,
        emphasis: Tensor?,
        device: Device,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val ctx = context.to(device = device, dtype = computeDtype)
        val b = ctx.size(0).toInt()
        val l = ctx.size(1).toInt()

        val maskFloatArr: FloatArray = if (attentionMask != null) {
            attentionMask.float32().cpu().toFloatArray()
        } else {
            FloatArray(b * l) { 1.0f }
        }
        val emphFloatArr: FloatArray = if (emphasis != null) {
            emphasis.float32().cpu().toFloatArray()
        } else {
            FloatArray(b * l) { 0.0f }
        }

        // Seen mask [B, L, 1] for pooled average
        val seenVals = FloatArray(b * l) { i -> if (maskFloatArr[i] > 0.5f) 1.0f else 0.0f }
        val seenT = Tensor.fromFloatArray(seenVals, b.toLong(), l.toLong(), 1L).to(device)
        val denom = seenT.sum(longArrayOf(1), keepDim = false).clamp(min = 1.0) // [B, 1]
        val pooledRaw = (ctx.float32() * seenT).sum(longArrayOf(1), keepDim = false) / denom // [B, textDim]
        val pooledNormed = rmsNormFp32(pooledRaw).to(dtype = computeDtype)
        val p1 = weights.linear("pool_mlp.0", pooledNormed, device, computeDtype).silu()
        val pooledCond = weights.linear("pool_mlp.2", p1, device, computeDtype)

        // Refiner self-attention additive mask [B, 1, L, L]: token i sees token j iff mask[j] || i == j
        val seeArr = FloatArray(b * l * l)
        for (bi in 0 until b) {
            val baseM = bi * l
            val baseS = bi * l * l
            for (qi in 0 until l) {
                val row = baseS + qi * l
                for (ki in 0 until l) {
                    val visible = (maskFloatArr[baseM + ki] > 0.5f) || (qi == ki)
                    seeArr[row + ki] = if (visible) 0.0f else Float.NEGATIVE_INFINITY
                }
            }
        }
        val seeMask = Tensor.fromFloatArray(seeArr, b.toLong(), 1L, l.toLong(), l.toLong())
            .to(device = device, dtype = computeDtype)

        // Cross-attention bias [B, 1, 1, L + 1]: slot 0 is null token (bias 0.0), slots 1..L are emphasis or -inf if masked
        val biasArr = FloatArray(b * (l + 1))
        for (bi in 0 until b) {
            biasArr[bi * (l + 1)] = 0.0f
            for (ki in 0 until l) {
                val visible = maskFloatArr[bi * l + ki] > 0.5f
                biasArr[bi * (l + 1) + 1 + ki] = if (visible) emphFloatArr[bi * l + ki] else Float.NEGATIVE_INFINITY
            }
        }
        val crossBias = Tensor.fromFloatArray(biasArr, b.toLong(), 1L, 1L, (l + 1).toLong())
            .to(device = device, dtype = computeDtype)

        var text = weights.linear("text_in", ctx, device, computeDtype)
        for (ri in 0 until refinerLayers) {
            val rp = "refiner.layers.$ri"
            text = tensorScope {
                val h = rmsNormFp32(text).to(dtype = computeDtype)
                val qkv = weights.linear("$rp.qkv", h, device, computeDtype)
                    .reshape(b.toLong(), l.toLong(), 3L, heads.toLong(), headDim.toLong())
                val q = rmsNormFp32(qkv.select(2, 0).transpose(1, 2)).to(dtype = computeDtype)
                val k = rmsNormFp32(qkv.select(2, 1).transpose(1, 2)).to(dtype = computeDtype)
                val v = qkv.select(2, 2).transpose(1, 2)
                val attn = Tensor.sdpa(q, k, v, attnMask = seeMask, isCausal = false)
                    .transpose(1, 2).contiguous().reshape(b.toLong(), l.toLong(), width.toLong())
                val x1 = text + weights.linear("$rp.proj", attn, device, computeDtype)
                x1 + runSwiGlu(rp, rmsNormFp32(x1).to(dtype = computeDtype), device)
            }
        }

        val refinedText = rmsNormFp32(text).to(dtype = computeDtype)
        Triple(refinedText.detachFromScope(), crossBias.detachFromScope(), pooledCond.detachFromScope())
    }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor =
        forward(x, sigma, cond, device, isNegative = false)

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor = tensorScope {
        val entry = cond.firstOrNull() ?: error("Microraptor requires at least one ConditioningEntry")
        val b = x.size(0)
        val hDim = x.size(2).toInt()
        val wDim = x.size(3).toInt()
        val seqLen = (hDim * wDim).toLong()

        // Second Stage concatenates Stage 1's 67-ch plan from `reference_latents` along dim=1
        val xIn: Tensor = if (!isPlanner) {
            @Suppress("UNCHECKED_CAST")
            val refs = entry.metadata["reference_latents"] as? List<Tensor>
                ?: error("Microraptor Second Stage needs the Planner's output: connect it with a ReferenceLatent node.")
            var plan = refs.last().to(device = device, dtype = computeDtype)
            if (plan.ndim == 5) plan = plan.select(2, 0)
            if (plan.size(-2).toInt() != hDim || plan.size(-1).toInt() != wDim) {
                plan = plan.float32().interpolate2d(hDim.toLong(), wDim.toLong(), mode = "bilinear").to(dtype = computeDtype)
            }
            if (plan.size(0) != b) {
                plan = plan.expand(b, plan.size(1), hDim.toLong(), wDim.toLong()).contiguous()
            }
            Tensor.cat(listOf(x.to(device = device, dtype = computeDtype), plan), dim = 1)
        } else {
            x.to(device = device, dtype = computeDtype)
        }

        // Input projection: [B, C, H, W] -> [B, H*W, W_dim]
        var h = weights.linear(
            "inp",
            xIn.reshape(b, xIn.size(1), seqLen).transpose(1, 2),
            device,
            computeDtype,
        )

        // Timestep MLP (multiplier=1000 from ModelSamplingDiscreteFlow, time_factor=1.0)
        val tVal = modelSampling.timestep(sigma)
        val tEmb = timestepEmbedding(tVal, b.toInt(), device)
        val t1 = weights.linear("t_mlp.0", tEmb, device, computeDtype).silu()
        var c = weights.linear("t_mlp.2", t1, device, computeDtype)

        var text: Tensor? = null
        var bias: Tensor? = null
        if (textDim > 0) {
            val (refined, crossBias, pooled) = readText(
                context = entry.cond,
                attentionMask = entry.metadata["attention_mask"] as? Tensor,
                emphasis = entry.metadata["emphasis"] as? Tensor,
                device = device,
            )
            text = refined
            bias = crossBias
            c = c + pooled
        }

        val mod = weights.linear("shared_mod", c.silu(), device, computeDtype) // [B, 6*width]
        val rope = buildRopeMatrix(hDim, wDim, device) // [1, L, 1, headDim/2, 2, 2]

        val (enc, mid, dec) = split
        val totalBlocks = enc + mid + dec
        val skipMid = isNegative // Path-Drop Guidance!
        var beforeMid: Tensor? = null
        h = TransformerBlockContext.onBoundary(0, totalBlocks, h, patchSize = 1)

        for (i in 0 until totalBlocks) {
            if (skipMid && i in enc until (enc + mid)) continue

            if (!skipMid) {
                if (i == enc) {
                    beforeMid = h.clone()
                } else if (i == enc + mid && beforeMid != null) {
                    val delta = weights.linear("mid_out", h - beforeMid!!, device, computeDtype)
                    h = beforeMid!! + delta
                    beforeMid!!.close()
                    beforeMid = null
                }
            }

            val bp = "blocks.$i"
            val hasCross = textDim > 0 && (i % 2 == 0)
            h = weights.withLayerOnDevice(bp, device) {
                tensorScope {
                    val modOff = weights.weight("$bp.mod_offset", device, computeDtype)
                    val modChunks = (mod + modOff).unsqueeze(1).chunk(6, dim = -1)
                    val s1 = modChunks[0]; val b1 = modChunks[1]; val g1 = modChunks[2]
                    val s2 = modChunks[3]; val b2 = modChunks[4]; val g2 = modChunks[5]

                    // Self-attention with QK RMSNorm + 2D split-half RoPE
                    val norm1 = modulatedNorm(h, s1, b1)
                    val qkv = weights.linear("$bp.qkv", norm1, device, computeDtype)
                        .reshape(b, seqLen, 3L, heads.toLong(), headDim.toLong())
                    val q = rmsNormFp32(qkv.select(2, 0)).applyRopeSplitHalf(rope).to(dtype = computeDtype).transpose(1, 2)
                    val k = rmsNormFp32(qkv.select(2, 1)).applyRopeSplitHalf(rope).to(dtype = computeDtype).transpose(1, 2)
                    val v = qkv.select(2, 2).transpose(1, 2)
                    val selfAttn = Tensor.sdpa(q, k, v)
                        .transpose(1, 2).contiguous().reshape(b, seqLen, width.toLong())
                    var cur = h + g1 * weights.linear("$bp.proj", selfAttn, device, computeDtype)

                    // Optional cross-attention with FP32 learnable null token + emphasis logit bias
                    if (hasCross && text != null) {
                        val ch = rmsNormFp32(cur)
                        val cq = weights.linear("$bp.cross_q", ch.to(dtype = computeDtype), device, computeDtype)
                            .reshape(b, seqLen, heads.toLong(), headDim.toLong()).transpose(1, 2)
                        val nullTok = weights.weight("$bp.cross_null", device, DType.FLOAT32)
                            .reshape(1L, 1L, (width * 2).toLong())
                            .expand(b, 1L, (width * 2).toLong())
                        val textKv = weights.linear("$bp.cross_kv", text!!, device, computeDtype).float32()
                        val kv = Tensor.cat(listOf(nullTok, textKv), dim = 1)
                            .reshape(b, text!!.size(1) + 1L, 2L, heads.toLong(), headDim.toLong())
                        val ck = rmsNormFp32(kv.select(2, 0).transpose(1, 2)).to(dtype = computeDtype)
                        val cv = kv.select(2, 1).transpose(1, 2).to(dtype = computeDtype)
                        val cqNorm = rmsNormFp32(cq).to(dtype = computeDtype)
                        val crossOut = Tensor.sdpa(cqNorm, ck, cv, attnMask = bias)
                            .transpose(1, 2).contiguous().reshape(b, seqLen, width.toLong())
                        cur = cur + weights.linear("$bp.cross_proj", crossOut, device, computeDtype)
                    }

                    // SwiGLU FFN
                    cur + g2 * runSwiGlu(bp, modulatedNorm(cur, s2, b2), device)
                }
            }
            h = TransformerBlockContext.onBoundary(i + 1, totalBlocks, h, patchSize = 1)
        }
        beforeMid?.close()

        // Final output modulation + linear -> [B, outChannels, H, W]
        val outChunks = weights.linear("out_mod", c, device, computeDtype).unsqueeze(1).chunk(2, dim = -1)
        val outNormed = modulatedNorm(h, outChunks[0], outChunks[1])
        val outSeq = weights.linear("out", outNormed, device, computeDtype)
        outSeq.transpose(1, 2).contiguous().reshape(b, outChannels.toLong(), hDim.toLong(), wDim.toLong())
    }

    companion object {
        private val logger = LoggerFactory.getLogger(MicroraptorModel::class.java)
        const val PLAN_CHANNELS = 67

        fun isMicroraptor(entries: Map<String, SafetensorEntry>): Boolean {
            val req = listOf("blocks.0.mod_offset", "shared_mod.weight", "mid_out.weight", "inp.weight", "out.weight")
            return req.all { k -> k in entries || "model.diffusion_model.$k" in entries || "diffusion_model.$k" in entries }
        }

        fun load(file: File): MicroraptorModel {
            logger.info("Loading Microraptor DiT: {}", file.name)
            SafetensorsFile(file).use { st ->
                val prefix = when {
                    "blocks.0.mod_offset" in st.entries -> ""
                    "model.diffusion_model.blocks.0.mod_offset" in st.entries -> "model.diffusion_model."
                    "diffusion_model.blocks.0.mod_offset" in st.entries -> "diffusion_model."
                    else -> ""
                }
                val width = st.entries["${prefix}inp.weight"]!!.shape[0].toInt()
                val outChannels = st.entries["${prefix}out.weight"]!!.shape[0].toInt()
                val heads = width / 64
                val isPlanner = "${prefix}text_in.weight" in st.entries

                val weights = WeightStore.loadFromSafetensors(
                    st = st,
                    name = file.name,
                    keyRename = { k -> if (prefix.isNotEmpty()) k.removePrefix(prefix) else k },
                    floatTargetDtype = DType.BFLOAT16,
                )

                val split = if (isPlanner) Triple(3, 12, 3) else Triple(2, 12, 2)
                val inChannels = if (isPlanner) outChannels else outChannels + PLAN_CHANNELS
                val textDim = if (isPlanner) (st.entries["${prefix}text_in.weight"]?.shape?.getOrNull(1)?.toInt() ?: 640) else 0
                val refiner = if (isPlanner) 2 else 0
                val shift = if (isPlanner) 4.0f else 2.0f

                logger.info(
                    "Loaded Microraptor {} '{}': width={}, heads={}, split={}, inCh={}, outCh={}, shift={} ({} MB)",
                    if (isPlanner) "Planner" else "SecondStage",
                    file.name, width, heads, split, inChannels, outChannels, shift,
                    weights.estimatedVramBytes / (1024 * 1024),
                )

                return MicroraptorModel(
                    weights = weights,
                    isPlanner = isPlanner,
                    width = width,
                    heads = heads,
                    split = split,
                    inChannels = inChannels,
                    outChannels = outChannels,
                    textDim = textDim,
                    refinerLayers = refiner,
                    modelSampling = ModelSamplingDiscreteFlow(shift = shift, multiplier = 1000.0f),
                    computeDtype = DType.BFLOAT16,
                    name = "${file.name} (Microraptor ${if (isPlanner) "Planner" else "SecondStage"})",
                )
            }
        }
    }
}
