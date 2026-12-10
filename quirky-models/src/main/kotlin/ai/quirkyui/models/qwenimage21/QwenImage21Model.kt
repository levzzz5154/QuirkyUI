package ai.quirkyui.models.qwenimage21

import ai.quirkyui.core.Conditioning
import ai.quirkyui.models.flux2.FluxRope
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*

/**
 * Pure Kotlin + QuirkyTorch Qwen-Image 2.1 DiT diffusion model,
 * matching ComfyUI `comfy/ldm/qwen_image21/model.py` bit-for-bit.
 *
 * - 64-channel 16x spatial downscale latent space (`LatentFormat.QwenImage21`, patch_size=1)
 * - 32 single-stream joint transformer blocks (`inner_dim=4096`, `heads=32`, `head_dim=128`, `mlp_ratio=3`)
 * - Shared modulation (`modulation.1`) with separate `t = 0` row for text + reference prefix tokens
 * - Block-causal attention: causal mask on text segments, full attention to prefix+self on image segments
 * - 3D RoPE (`axes_dims_rope = [16, 56, 56]`, `theta = 10000`)
 * - `ZeroCenteredRMSNorm` (`weight.float() + 1.0`) on `txt_in.text_norm`
 * - Supports BF16, FP8, INT8-ConvRot (`qwen_image_2.1_int8_convrot.safetensors`), and GGUF + VBAR streaming
 */
class QwenImage21Model(
    val weights: WeightStore,
    val inChannels: Int = 64,
    val outChannels: Int = 64,
    val numLayers: Int = 32,
    val attentionHeadDim: Int = 128,
    val numAttentionHeads: Int = 32,
    val contextInDim: Int = 4096,
    val mlpRatio: Int = 3,
    val fusedMlp: Boolean = true,
    val axesDimsRope: IntArray = intArrayOf(16, 56, 56),
    override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 0.69f, multiplier = 1.0f),
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Qwen-Image 2.1",
) : DiffusionModel {

    override val latentFormat: LatentFormat = LatentFormat.QwenImage21
    override val weightStore: WeightStore get() = weights
    override val supportsBatchedCfg: Boolean get() = false

    private val innerDim: Int = numAttentionHeads * attentionHeadDim
    private val eps = 1e-6

    private data class Segment(val start: Int, val end: Int, val isText: Boolean)

    private fun zeroCenteredRmsNorm(x: Tensor, key: String, device: Device): Tensor = tensorScope {
        val w = weights.weight(key, device, DType.FLOAT32) + 1.0
        x.float32().rmsNorm(w, eps).to(dtype = x.dtype)
    }

    private fun splitModRows(p: Tensor): Pair<Tensor, Tensor> {
        // p has shape [B + 1, innerDim]: row B is t=0 prefix, rows 0..B-1 are target
        val b = p.size(0) - 1L
        val prefix = p.slice(0, b, b + 1L).unsqueeze(1)   // [1, 1, D]
        val target = p.slice(0, 0L, b).unsqueeze(1)       // [B, 1, D]
        return Pair(prefix, target)
    }

    private fun modulatedNorm(
        x: Tensor,
        scale: Pair<Tensor, Tensor>,
        prefixLen: Int,
        zero: Tensor,
    ): Tensor = tensorScope {
        val (sPrefix, sTarget) = scale
        if (prefixLen <= 0) {
            return@tensorScope x.adaLayerNorm(sTarget, zero, eps)
        }
        val pPart = x.slice(1, 0L, prefixLen.toLong()).adaLayerNorm(sPrefix, zero, eps)
        val tPart = x.slice(1, prefixLen.toLong(), x.size(1)).adaLayerNorm(sTarget, zero, eps)
        Tensor.cat(listOf(pPart, tPart), dim = 1)
    }

    private fun gatedResidual(
        x: Tensor,
        y: Tensor,
        gate: Pair<Tensor, Tensor>,
        prefixLen: Int,
    ): Tensor = tensorScope {
        val (gPrefix, gTarget) = gate
        if (prefixLen <= 0) {
            return@tensorScope x + y * gTarget
        }
        val pOut = x.slice(1, 0L, prefixLen.toLong()) + y.slice(1, 0L, prefixLen.toLong()) * gPrefix
        val tOut = x.slice(1, prefixLen.toLong(), x.size(1)) + y.slice(1, prefixLen.toLong(), y.size(1)) * gTarget
        Tensor.cat(listOf(pOut, tOut), dim = 1)
    }

    private fun buildTextCausalMask(n: Int, totalCols: Int, start: Int, device: Device): Tensor = tensorScope {
        // Row r (0..n-1) can attend to columns 0 .. (start + r)
        val arr = FloatArray(n * totalCols)
        val negInf = -1e9f
        for (r in 0 until n) {
            val rowOff = r * totalCols
            val limit = start + r
            for (c in 0 until totalCols) {
                arr[rowOff + c] = if (c <= limit) 0f else negInf
            }
        }
        Tensor.fromFloatArray(arr, 1L, 1L, n.toLong(), totalCols.toLong()).to(device = device, dtype = computeDtype)
    }

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_000_000_000L)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        QwenImage21Model(
            weights = weights,
            inChannels = inChannels,
            outChannels = outChannels,
            numLayers = numLayers,
            attentionHeadDim = attentionHeadDim,
            numAttentionHeads = numAttentionHeads,
            contextInDim = contextInDim,
            mlpRatio = mlpRatio,
            fusedMlp = fusedMlp,
            axesDimsRope = axesDimsRope,
            modelSampling = newSampling,
            computeDtype = computeDtype,
            name = name,
        )

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel =
        QwenImage21Model(
            weights = newWeights,
            inChannels = inChannels,
            outChannels = outChannels,
            numLayers = numLayers,
            attentionHeadDim = attentionHeadDim,
            numAttentionHeads = numAttentionHeads,
            contextInDim = contextInDim,
            mlpRatio = mlpRatio,
            fusedMlp = fusedMlp,
            axesDimsRope = axesDimsRope,
            modelSampling = modelSampling,
            computeDtype = computeDtype,
            name = "$name$suffix",
        )

    @Suppress("UNCHECKED_CAST")
    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor {
        prepareForInference(device)

        val condEntry = cond.firstOrNull()
            ?: throw IllegalArgumentException("QwenImage21Model requires non-empty conditioning")

        return tensorScope {
            val bs = x.size(0)
            val hTarget = x.size(2).toInt()
            val wTarget = x.size(3).toInt()
            val xDev = x.to(device = device, dtype = computeDtype)

            // Text projection: ZeroCenteredRMSNorm -> in_layer -> gelu(tanh) -> out_layer
            var ctx = condEntry.cond.to(device = device, dtype = computeDtype)
            if (ctx.size(0) == 1L && bs > 1L) {
                ctx = ctx.expand(bs, ctx.size(1), ctx.size(2)).contiguous()
            }
            val txtNormed = zeroCenteredRmsNorm(ctx, "txt_in.text_norm.weight", device)
            val txtHid = weights.linear("txt_in.in_layer", txtNormed, device, computeDtype).gelu(approximate = true)
            val txtEmb = weights.linear("txt_in.out_layer", txtHid, device, computeDtype)
            val txtLen = txtEmb.size(1).toInt()

            // Reference latents + image slots
            val refLatents = (condEntry.metadata["reference_latents"] as? List<*>)?.filterIsInstance<Tensor>()
                ?.map { latentFormat.processIn(it).to(device = device, dtype = computeDtype) }
                .orEmpty()
            val rawSlots = (condEntry.metadata["image_slots"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }.orEmpty()
            val slots = (rawSlots + List(refLatents.size) { txtLen }).take(refLatents.size)
            val bounds = listOf(0) + slots + listOf(txtLen)
            val allImgs = refLatents + listOf(xDev)

            val parts = mutableListOf<Tensor>()
            val idRows = mutableListOf<FloatArray>()
            val segments = mutableListOf<Segment>()
            var pos = 0
            var curLen = 0

            for (idx in allImgs.indices) {
                val start = bounds[idx]
                val end = bounds[idx + 1]
                val nTxt = end - start
                if (nTxt > 0) {
                    parts.add(txtEmb.slice(1, start.toLong(), end.toLong()))
                    for (k in 0 until nTxt) {
                        val p = (pos + k).toFloat()
                        idRows.add(floatArrayOf(p, p, p))
                    }
                    segments.add(Segment(curLen, curLen + nTxt, isText = true))
                    pos += nTxt
                    curLen += nTxt
                }

                val img = allImgs[idx]
                val ih = img.size(2).toInt()
                val iw = img.size(3).toInt()
                val imgFlat = img.reshape(bs, img.size(1), (ih * iw).toLong()).transpose(1, 2).contiguous()
                parts.add(weights.linear("img_in", imgFlat, device, computeDtype))

                val hShift = -(ih - ih / 2) + 0.5f * ((ih % 2) - (hTarget % 2))
                val wShift = -(iw - iw / 2) + 0.5f * ((iw % 2) - (wTarget % 2))
                val posF = pos.toFloat()
                for (r in 0 until ih) {
                    val hr = r.toFloat() + hShift
                    for (c in 0 until iw) {
                        idRows.add(floatArrayOf(posF, hr, c.toFloat() + wShift))
                    }
                }
                segments.add(Segment(curLen, curLen + ih * iw, isText = false))
                pos += maxOf(ih, iw)
                curLen += ih * iw
            }

            var hidden = if (parts.size == 1) parts[0] else Tensor.cat(parts, dim = 1)
            val prefixLen = curLen - hTarget * wTarget
            val (ropeCos, ropeSin) = FluxRope.computeNdCosSin(idRows.toTypedArray(), axesDimsRope, theta = 10000.0, device = device)

            // Precompute causal masks for text segments
            val segMasks = segments.map { seg ->
                if (seg.isText) buildTextCausalMask(seg.end - seg.start, seg.end, seg.start, device) else null
            }

            // Timestep embedding: [t_rounded (B rows), 0.0 (1 row for prefix)]
            val tVal = modelSampling.timestep(sigma)
            val tArr = FloatArray(bs.toInt() + 1) { i -> if (i < bs.toInt()) tVal else 0f }
            val tSin = FluxRope.timestepEmbedding(tArr, dim = 256, maxPeriod = 10000.0, timeFactor = 1000.0, device = device, dtype = computeDtype)
            val temb = weights.linear(
                "time_text_embed.timestep_embedder.linear_2",
                weights.linear("time_text_embed.timestep_embedder.linear_1", tSin, device, computeDtype).silu(),
                device,
                computeDtype,
            )

            // Shared modulation across all 32 blocks
            val modChunks = weights.linear("modulation.1", temb.silu(), device, computeDtype).chunk(4, dim = -1)
            val scale1 = splitModRows(modChunks[0])
            val gate1 = splitModRows(modChunks[1].tanh())
            val scale2 = splitModRows(modChunks[2])
            val gate2 = splitModRows(modChunks[3].tanh())
            val zeroShift = Tensor.zeros(1L, 1L, innerDim.toLong(), dtype = computeDtype, device = device)

            // 32 Transformer blocks
            for (i in 0 until numLayers) {
                val bp = "transformer_blocks.$i"
                val prevHidden = hidden
                val nextHidden = weights.withLayerOnDevice("$bp.", device) {
                    tensorScope {
                        // 1. Attention (compute Q/K/V and release intermediates eagerly to keep 12 GB VRAM headroom)
                        val attnOut = tensorScope {
                            val hNorm1 = modulatedNorm(prevHidden, scale1, prefixLen, zeroShift)
                            val qRot = tensorScope {
                                val q = weights.linear("$bp.attn.to_q", hNorm1, device, computeDtype)
                                    .reshape(bs, curLen.toLong(), numAttentionHeads.toLong(), attentionHeadDim.toLong())
                                    .rmsNorm(weights.weight("$bp.attn.norm_q.weight", device, computeDtype), eps)
                                    .transpose(1, 2)
                                FluxRope.applyInterleavedRope(q, ropeCos, ropeSin)
                            }
                            val kRot = tensorScope {
                                val k = weights.linear("$bp.attn.to_k", hNorm1, device, computeDtype)
                                    .reshape(bs, curLen.toLong(), numAttentionHeads.toLong(), attentionHeadDim.toLong())
                                    .rmsNorm(weights.weight("$bp.attn.norm_k.weight", device, computeDtype), eps)
                                    .transpose(1, 2)
                                FluxRope.applyInterleavedRope(k, ropeCos, ropeSin)
                            }
                            val v = weights.linear("$bp.attn.to_v", hNorm1, device, computeDtype)
                                .reshape(bs, curLen.toLong(), numAttentionHeads.toLong(), attentionHeadDim.toLong())
                                .transpose(1, 2)
                            hNorm1.close()

                            // Block-causal attention over segments
                            val attnParts = segments.mapIndexed { sIdx, seg ->
                                val qSeg = qRot.slice(2, seg.start.toLong(), seg.end.toLong())
                                val kSeg = kRot.slice(2, 0L, seg.end.toLong())
                                val vSeg = v.slice(2, 0L, seg.end.toLong())
                                Tensor.sdpa(qSeg, kSeg, vSeg, attnMask = segMasks[sIdx], isCausal = false)
                                    .transpose(1, 2).contiguous()
                                    .reshape(bs, (seg.end - seg.start).toLong(), innerDim.toLong())
                            }
                            val attnCat = if (attnParts.size == 1) attnParts[0] else Tensor.cat(attnParts, dim = 1)
                            qRot.close(); kRot.close(); v.close()
                            weights.linear("$bp.attn.to_out.0", attnCat, device, computeDtype)
                        }
                        val h1 = gatedResidual(prevHidden, attnOut, gate1, prefixLen)
                        attnOut.close()
                        if (i > 0) prevHidden.close()

                        // 2. SwiGLU MLP (inner tensorScope frees 1.6 GB of gate_up/silu intermediates at 2048x2048 before gatedResidual!)
                        val mlpOut = tensorScope {
                            val hNorm2 = modulatedNorm(h1, scale2, prefixLen, zeroShift)
                            if (fusedMlp) {
                                val rawGu = weights.linear("$bp.img_mlp.gate_up", hNorm2, device, computeDtype)
                                hNorm2.close()
                                val act = tensorScope {
                                    val gu = rawGu.chunk(2, dim = -1)
                                    val g = gu[0].silu()
                                    g * gu[1]
                                }
                                rawGu.close()
                                weights.linear("$bp.img_mlp.out", act, device, computeDtype)
                            } else {
                                val g = weights.linear("$bp.img_mlp.gate_layer", hNorm2, device, computeDtype).silu()
                                val u = weights.linear("$bp.img_mlp.proj", hNorm2, device, computeDtype)
                                hNorm2.close()
                                val act = g * u
                                g.close(); u.close()
                                weights.linear("$bp.img_mlp.out", act, device, computeDtype)
                            }
                        }
                        keep(gatedResidual(h1, mlpOut, gate2, prefixLen))
                    }
                }
                hidden = nextHidden
            }

            // Target tokens only -> norm_out (scale-only adaLN) -> proj_out
            val targetHidden = hidden.slice(1, prefixLen.toLong(), curLen.toLong())
            val tembTarget = temb.slice(0, 0L, bs)
            val finalScale = weights.linear("norm_out.linear", tembTarget.silu(), device, computeDtype).unsqueeze(1)
            val normedOut = targetHidden.adaLayerNorm(finalScale, zeroShift, eps)
            val projected = weights.linear("proj_out", normedOut, device, computeDtype) // [B, H*W, 64]

            projected.transpose(1, 2).contiguous()
                .reshape(bs, outChannels.toLong(), hTarget.toLong(), wTarget.toLong())
                .to(dtype = x.dtype)
        }
    }
}
