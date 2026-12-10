package ai.quirkyui.models.flux2

import ai.quirkyui.core.Conditioning
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*

/**
 * Pure Kotlin + QuirkyTorch Flux 2 / Flux 2 Klein DiT diffusion model,
 * matching ComfyUI `comfy/ldm/flux/model.py` + `layers.py` bit-for-bit.
 *
 * Supports:
 * - **Flux 2 Klein 9B** (8 double blocks, 24 single blocks, hidden=4096, heads=32, txt_in=12288, FP8/BF16/INT8)
 * - **Flux 2 Klein 4B** (5 double blocks, 20 single blocks, hidden=3072, heads=24, txt_in=7680)
 * - **Flux 2 Dev / Pro** (with optional `guidance_in`)
 * - Global shared modulation (`double_stream_modulation_img/txt`, `single_stream_modulation`) or per-block modulation
 * - SwiGLU (`mlp_silu_act = true`) and GELU MLPs
 * - 4D RoPE (`axes_dim = [32, 32, 32, 32]`, `theta = 2000`, `txt_ids_dims = [3]`)
 * - `reference_latents` conditioning via index-offset RoPE (`ref_index_scale = 10.0`)
 */
class Flux2KleinModel(
    val weights: WeightStore,
    val hiddenSize: Int = 4096,
    val numHeads: Int = 32,
    val depth: Int = 8,
    val depthSingleBlocks: Int = 24,
    val mlpRatio: Float = 3.0f,
    val inChannels: Int = 128,
    val outChannels: Int = 128,
    val patchSize: Int = 1,
    val axesDim: IntArray = intArrayOf(32, 32, 32, 32),
    val theta: Double = 2000.0,
    val txtIdsDims: IntArray = intArrayOf(3),
    val globalModulation: Boolean = true,
    val mlpSiluAct: Boolean = true,
    val guidanceEmbed: Boolean = false,
    val refIndexScale: Float = 10.0f,
    override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 2.02f, multiplier = 1.0f),
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Flux 2 Klein",
) : DiffusionModel {

    override val latentFormat: LatentFormat = LatentFormat.Flux2
    override val weightStore: WeightStore get() = weights
    override val supportsBatchedCfg: Boolean get() = false

    private val headDim: Int = hiddenSize / numHeads
    private val mlpHiddenDim: Int = (hiddenSize * mlpRatio).toInt()
    private val mlpHiddenDimFirst: Int = if (mlpSiluAct) mlpHiddenDim * 2 else mlpHiddenDim
    private val normEps = 1e-6

    private data class Mod(val shift: Tensor, val scale: Tensor, val gate: Tensor)

    private fun qkNormWeight(prefix: String, device: Device): Tensor =
        (weights.opt("$prefix.scale") ?: weights["$prefix.weight"]).let { w ->
            if (w.device == device && w.dtype == computeDtype) w else w.to(device = device, dtype = computeDtype)
        }

    private fun modulation(prefix: String, vec: Tensor, double: Boolean, device: Device): Pair<Mod, Mod?> = tensorScope {
        val v = if (vec.ndim == 2) vec.unsqueeze(1) else vec
        val mult = if (double) 6 else 3
        val chunks = weights.linear("$prefix.lin", v.silu(), device, computeDtype).chunk(mult, dim = -1)
        keep(chunks)
        val m1 = Mod(chunks[0], chunks[1], chunks[2])
        val m2 = if (double) Mod(chunks[3], chunks[4], chunks[5]) else null
        Pair(m1, m2)
    }

    private fun mlpAct(x: Tensor): Tensor = tensorScope {
        if (mlpSiluAct) {
            val parts = x.chunk(2, dim = -1)
            parts[0].silu() * parts[1]
        } else {
            x.gelu(approximate = true)
        }
    }

    private fun runMlp(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val h = mlpAct(weights.linear("$prefix.0", x, device, computeDtype))
        weights.linear("$prefix.2", h, device, computeDtype)
    }

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 1_800_000_000L)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        Flux2KleinModel(
            weights = weights,
            hiddenSize = hiddenSize,
            numHeads = numHeads,
            depth = depth,
            depthSingleBlocks = depthSingleBlocks,
            mlpRatio = mlpRatio,
            inChannels = inChannels,
            outChannels = outChannels,
            patchSize = patchSize,
            axesDim = axesDim,
            theta = theta,
            txtIdsDims = txtIdsDims,
            globalModulation = globalModulation,
            mlpSiluAct = mlpSiluAct,
            guidanceEmbed = guidanceEmbed,
            refIndexScale = refIndexScale,
            modelSampling = newSampling,
            computeDtype = computeDtype,
            name = name,
        )

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel =
        Flux2KleinModel(
            weights = newWeights,
            hiddenSize = hiddenSize,
            numHeads = numHeads,
            depth = depth,
            depthSingleBlocks = depthSingleBlocks,
            mlpRatio = mlpRatio,
            inChannels = inChannels,
            outChannels = outChannels,
            patchSize = patchSize,
            axesDim = axesDim,
            theta = theta,
            txtIdsDims = txtIdsDims,
            globalModulation = globalModulation,
            mlpSiluAct = mlpSiluAct,
            guidanceEmbed = guidanceEmbed,
            refIndexScale = refIndexScale,
            modelSampling = modelSampling,
            computeDtype = computeDtype,
            name = "$name$suffix",
        )

    private fun patchifyImg(x: Tensor, index: Float, hOffset: Int, wOffset: Int): Pair<Tensor, Array<FloatArray>> {
        val bs = x.size(0)
        val c = x.size(1)
        val h = x.size(2).toInt()
        val w = x.size(3).toInt()
        val p = patchSize
        val padH = (p - (h % p)) % p
        val padW = (p - (w % p)) % p
        val xPad = if (padH > 0 || padW > 0) x.pad(longArrayOf(0, padW.toLong(), 0, padH.toLong())) else x
        val hLen = (h + padH) / p
        val wLen = (w + padW) / p
        val tokens = if (p == 1) {
            xPad.reshape(bs, c, (hLen * wLen).toLong()).transpose(1, 2).contiguous()
        } else {
            xPad.reshape(bs, c, hLen.toLong(), p.toLong(), wLen.toLong(), p.toLong())
                .permute(0, 2, 4, 1, 3, 5).contiguous()
                .reshape(bs, (hLen * wLen).toLong(), c * p * p)
        }
        val nAxes = axesDim.size
        val ids = Array(hLen * wLen) { idx ->
            val r = idx / wLen
            val col = idx % wLen
            FloatArray(nAxes).apply {
                this[0] = index
                this[1] = (r + hOffset / p).toFloat()
                this[2] = (col + wOffset / p).toFloat()
            }
        }
        return Pair(tokens, ids)
    }

    @Suppress("UNCHECKED_CAST")
    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor {
        prepareForInference(device)

        val condEntry = cond.firstOrNull()
            ?: throw IllegalArgumentException("Flux2KleinModel requires non-empty conditioning")

        return tensorScope {
            val bs = x.size(0)
            val c = x.size(1)
            val hOrig = x.size(2).toInt()
            val wOrig = x.size(3).toInt()
            val p = patchSize
            val hLen = (hOrig + p - 1) / p
            val wLen = (wOrig + p - 1) / p

            val xDev = x.to(device = device, dtype = computeDtype)

            // Patchify main latent
            val (imgMain, imgMainIds) = patchifyImg(xDev, index = 0f, hOffset = 0, wOffset = 0)
            val imgTokens = imgMain.size(1)

            // Optional reference latents (Flux 2 edit / Kontext style)
            val refLatents = (condEntry.metadata["reference_latents"] as? List<*>)?.filterIsInstance<Tensor>().orEmpty()
            val imgParts = mutableListOf(imgMain)
            val imgIdList = mutableListOf<FloatArray>().apply { addAll(imgMainIds) }
            if (refLatents.isNotEmpty()) {
                var refIdx = 0f
                for (ref in refLatents) {
                    refIdx += refIndexScale
                    val refDev = latentFormat.processIn(ref).to(device = device, dtype = computeDtype)
                    val (kTok, kIds) = patchifyImg(refDev, index = refIdx, hOffset = 0, wOffset = 0)
                    imgParts.add(kTok)
                    imgIdList.addAll(kIds)
                }
            }
            val imgSeq = if (imgParts.size == 1) imgParts[0] else Tensor.cat(imgParts, dim = 1)

            // Context text embeddings (Flux 2 pads to 512 tokens on left if shorter)
            var txtRaw = condEntry.cond.to(device = device, dtype = computeDtype)
            if (txtRaw.size(0) == 1L && bs > 1L) {
                txtRaw = txtRaw.expand(bs, txtRaw.size(1), txtRaw.size(2)).contiguous()
            }
            val txtLen = txtRaw.size(1).toInt()
            val nAxes = axesDim.size
            val txtIds = Array(txtLen) { pos ->
                FloatArray(nAxes).apply {
                    for (ax in txtIdsDims) {
                        if (ax < nAxes) this[ax] = pos.toFloat()
                    }
                }
            }

            // Combined RoPE [txt_ids, img_ids]
            val allIds = Array(txtLen + imgIdList.size) { i ->
                if (i < txtLen) txtIds[i] else imgIdList[i - txtLen]
            }
            val (ropeCos, ropeSin) = FluxRope.computeNdCosSin(allIds, axesDim, theta, device)

            // Input projections
            var img = weights.linear("img_in", imgSeq, device, computeDtype)
            var txt = if (weights.contains("txt_norm.weight") || weights.contains("txt_norm.scale")) {
                val tw = qkNormWeight("txt_norm", device)
                weights.linear("txt_in", txtRaw.rmsNorm(tw, normEps), device, computeDtype)
            } else {
                weights.linear("txt_in", txtRaw, device, computeDtype)
            }

            // Timestep embedding (+ optional guidance)
            val tVal = modelSampling.timestep(sigma)
            val tArr = FloatArray(bs.toInt()) { tVal }
            val tEmb = FluxRope.timestepEmbedding(tArr, dim = 256, maxPeriod = 10000.0, timeFactor = 1000.0, device = device, dtype = computeDtype)
            var vec = weights.linear("time_in.out_layer", weights.linear("time_in.in_layer", tEmb, device, computeDtype).silu(), device, computeDtype)

            if (guidanceEmbed && weights.contains("guidance_in.in_layer.weight")) {
                val gVal = (condEntry.metadata["guidance"] as? Number)?.toFloat() ?: 3.5f
                val gArr = FloatArray(bs.toInt()) { gVal }
                val gEmb = FluxRope.timestepEmbedding(gArr, dim = 256, maxPeriod = 10000.0, timeFactor = 1000.0, device = device, dtype = computeDtype)
                val gVec = weights.linear("guidance_in.out_layer", weights.linear("guidance_in.in_layer", gEmb, device, computeDtype).silu(), device, computeDtype)
                vec = vec + gVec
            }

            // Precompute global modulations if enabled
            val globalImgMods = if (globalModulation) modulation("double_stream_modulation_img", vec, double = true, device) else null
            val globalTxtMods = if (globalModulation) modulation("double_stream_modulation_txt", vec, double = true, device) else null

            // Double-stream blocks
            for (i in 0 until depth) {
                val bp = "double_blocks.$i"
                val (nextImg, nextTxt) = weights.withLayerOnDevice("$bp.", device) {
                    tensorScope {
                        val (imgMod1, imgMod2) = globalImgMods ?: modulation("$bp.img_mod", vec, double = true, device)
                        val (txtMod1, txtMod2) = globalTxtMods ?: modulation("$bp.txt_mod", vec, double = true, device)

                        // Image QKV
                        val imgNorm1 = img.adaLayerNorm(imgMod1.scale, imgMod1.shift, normEps)
                        val imgQkv = weights.linear("$bp.img_attn.qkv", imgNorm1, device, computeDtype)
                            .reshape(bs, img.size(1), 3L, numHeads.toLong(), headDim.toLong())
                            .permute(2, 0, 3, 1, 4)
                        val imgQ = imgQkv.select(0, 0).rmsNorm(qkNormWeight("$bp.img_attn.norm.query_norm", device), normEps)
                        val imgK = imgQkv.select(0, 1).rmsNorm(qkNormWeight("$bp.img_attn.norm.key_norm", device), normEps)
                        val imgV = imgQkv.select(0, 2)

                        // Text QKV
                        val txtNorm1 = txt.adaLayerNorm(txtMod1.scale, txtMod1.shift, normEps)
                        val txtQkv = weights.linear("$bp.txt_attn.qkv", txtNorm1, device, computeDtype)
                            .reshape(bs, txt.size(1), 3L, numHeads.toLong(), headDim.toLong())
                            .permute(2, 0, 3, 1, 4)
                        val txtQ = txtQkv.select(0, 0).rmsNorm(qkNormWeight("$bp.txt_attn.norm.query_norm", device), normEps)
                        val txtK = txtQkv.select(0, 1).rmsNorm(qkNormWeight("$bp.txt_attn.norm.key_norm", device), normEps)
                        val txtV = txtQkv.select(0, 2)

                        // Joint attention [txt, img]
                        val q = FluxRope.applyInterleavedRope(Tensor.cat(listOf(txtQ, imgQ), dim = 2), ropeCos, ropeSin)
                        val k = FluxRope.applyInterleavedRope(Tensor.cat(listOf(txtK, imgK), dim = 2), ropeCos, ropeSin)
                        val v = Tensor.cat(listOf(txtV, imgV), dim = 2)

                        val attnOut = Tensor.sdpa(q, k, v)
                            .transpose(1, 2).contiguous()
                            .reshape(bs, txt.size(1) + img.size(1), hiddenSize.toLong())

                        val txtAttn = attnOut.slice(1, 0L, txt.size(1))
                        val imgAttn = attnOut.slice(1, txt.size(1), attnOut.size(1))

                        // Image residual + MLP
                        val img1 = img + weights.linear("$bp.img_attn.proj", imgAttn, device, computeDtype) * imgMod1.gate
                        val imgNorm2 = img1.adaLayerNorm(imgMod2!!.scale, imgMod2.shift, normEps)
                        val img2 = img1 + runMlp("$bp.img_mlp", imgNorm2, device) * imgMod2.gate

                        // Text residual + MLP
                        val txt1 = txt + weights.linear("$bp.txt_attn.proj", txtAttn, device, computeDtype) * txtMod1.gate
                        val txtNorm2 = txt1.adaLayerNorm(txtMod2!!.scale, txtMod2.shift, normEps)
                        val txt2 = txt1 + runMlp("$bp.txt_mlp", txtNorm2, device) * txtMod2.gate

                        Pair(keep(img2), keep(txt2))
                    }
                }
                if (i > 0) {
                    img.close()
                    txt.close()
                }
                img = nextImg
                txt = nextTxt
            }

            // Concatenate [txt, img] for single-stream blocks
            var xJoint = Tensor.cat(listOf(txt, img), dim = 1)
            val totalSeq = xJoint.size(1)
            val globalSingleMod = if (globalModulation) modulation("single_stream_modulation", vec, double = false, device).first else null

            for (i in 0 until depthSingleBlocks) {
                val bp = "single_blocks.$i"
                val prevJoint = xJoint
                val nextJoint = weights.withLayerOnDevice("$bp.", device) {
                    tensorScope {
                        val mod = globalSingleMod ?: modulation("$bp.modulation", vec, double = false, device).first
                        val xNorm = prevJoint.adaLayerNorm(mod.scale, mod.shift, normEps)
                        val lin1 = weights.linear("$bp.linear1", xNorm, device, computeDtype)
                        val qkvPart = lin1.slice(-1, 0L, (3 * hiddenSize).toLong())
                        val mlpPart = lin1.slice(-1, (3 * hiddenSize).toLong(), (3 * hiddenSize + mlpHiddenDimFirst).toLong())

                        val qkv = qkvPart.reshape(bs, totalSeq, 3L, numHeads.toLong(), headDim.toLong())
                            .permute(2, 0, 3, 1, 4)
                        val q = FluxRope.applyInterleavedRope(
                            qkv.select(0, 0).rmsNorm(qkNormWeight("$bp.norm.query_norm", device), normEps),
                            ropeCos, ropeSin,
                        )
                        val k = FluxRope.applyInterleavedRope(
                            qkv.select(0, 1).rmsNorm(qkNormWeight("$bp.norm.key_norm", device), normEps),
                            ropeCos, ropeSin,
                        )
                        val v = qkv.select(0, 2)

                        val attn = Tensor.sdpa(q, k, v)
                            .transpose(1, 2).contiguous()
                            .reshape(bs, totalSeq, hiddenSize.toLong())
                        val mlpOut = mlpAct(mlpPart)
                        val proj = weights.linear("$bp.linear2", Tensor.cat(listOf(attn, mlpOut), dim = -1), device, computeDtype)
                        keep(prevJoint + proj * mod.gate)
                    }
                }
                if (i > 0) prevJoint.close()
                xJoint = nextJoint
            }

            // Slice back only main image tokens (drop text & reference tokens)
            val imgFinal = xJoint.slice(1, txtLen.toLong(), txtLen.toLong() + imgTokens)

            // Final layer: shift, scale = final_layer.adaLN_modulation.1(silu(vec)).chunk(2)
            val finalMod = weights.linear("final_layer.adaLN_modulation.1", vec.unsqueeze(1).silu(), device, computeDtype)
                .chunk(2, dim = -1)
            val finalNorm = imgFinal.adaLayerNorm(finalMod[1], finalMod[0], normEps)
            val outTok = weights.linear("final_layer.linear", finalNorm, device, computeDtype)

            // Unpatchify [B, hLen*wLen, C*p*p] -> [B, C, hOrig, wOrig]
            val out = if (p == 1) {
                outTok.transpose(1, 2).contiguous().reshape(bs, c, hLen.toLong(), wLen.toLong())
            } else {
                outTok.reshape(bs, hLen.toLong(), wLen.toLong(), c, p.toLong(), p.toLong())
                    .permute(0, 3, 1, 4, 2, 5).contiguous()
                    .reshape(bs, c, (hLen * p).toLong(), (wLen * p).toLong())
                    .slice(2, 0L, hOrig.toLong())
                    .slice(3, 0L, wOrig.toLong())
                    .contiguous()
            }
            out.to(dtype = x.dtype)
        }
    }
}
