package ai.quirkyui.models.pid

import ai.quirkyui.core.Conditioning
import ai.quirkyui.models.flux2.FluxRope
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sin

/**
 * Pure Kotlin + QuirkyTorch **PiD (Pixel Diffusion Decoder)** model (`PidNet` / `PixDiT_T2I`),
 * matching ComfyUI `comfy/ldm/pixeldit/pid.py` + `model.py` + `modules.py` bit-for-bit.
 *
 * Decodes a Flux1 / SD3 / SDXL / Qwen-Image (16-ch) or Flux2 (128-ch) latent directly to
 * a 4x-upscaled pixel-space RGB image (`[B, 3, H, W]` in `[-1, 1]`) in 4 distilled flow-matching steps.
 *
 * - Dual-scale PixelDiT backbone: 14 patch-level MMDiT blocks (`hidden=1536`, `heads=24`, `patch=16`)
 *   + 2 pixel-level PiT blocks (`pixel_dim=16`, `attn_dim=1152`, `attn_heads=16`)
 * - `LQProjection2D`: ResNet projection of `lq_latent` + `SigmaAwareGate` injected into patch blocks
 *   and (in PiD v1.5) before pixel blocks (`pit_lq_gate`)
 * - NTK-aware 2D interleaved RoPE (`ref_grid_h/w = 1024 / 16 = 64`)
 * - Supports BF16, FP8, and INT8-ConvRot (`pid_1.5_qwenimage_1024_to_4096_4step_int8_convrot.safetensors`)
 */
class PidModel(
    val weights: WeightStore,
    val inChannels: Int = 3,
    val hiddenSize: Int = 1536,
    val numGroups: Int = 24,
    val pixelHiddenSize: Int = 16,
    val pixelAttnHiddenSize: Int = 1152,
    val pixelNumGroups: Int = 16,
    val patchDepth: Int = 14,
    val pixelDepth: Int = 2,
    val patchSize: Int = 16,
    val txtEmbedDim: Int = 2304,
    val txtMaxLength: Int = 300,
    val lqLatentChannels: Int = 16,
    val lqHiddenDim: Int = 1024,
    val lqNumResBlocks: Int = 4,
    val lqInterval: Int = 2,
    val srScale: Int = 4,
    val latentSpatialDownFactor: Int = 8,
    val lqLatentUnpatchifyFactor: Int = 1,
    val lqConvPaddingMode: String = "replicate",
    val pitLqInject: Boolean = true,
    val ropeRefH: Int = 1024,
    val ropeRefW: Int = 1024,
    override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 1.5f, multiplier = 1000.0f),
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "PiD Pixel Diffusion Decoder",
) : DiffusionModel {

    override val latentFormat: LatentFormat = LatentFormat.PixelSpace
    override val weightStore: WeightStore get() = weights
    override val supportsBatchedCfg: Boolean get() = false

    private val headDim: Int = hiddenSize / numGroups
    private val pixelAttnHeadDim: Int = pixelAttnHiddenSize / pixelNumGroups
    private val ropeRefGridH: Double = (ropeRefH / patchSize).toDouble()
    private val ropeRefGridW: Double = (ropeRefW / patchSize).toDouble()
    private val eps = 1e-6

    private val effectiveSpatialDownFactor: Int = latentSpatialDownFactor / lqLatentUnpatchifyFactor
    private val zToPatchRatio: Double = (srScale * effectiveSpatialDownFactor).toDouble() / patchSize.toDouble()
    private val latentFoldFactor: Int = if (zToPatchRatio >= 1.0) 0 else (1.0 / zToPatchRatio).toInt()

    /**
     * NTK-aware 2D interleaved RoPE matching `pixeldit/modules.py:precompute_freqs_cis_2d`.
     * Pair layout: `[x_0, y_0, x_1, y_1, ..., x_{dim/4-1}, y_{dim/4-1}]`.
     */
    private fun computeNtk2dRopeCosSin(
        dim: Int,
        height: Int,
        width: Int,
        device: Device,
        theta: Double = 10000.0,
        scale: Double = 16.0,
    ): Pair<Tensor, Tensor> = tensorScope {
        val dimAxis = dim / 2
        val halfAxis = dimAxis / 2
        val totalHalf = dim / 2
        val hNtk = if (dimAxis > 2) (height.toDouble() / ropeRefGridH).pow(dimAxis.toDouble() / (dimAxis - 2).toDouble()) else 1.0
        val wNtk = if (dimAxis > 2) (width.toDouble() / ropeRefGridW).pow(dimAxis.toDouble() / (dimAxis - 2).toDouble()) else 1.0
        val thetaH = theta * hNtk
        val thetaW = theta * wNtk

        val omegaX = DoubleArray(halfAxis) { k -> 1.0 / thetaW.pow((2.0 * k) / dimAxis.toDouble()) }
        val omegaY = DoubleArray(halfAxis) { k -> 1.0 / thetaH.pow((2.0 * k) / dimAxis.toDouble()) }

        val xLin = DoubleArray(width) { i -> if (width <= 1) 0.0 else scale * i.toDouble() / (width - 1).toDouble() }
        val yLin = DoubleArray(height) { i -> if (height <= 1) 0.0 else scale * i.toDouble() / (height - 1).toDouble() }

        val n = height * width
        val cosArr = FloatArray(n * totalHalf)
        val sinArr = FloatArray(n * totalHalf)

        var idx = 0
        for (r in 0 until height) {
            val yv = yLin[r]
            for (c in 0 until width) {
                val xv = xLin[c]
                var off = idx * totalHalf
                for (k in 0 until halfAxis) {
                    val ax = xv * omegaX[k]
                    val ay = yv * omegaY[k]
                    cosArr[off] = cos(ax).toFloat()
                    sinArr[off] = sin(ax).toFloat()
                    cosArr[off + 1] = cos(ay).toFloat()
                    sinArr[off + 1] = sin(ay).toFloat()
                    off += 2
                }
                idx++
            }
        }
        Pair(
            keep(Tensor.fromFloatArray(cosArr, 1L, 1L, n.toLong(), totalHalf.toLong()).to(device)),
            keep(Tensor.fromFloatArray(sinArr, 1L, 1L, n.toLong(), totalHalf.toLong()).to(device)),
        )
    }

    /** Standard 2D ViT sin/cos positional embedding (`[1, H, W, embedDim]`), first half W, second half H. */
    private fun compute2dSinCosPosEmbed(embedDim: Int, height: Int, width: Int, device: Device): Tensor = tensorScope {
        val half = embedDim / 2
        val quarter = embedDim / 4
        val omega = DoubleArray(quarter) { i -> 1.0 / 10000.0.pow(i.toDouble() / quarter.toDouble()) }
        val arr = FloatArray(height * width * embedDim)
        var off = 0
        for (y in 0 until height) {
            for (x in 0 until width) {
                // First half: W (x) -> [sin(x*omega), cos(x*omega)]
                for (k in 0 until quarter) {
                    val ax = x.toDouble() * omega[k]
                    arr[off + k] = sin(ax).toFloat()
                    arr[off + quarter + k] = cos(ax).toFloat()
                }
                // Second half: H (y) -> [sin(y*omega), cos(y*omega)]
                for (k in 0 until quarter) {
                    val ay = y.toDouble() * omega[k]
                    arr[off + half + k] = sin(ay).toFloat()
                    arr[off + half + quarter + k] = cos(ay).toFloat()
                }
                off += embedDim
            }
        }
        Tensor.fromFloatArray(arr, 1L, height.toLong(), width.toLong(), embedDim.toLong())
            .to(device = device, dtype = computeDtype)
    }

    private fun conv2dPadded(x: Tensor, prefix: String, device: Device): Tensor = tensorScope {
        val w = weights.weight("$prefix.weight", device, computeDtype)
        val b = weights.opt("$prefix.bias")?.to(device, computeDtype)
        if (lqConvPaddingMode == "replicate") {
            val xp = x.pad(longArrayOf(1, 1, 1, 1), mode = "replicate")
            xp.conv2d(w, b, stride = 1 to 1, padding = 0 to 0)
        } else {
            x.conv2d(w, b, stride = 1 to 1, padding = 1 to 1)
        }
    }

    private fun lqResBlock(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val h1 = x.groupNorm(
            4,
            weights.weight("$prefix.block.0.weight", device, computeDtype),
            weights.weight("$prefix.block.0.bias", device, computeDtype),
            1e-5,
        ).siluInplace()
        val c1 = conv2dPadded(h1, "$prefix.block.2", device)
        val h2 = c1.groupNorm(
            4,
            weights.weight("$prefix.block.3.weight", device, computeDtype),
            weights.weight("$prefix.block.3.bias", device, computeDtype),
            1e-5,
        ).siluInplace()
        val c2 = conv2dPadded(h2, "$prefix.block.5", device)
        x + c2
    }

    private fun runLqProjection(lqLatentIn: Tensor, pH: Int, pW: Int, device: Device): Pair<List<Tensor>, Tensor?> = tensorScope {
        var lq = lqLatentIn.to(device = device, dtype = computeDtype)
        if (lq.ndim == 5) lq = lq.select(2, 0)
        if (lqLatentUnpatchifyFactor > 1) {
            val f = lqLatentUnpatchifyFactor.toLong()
            val b = lq.size(0); val c = lq.size(1); val h = lq.size(2); val w = lq.size(3)
            lq = lq.reshape(b, c / (f * f), f, f, h, w)
                .permute(0, 1, 4, 2, 5, 3).contiguous()
                .reshape(b, c / (f * f), h * f, w * f)
        }
        val b = lq.size(0)
        val zDim = lq.size(1)
        val zAligned = if (zToPatchRatio >= 1.0) {
            if (lq.size(2) != pH.toLong() || lq.size(3) != pW.toLong()) {
                lq.interpolate2d(pH.toLong(), pW.toLong(), mode = "nearest")
            } else lq
        } else {
            val f = latentFoldFactor.toLong()
            val zh = pH.toLong() * f
            val zw = pW.toLong() * f
            val zScaled = if (lq.size(2) != zh || lq.size(3) != zw) {
                lq.interpolate2d(zh, zw, mode = "nearest")
            } else lq
            zScaled.reshape(b, zDim, pH.toLong(), f, pW.toLong(), f)
                .permute(0, 1, 3, 5, 2, 4).contiguous()
                .reshape(b, zDim * f * f, pH.toLong(), pW.toLong())
        }

        var feat = conv2dPadded(zAligned, "lq_proj.latent_proj.0", device).siluInplace()
        feat = conv2dPadded(feat, "lq_proj.latent_proj.2", device)
        for (r in 0 until lqNumResBlocks) {
            feat = lqResBlock("lq_proj.latent_proj.${3 + r}", feat, device)
        }
        val tokens = feat.permute(0, 2, 3, 1).contiguous().reshape(b, (pH * pW).toLong(), feat.size(1))
        val numOutputs = (patchDepth + lqInterval - 1) / lqInterval
        val outs = (0 until numOutputs).map { idx ->
            keep(weights.linear("lq_proj.output_heads.$idx", tokens, device, computeDtype))
        }
        val pitOut = if (pitLqInject && weights.contains("lq_proj.pit_head.weight")) {
            keep(weights.linear("lq_proj.pit_head", tokens, device, computeDtype))
        } else null
        Pair(outs, pitOut)
    }

    private fun sigmaAwareGate(prefix: String, x: Tensor, lq: Tensor, degradeSigma: Float, device: Device): Tensor = tensorScope {
        val cat = Tensor.cat(listOf(x, lq), dim = -1)
        val contentLogit = weights.linear("$prefix.content_proj", cat, device, computeDtype).float32()
        val logAlpha = weights.weight("$prefix.log_alpha", device, DType.FLOAT32)
        val sigmaOffset = -(logAlpha.exp() * degradeSigma.toDouble())
        val gate = (contentLogit + sigmaOffset).sigmoid().to(dtype = x.dtype)
        x + gate * lq
    }

    private fun swigluMlp(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val w1 = weights.linear("$prefix.w1", x, device, computeDtype).silu()
        val w3 = weights.linear("$prefix.w3", x, device, computeDtype)
        weights.linear("$prefix.w2", w1 * w3, device, computeDtype)
    }

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 1_800_000_000L)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        PidModel(
            weights = weights,
            inChannels = inChannels,
            hiddenSize = hiddenSize,
            numGroups = numGroups,
            pixelHiddenSize = pixelHiddenSize,
            pixelAttnHiddenSize = pixelAttnHiddenSize,
            pixelNumGroups = pixelNumGroups,
            patchDepth = patchDepth,
            pixelDepth = pixelDepth,
            patchSize = patchSize,
            txtEmbedDim = txtEmbedDim,
            txtMaxLength = txtMaxLength,
            lqLatentChannels = lqLatentChannels,
            lqHiddenDim = lqHiddenDim,
            lqNumResBlocks = lqNumResBlocks,
            lqInterval = lqInterval,
            srScale = srScale,
            latentSpatialDownFactor = latentSpatialDownFactor,
            lqLatentUnpatchifyFactor = lqLatentUnpatchifyFactor,
            lqConvPaddingMode = lqConvPaddingMode,
            pitLqInject = pitLqInject,
            ropeRefH = ropeRefH,
            ropeRefW = ropeRefW,
            modelSampling = newSampling,
            computeDtype = computeDtype,
            name = name,
        )

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel =
        PidModel(
            weights = newWeights,
            inChannels = inChannels,
            hiddenSize = hiddenSize,
            numGroups = numGroups,
            pixelHiddenSize = pixelHiddenSize,
            pixelAttnHiddenSize = pixelAttnHiddenSize,
            pixelNumGroups = pixelNumGroups,
            patchDepth = patchDepth,
            pixelDepth = pixelDepth,
            patchSize = patchSize,
            txtEmbedDim = txtEmbedDim,
            txtMaxLength = txtMaxLength,
            lqLatentChannels = lqLatentChannels,
            lqHiddenDim = lqHiddenDim,
            lqNumResBlocks = lqNumResBlocks,
            lqInterval = lqInterval,
            srScale = srScale,
            latentSpatialDownFactor = latentSpatialDownFactor,
            lqLatentUnpatchifyFactor = lqLatentUnpatchifyFactor,
            lqConvPaddingMode = lqConvPaddingMode,
            pitLqInject = pitLqInject,
            ropeRefH = ropeRefH,
            ropeRefW = ropeRefW,
            modelSampling = modelSampling,
            computeDtype = computeDtype,
            name = "$name$suffix",
        )

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor {
        prepareForInference(device)

        val condEntry = cond.firstOrNull()
        val lqLatent = (condEntry?.metadata?.get("lq_latent") as? Tensor)
            ?: throw IllegalArgumentException("PidModel requires 'lq_latent' in conditioning metadata — attach via PiDConditioning")
        val degradeSigma = (condEntry.metadata["degrade_sigma"] as? Number)?.toFloat() ?: 0f

        return tensorScope {
            val b = x.size(0)
            val hOrig = x.size(2).toInt()
            val wOrig = x.size(3).toInt()
            val p = patchSize
            val padH = (p - (hOrig % p)) % p
            val padW = (p - (wOrig % p)) % p
            val xDev = x.to(device = device, dtype = computeDtype)
            val xPad = if (padH > 0 || padW > 0) xDev.pad(longArrayOf(0, padW.toLong(), 0, padH.toLong())) else xDev
            val h = xPad.size(2).toInt()
            val w = xPad.size(3).toInt()
            val hs = h / p
            val ws = w / p
            val numPatches = (hs * ws).toLong()
            val p2 = (p * p).toLong()

            // 1. LQ projection features
            val (lqFeatures, pitLqFeature) = runLqProjection(lqLatent, hs, ws, device)

            // 2. Patchify x -> [B, L, C*P*P] matching F.unfold(x, p, p).transpose(1, 2)
            val xPatches = xPad.reshape(b, inChannels.toLong(), hs.toLong(), p.toLong(), ws.toLong(), p.toLong())
                .permute(0, 2, 4, 1, 3, 5).contiguous()
                .reshape(b, numPatches, inChannels.toLong() * p2)
            var s = weights.linear("s_embedder.proj", xPatches, device, computeDtype)

            // 3. Timestep embedder (max_period=10, time_factor=1.0 because modelSampling.timestep already multiplies by 1000)
            val tVal = modelSampling.timestep(sigma)
            val tSin = FluxRope.timestepEmbedding(FloatArray(b.toInt()) { tVal }, dim = 256, maxPeriod = 10.0, timeFactor = 1.0, device = device, dtype = computeDtype)
            val tEmb = weights.linear(
                "t_embedder.mlp.2",
                weights.linear("t_embedder.mlp.0", tSin, device, computeDtype).silu(),
                device,
                computeDtype,
            ).reshape(b, 1L, hiddenSize.toLong())
            val condition = tEmb.silu()

            // 4. Text conditioning (gracefully falls back to 1 zero token if no Gemma2-2B context is attached)
            val ctxRaw = condEntry.cond.let { c ->
                if (c.ndim == 3 && c.size(2) == txtEmbedDim.toLong()) {
                    val lTxt = minOf(c.size(1).toInt(), txtMaxLength).toLong()
                    c.slice(1, 0L, lTxt).to(device = device, dtype = computeDtype)
                } else {
                    Tensor.zeros(b, 1L, txtEmbedDim.toLong(), dtype = computeDtype, device = device)
                }
            }
            val lTxt = ctxRaw.size(1)
            var yEmb = weights.linear("y_embedder.proj", ctxRaw, device, computeDtype)
                .rmsNorm(weights.weight("y_embedder.norm.weight", device, computeDtype), eps)
            val yPos = weights.weight("y_pos_embedding", device, computeDtype).slice(1, 0L, lTxt)
            yEmb = yEmb + yPos

            // 5. RoPE for patch stream (2D NTK-aware) and text stream (1D)
            val (posImgCos, posImgSin) = computeNtk2dRopeCosSin(headDim, hs, ws, device)
            val txtIds = Array(lTxt.toInt()) { i -> floatArrayOf(i.toFloat()) }
            val (posTxtCos, posTxtSin) = FluxRope.computeNdCosSin(txtIds, intArrayOf(headDim), theta = 10000.0, device = device)

            // 6. Patch-level MMDiT blocks
            for (i in 0 until patchDepth) {
                if (i % lqInterval == 0) {
                    val outIdx = i / lqInterval
                    if (outIdx < lqFeatures.size) {
                        s = sigmaAwareGate("lq_proj.gate_modules.$outIdx", s, lqFeatures[outIdx], degradeSigma, device)
                    }
                }
                val bp = "patch_blocks.$i"
                val (nextS, nextY) = weights.withLayerOnDevice("$bp.", device) {
                    tensorScope {
                        val imgMod = weights.linear("$bp.adaLN_modulation_img.0", condition, device, computeDtype).chunk(6, dim = -1)
                        val txtMod = weights.linear("$bp.adaLN_modulation_txt.0", condition, device, computeDtype).chunk(6, dim = -1)

                        val xNorm1 = s.rmsNorm(weights.weight("$bp.norm_x1.weight", device, computeDtype), eps) * (imgMod[1] + 1.0) + imgMod[0]
                        val yNorm1 = yEmb.rmsNorm(weights.weight("$bp.norm_y1.weight", device, computeDtype), eps) * (txtMod[1] + 1.0) + txtMod[0]

                        val qkvX = weights.linear("$bp.attn.qkv_x", xNorm1, device, computeDtype)
                            .reshape(b, numPatches, 3L, numGroups.toLong(), headDim.toLong()).permute(2, 0, 3, 1, 4)
                        val qx = FluxRope.applyInterleavedRope(
                            qkvX.select(0, 0).rmsNorm(weights.weight("$bp.attn.q_norm_x.weight", device, computeDtype), eps),
                            posImgCos, posImgSin,
                        )
                        val kx = FluxRope.applyInterleavedRope(
                            qkvX.select(0, 1).rmsNorm(weights.weight("$bp.attn.k_norm_x.weight", device, computeDtype), eps),
                            posImgCos, posImgSin,
                        )
                        val vx = qkvX.select(0, 2)

                        val qkvY = weights.linear("$bp.attn.qkv_y", yNorm1, device, computeDtype)
                            .reshape(b, lTxt, 3L, numGroups.toLong(), headDim.toLong()).permute(2, 0, 3, 1, 4)
                        val qy = FluxRope.applyInterleavedRope(
                            qkvY.select(0, 0).rmsNorm(weights.weight("$bp.attn.q_norm_y.weight", device, computeDtype), eps),
                            posTxtCos, posTxtSin,
                        )
                        val ky = FluxRope.applyInterleavedRope(
                            qkvY.select(0, 1).rmsNorm(weights.weight("$bp.attn.k_norm_y.weight", device, computeDtype), eps),
                            posTxtCos, posTxtSin,
                        )
                        val vy = qkvY.select(0, 2)

                        // Joint attention [text, image]
                        val outJoint = Tensor.sdpa(
                            Tensor.cat(listOf(qy, qx), dim = 2),
                            Tensor.cat(listOf(ky, kx), dim = 2),
                            Tensor.cat(listOf(vy, vx), dim = 2),
                        ).transpose(1, 2).contiguous()

                        val outY = outJoint.slice(1, 0L, lTxt).reshape(b, lTxt, hiddenSize.toLong())
                        val outX = outJoint.slice(1, lTxt, lTxt + numPatches).reshape(b, numPatches, hiddenSize.toLong())

                        val s1 = s + imgMod[2] * weights.linear("$bp.attn.proj_x", outX, device, computeDtype)
                        val y1 = yEmb + txtMod[2] * weights.linear("$bp.attn.proj_y", outY, device, computeDtype)

                        val sNorm2 = s1.rmsNorm(weights.weight("$bp.norm_x2.weight", device, computeDtype), eps) * (imgMod[4] + 1.0) + imgMod[3]
                        val yNorm2 = y1.rmsNorm(weights.weight("$bp.norm_y2.weight", device, computeDtype), eps) * (txtMod[4] + 1.0) + txtMod[3]

                        val s2 = s1 + imgMod[5] * swigluMlp("$bp.mlp_x", sNorm2, device)
                        val y2 = y1 + txtMod[5] * swigluMlp("$bp.mlp_y", yNorm2, device)
                        Pair(keep(s2), keep(y2))
                    }
                }
                if (i > 0) {
                    s.close()
                    yEmb.close()
                }
                s = nextS
                yEmb = nextY
            }

            s = (tEmb + s).silu()
            if (pitLqFeature != null && weights.contains("pit_lq_gate.content_proj.weight")) {
                s = sigmaAwareGate("pit_lq_gate", s, pitLqFeature, degradeSigma, device)
            }
            val bl = b * numPatches
            val sCond = s.reshape(bl, hiddenSize.toLong())

            // 7. PixelTokenEmbedder: RGB -> pixelHiddenSize + 2D sincos -> [B*L, P^2, pixelHiddenSize]
            val posFull = compute2dSinCosPosEmbed(pixelHiddenSize, h, w, device)
            var xPixels = (weights.linear("pixel_embedder.proj", xPad.permute(0, 2, 3, 1).contiguous(), device, computeDtype) + posFull)
                .reshape(b, hs.toLong(), p.toLong(), ws.toLong(), p.toLong(), pixelHiddenSize.toLong())
                .permute(0, 1, 3, 2, 4, 5).contiguous()
                .reshape(bl, p2, pixelHiddenSize.toLong())

            // 8. Pixel-level PiT blocks (NTK-aware 2D RoPE at pixelAttnHeadDim)
            val (pitCos, pitSin) = computeNtk2dRopeCosSin(pixelAttnHeadDim, hs, ws, device)
            for (i in 0 until pixelDepth) {
                val bp = "pixel_blocks.$i"
                val prevPixels = xPixels
                val nextPixels = weights.withLayerOnDevice("$bp.", device) {
                    tensorScope {
                        val hasFusedAdaLn = weights.contains("$bp.adaLN_modulation.0.weight")
                        val modList = if (hasFusedAdaLn) {
                            weights.linear("$bp.adaLN_modulation.0", sCond, device, computeDtype)
                                .reshape(bl, p2, (6 * pixelHiddenSize).toLong())
                                .chunk(6, dim = -1)
                        } else {
                            val msa = weights.linear("$bp.adaLN_modulation_msa", sCond, device, computeDtype)
                                .reshape(bl, p2, (3 * pixelHiddenSize).toLong()).chunk(3, dim = -1)
                            val mlp = weights.linear("$bp.adaLN_modulation_mlp", sCond, device, computeDtype)
                                .reshape(bl, p2, (3 * pixelHiddenSize).toLong()).chunk(3, dim = -1)
                            listOf(msa[0], msa[1], msa[2], mlp[0], mlp[1], mlp[2])
                        }
                        val shiftMsa = modList[0]; val scaleMsa = modList[1]; val gateMsa = modList[2]
                        val shiftMlp = modList[3]; val scaleMlp = modList[4]; val gateMlp = modList[5]

                        // Compress P^2 pixel tokens -> 1 attention token per patch
                        val xNorm1 = prevPixels.rmsNorm(weights.weight("$bp.norm1.weight", device, computeDtype), eps) * (scaleMsa + 1.0) + shiftMsa
                        val xComp = weights.linear("$bp.compress_to_attn", xNorm1.reshape(bl, p2 * pixelHiddenSize.toLong()), device, computeDtype)
                            .reshape(b, numPatches, pixelAttnHiddenSize.toLong())

                        // Rotary self-attention across patches
                        val qkv = weights.linear("$bp.attn.qkv", xComp, device, computeDtype)
                            .reshape(b, numPatches, 3L, pixelNumGroups.toLong(), pixelAttnHeadDim.toLong())
                            .permute(2, 0, 3, 1, 4)
                        val q = FluxRope.applyInterleavedRope(
                            qkv.select(0, 0).rmsNorm(weights.weight("$bp.attn.q_norm.weight", device, computeDtype), eps),
                            pitCos, pitSin,
                        )
                        val k = FluxRope.applyInterleavedRope(
                            qkv.select(0, 1).rmsNorm(weights.weight("$bp.attn.k_norm.weight", device, computeDtype), eps),
                            pitCos, pitSin,
                        )
                        val v = qkv.select(0, 2)
                        val attn = Tensor.sdpa(q, k, v).transpose(1, 2).contiguous()
                            .reshape(b, numPatches, pixelAttnHiddenSize.toLong())
                        val attnProj = weights.linear("$bp.attn.proj", attn, device, computeDtype)
                            .reshape(bl, pixelAttnHiddenSize.toLong())
                        val attnExp = weights.linear("$bp.expand_from_attn", attnProj, device, computeDtype)
                            .reshape(bl, p2, pixelHiddenSize.toLong())

                        val x1 = prevPixels + gateMsa * attnExp

                        // Pixel MLP (GELU)
                        val xNorm2 = x1.rmsNorm(weights.weight("$bp.norm2.weight", device, computeDtype), eps) * (scaleMlp + 1.0) + shiftMlp
                        val mlpH = weights.linear("$bp.mlp.fc1", xNorm2, device, computeDtype).gelu(approximate = true)
                        val mlpOut = weights.linear("$bp.mlp.fc2", mlpH, device, computeDtype)
                        keep(x1 + gateMlp * mlpOut)
                    }
                }
                if (i > 0) prevPixels.close()
                xPixels = nextPixels
            }

            // 9. FinalLayer (RMSNorm -> Linear(16, 3)) & fold back to [B, 3, H_orig, W_orig]
            val finalOut = weights.linear(
                "final_layer.linear",
                xPixels.rmsNorm(weights.weight("final_layer.norm.weight", device, computeDtype), eps),
                device,
                computeDtype,
            ) // [B*L, P^2, 3]
            finalOut.reshape(b, hs.toLong(), ws.toLong(), p.toLong(), p.toLong(), inChannels.toLong())
                .permute(0, 5, 1, 3, 2, 4).contiguous()
                .reshape(b, inChannels.toLong(), h.toLong(), w.toLong())
                .slice(2, 0L, hOrig.toLong())
                .slice(3, 0L, wOrig.toLong())
                .contiguous()
                .to(dtype = x.dtype)
        }
    }
}
