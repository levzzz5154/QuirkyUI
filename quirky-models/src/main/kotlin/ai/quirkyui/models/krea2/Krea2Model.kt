package ai.quirkyui.models.krea2

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch Krea 2 (K2) Single-Stream MMDiT (`comfy/ldm/krea2/model.py`).
 *
 * Supports:
 * - Dense BF16/FP16 checkpoints AND INT8 W8A8 ConvRot quantized checkpoints
 *   (e.g. `turbo-int8-convrot-simple.safetensors`, `kroma-v0.3.1-turbo-opd-W8A8.safetensors`)
 * - 12-layer Qwen3-VL-4B `txtfusion` (2 layerwise + projector + 2 refiner) + `txtmlp`
 * - 28 SingleStreamBlocks with AdaLN-single `DoubleSharedModulation`, GQA (48 Q / 12 KV heads),
 *   zero-centered `(1 + scale)` RMSNorm (eps=1e-5), per-head QK-norm, sigmoid-gated attention,
 *   SwiGLU MLP, and 3-axis Flux RoPE (`axes=[32, 48, 48]`, `theta=1000`)
 * - Optional `reference_latents` editing (`index_timestep_zero` / `index`)
 * - Automatic `comfy-aimdo` VBAR per-block streaming on 12 GB VRAM & Comfy Kitchen INT8 attention
 */
class Krea2Model(
    val weights: WeightStore,
    val features: Int = 6144,
    val tdim: Int = 256,
    val txtdim: Int = 2560,
    val heads: Int = 48,
    val kvheads: Int = 12,
    val layers: Int = 28,
    val patch: Int = 2,
    val channels: Int = 16,
    val theta: Double = 1000.0,
    val txtlayers: Int = 12,
    val txtheads: Int = 20,
    val txtkvheads: Int = 20,
    val defaultRefMethod: String? = "index_timestep_zero",
    override val modelSampling: ModelSampling = ModelSamplingFlux(shift = 1.15f),
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Krea 2",
) : DiffusionModel {

    override val latentFormat: LatentFormat = LatentFormat.Wan21
    override val weightStore: WeightStore get() = weights

    private val headDim: Int = features / heads // 128
    private val axesDim: IntArray = intArrayOf(
        headDim - 12 * (headDim / 16), // 32
        6 * (headDim / 16),            // 48
        6 * (headDim / 16),            // 48
    )

    override fun prepareForInference(device: Device) {
        // Reserve ~3.0 GB for activations, KV/attn workspaces, and VBAR streaming buffer
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 3_000_000_000L)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        Krea2Model(
            weights = weights,
            features = features,
            tdim = tdim,
            txtdim = txtdim,
            heads = heads,
            kvheads = kvheads,
            layers = layers,
            patch = patch,
            channels = channels,
            theta = theta,
            txtlayers = txtlayers,
            txtheads = txtheads,
            txtkvheads = txtkvheads,
            defaultRefMethod = defaultRefMethod,
            modelSampling = newSampling,
            computeDtype = computeDtype,
            name = name,
        )

    /** Reference RMSNorm: `(1 + scale)` weight convention in float32, eps=1e-5, cast back to computeDtype. */
    private fun rmsNorm(x: Tensor, scaleKey: String, device: Device): Tensor = tensorScope {
        val w = weights.weight(scaleKey, device, DType.FLOAT32) + 1.0
        x.float32().rmsNorm(w, 1e-5).to(dtype = x.dtype)
    }

    private val timestepFreqsCache = java.util.concurrent.ConcurrentHashMap<Device, Tensor>()

    private fun getTimestepFreqs(device: Device): Tensor = timestepFreqsCache.computeIfAbsent(device) { dev ->
        val half = tdim / 2
        val freqs = FloatArray(half) { i ->
            exp(-ln(10000.0) * i.toDouble() / half.toDouble()).toFloat()
        }
        untrackedScope { Tensor.fromFloatArray(freqs, 1L, half.toLong()).to(dev) }
    }

    /** Flux `timestep_embedding(t, dim=256, max_period=10000, time_factor=1000.0)` -> `[B, 1, tdim]`. */
    private fun timestepEmbedding(tVal: Float, batchSize: Int, device: Device): Tensor = tensorScope {
        val scaledT = tVal * 1000.0f
        val ts = CudaGraphCaptureContext.scalarTimestepOnGpu(batchSize, scale = 1000.0)
            ?: Tensor.fromFloatArray(FloatArray(batchSize) { scaledT }, batchSize.toLong(), 1L).to(device)
        val fr = getTimestepFreqs(device)
        val args = ts * fr
        Tensor.cat(listOf(args.cos(), args.sin()), dim = -1).unsqueeze(1).to(dtype = computeDtype)
    }

    /**
     * Exact 3-axis Flux `EmbedND` RoPE (`axes = [32, 48, 48]`, `theta = 1000`).
     * Returns `(cos, sin)` each of shape `[1, 1, L, headDim/2]` in float32 for adjacent-pair rotation.
     */
    private fun buildFluxRope3D(
        posAxis0: FloatArray,
        posAxis1: FloatArray,
        posAxis2: FloatArray,
        device: Device,
    ): Pair<Tensor, Tensor> = tensorScope {
        val seqLen = posAxis0.size.toLong()
        val axesPos = arrayOf(posAxis0, posAxis1, posAxis2)
        val cosParts = ArrayList<Tensor>(3)
        val sinParts = ArrayList<Tensor>(3)

        for (ax in 0 until 3) {
            val d = axesDim[ax]
            val half = d / 2
            val omega = FloatArray(half) { k ->
                // Exact match to torch.linspace(0, (d - 2) / d, steps=d//2, dtype=float64)
                val scale = (2.0 * k) / d.toDouble()
                (1.0 / theta.pow(scale)).toFloat()
            }
            val posT = Tensor.fromFloatArray(axesPos[ax], seqLen, 1L).to(device)
            val omegaT = Tensor.fromFloatArray(omega, 1L, half.toLong()).to(device)
            val ang = posT * omegaT // [L, half]
            cosParts.add(ang.cos())
            sinParts.add(ang.sin())
        }

        val cos = Tensor.cat(cosParts, dim = -1).unsqueeze(0).unsqueeze(0).contiguous() // [1, 1, L, 64]
        val sin = Tensor.cat(sinParts, dim = -1).unsqueeze(0).unsqueeze(0).contiguous() // [1, 1, L, 64]
        cos to sin
    }

    /** Exact Flux adjacent-pair RoPE (`comfy/ldm/flux/math.py`). `x`: `[B, H, L, D]`, `cos/sin`: `[1, 1, L, D/2]`. */
    private fun applyFluxRope(x: Tensor, cos: Tensor, sin: Tensor): Tensor = tensorScope {
        val b = x.size(0); val h = x.size(1); val l = x.size(2); val d = x.size(3)
        val x32 = x.float32().reshape(b, h, l, d / 2, 2)
        val x0 = x32.select(-1, 0)
        val x1 = x32.select(-1, 1)
        val out0 = x0 * cos - x1 * sin
        val out1 = x0 * sin + x1 * cos
        Tensor.stack(listOf(out0, out1), dim = -1).reshape(b, h, l, d).to(dtype = x.dtype)
    }

    private fun runSwiGLU(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val g = weights.linear("$prefix.gate", x, device, computeDtype).silu()
        val u = weights.linear("$prefix.up", x, device, computeDtype)
        weights.linear("$prefix.down", g * u, device, computeDtype)
    }

    private fun runAttention(
        prefix: String,
        x: Tensor,
        numHeads: Int,
        numKvHeads: Int,
        ropeCos: Tensor?,
        ropeSin: Tensor?,
        device: Device,
    ): Tensor = tensorScope {
        val b = x.size(0); val l = x.size(1); val dim = x.size(2)
        val hD = (dim / numHeads).toLong()
        val nH = numHeads.toLong()
        val nKV = numKvHeads.toLong()

        var q = weights.linear("$prefix.wq", x, device, computeDtype)
            .reshape(b, l, nH, hD).transpose(1, 2) // [B, H, L, D]
        var k = weights.linear("$prefix.wk", x, device, computeDtype)
            .reshape(b, l, nKV, hD).transpose(1, 2) // [B, KV, L, D]
        var v = weights.linear("$prefix.wv", x, device, computeDtype)
            .reshape(b, l, nKV, hD).transpose(1, 2) // [B, KV, L, D]
        val gate = weights.linear("$prefix.gate", x, device, computeDtype)

        q = rmsNorm(q, "$prefix.qknorm.qnorm.scale", device)
        k = rmsNorm(k, "$prefix.qknorm.knorm.scale", device)

        if (ropeCos != null && ropeSin != null) {
            q = applyFluxRope(q, ropeCos, ropeSin)
            k = applyFluxRope(k, ropeCos, ropeSin)
        }
        if (numKvHeads != numHeads) {
            val rep = (numHeads / numKvHeads).toLong()
            k = k.repeatInterleave(rep, dim = 1)
            v = v.repeatInterleave(rep, dim = 1)
        }

        val attn = Tensor.sdpa(q, k, v)
            .transpose(1, 2).contiguous().reshape(b, l, dim)
        weights.linear("$prefix.wo", attn * gate.sigmoid(), device, computeDtype)
    }

    private fun runTextFusionBlock(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val h1 = rmsNorm(x, "$prefix.prenorm.scale", device)
        val x1 = x + runAttention("$prefix.attn", h1, txtheads, txtkvheads, null, null, device)
        val h2 = rmsNorm(x1, "$prefix.postnorm.scale", device)
        x1 + runSwiGLU("$prefix.mlp", h2, device)
    }

    /** Runs `txtfusion` (2 layerwise + projector + 2 refiner) + `txtmlp`: `[B, seq, 12*2560]` -> `[B, seq, 6144]`. */
    private fun projectContext(rawContext: Tensor, device: Device): Tensor = tensorScope {
        val b = rawContext.size(0)
        val seq = rawContext.size(1)
        val fused = rawContext.size(2).toInt()
        val expected = txtlayers * txtdim
        require(fused == expected) {
            "Krea 2 expects conditioning with ${txtlayers}x${txtdim}=$expected features (a $txtlayers-layer Qwen3-VL-4B stack), " +
                "but got $fused. Load the text encoder with CLIPLoader type 'krea2'."
        }

        var x = rawContext.to(device = device, dtype = computeDtype)
            .reshape(b * seq, txtlayers.toLong(), txtdim.toLong())

        for (i in 0 until 2) {
            val bp = "txtfusion.layerwise_blocks.$i"
            x = weights.withLayerOnDevice("$bp.", device) {
                runTextFusionBlock(bp, x.contiguous(), device)
            }
        }

        // (B*seq, 12, 2560) -> (B, seq, 2560, 12) -> projector(12 -> 1) -> (B, seq, 2560)
        x = x.reshape(b, seq, txtlayers.toLong(), txtdim.toLong()).transpose(2, 3)
        x = weights.linear("txtfusion.projector", x, device, computeDtype).squeeze(-1)

        for (i in 0 until 2) {
            val bp = "txtfusion.refiner_blocks.$i"
            x = weights.withLayerOnDevice("$bp.", device) {
                runTextFusionBlock(bp, x, device)
            }
        }

        // txtmlp: RMSNorm -> Linear -> GELU(tanh) -> Linear
        val h = rmsNorm(x, "txtmlp.0.scale", device)
        val h1 = weights.linear("txtmlp.1", h, device, computeDtype).gelu(approximate = true)
        weights.linear("txtmlp.3", h1, device, computeDtype)
    }

    override fun prepareConditioning(cond: Conditioning, device: Device): Conditioning {
        return cond.map { entry ->
            if (entry.metadata["krea2_projected"] == true) {
                entry
            } else {
                val projected = untrackedScope { projectContext(entry.cond, device).cpu() }
                val newMeta = LinkedHashMap<String, Any?>(entry.metadata)
                newMeta["krea2_projected"] = true
                ConditioningEntry(projected, newMeta)
            }
        }
    }

    private data class PatchifiedImg(
        val tokens: Tensor,
        val pos0: FloatArray,
        val pos1: FloatArray,
        val pos2: FloatArray,
        val hPatches: Int,
        val wPatches: Int,
    )

    private fun processImg(x4d: Tensor, index: Int): PatchifiedImg {
        val b = x4d.size(0); val c = x4d.size(1); val hOrig = x4d.size(2).toInt(); val wOrig = x4d.size(3).toInt()
        val padH = (patch - hOrig % patch) % patch
        val padW = (patch - wOrig % patch) % patch
        val padded = if (padH > 0 || padW > 0) {
            x4d.pad(longArrayOf(0, padW.toLong(), 0, padH.toLong()), mode = "constant", value = 0.0)
        } else x4d
        val hP = (hOrig + padH) / patch
        val wP = (wOrig + padW) / patch
        val nTok = hP * wP
        val tokens = padded
            .reshape(b, c, hP.toLong(), patch.toLong(), wP.toLong(), patch.toLong())
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .reshape(b, nTok.toLong(), c * patch * patch)

        val p0 = FloatArray(nTok) { index.toFloat() }
        val p1 = FloatArray(nTok)
        val p2 = FloatArray(nTok)
        var k = 0
        for (yy in 0 until hP) {
            for (xx in 0 until wP) {
                p1[k] = yy.toFloat()
                p2[k] = xx.toFloat()
                k++
            }
        }
        return PatchifiedImg(tokens, p0, p1, p2, hP, wP)
    }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = tensorScope {
        val temporal = x.ndim == 5
        val b5 = if (temporal) x.size(0) else 0L
        val t5 = if (temporal) x.size(2) else 1L
        val x4d = if (temporal) {
            x.permute(0, 2, 1, 3, 4).contiguous().reshape(b5 * t5, x.size(1), x.size(3), x.size(4))
        } else x

        val bs = x4d.size(0)
        val hOrig = x4d.size(2)
        val wOrig = x4d.size(3)

        // 1. Patchify image + optional reference latents
        val mainImg = processImg(x4d.to(device = device, dtype = computeDtype), index = 0)
        val imgTokens = mainImg.tokens.size(1)

        val entry = cond.first()
        @Suppress("UNCHECKED_CAST")
        val refLatents = entry.metadata["reference_latents"] as? List<Tensor>
        val refMethod = (entry.metadata["reference_latents_method"] as? String) ?: defaultRefMethod

        val imgTokenParts = mutableListOf(mainImg.tokens)
        val imgPos0Parts = mutableListOf(mainImg.pos0)
        val imgPos1Parts = mutableListOf(mainImg.pos1)
        val imgPos2Parts = mutableListOf(mainImg.pos2)
        var timestepZeroIndex: Long? = null

        if (refMethod != null && !refLatents.isNullOrEmpty()) {
            refLatents.forEachIndexed { idx, rawRef ->
                val refScaled = latentFormat.processIn(rawRef.to(device = device, dtype = computeDtype))
                val ref4d = if (refScaled.ndim == 5) {
                    refScaled.permute(0, 2, 1, 3, 4).contiguous()
                        .reshape(refScaled.size(0) * refScaled.size(2), refScaled.size(1), refScaled.size(3), refScaled.size(4))
                } else refScaled
                val refBatched = if (ref4d.size(0) < bs) ref4d.repeat(bs, 1L, 1L, 1L) else ref4d
                val pRef = processImg(refBatched, index = idx + 1)
                imgTokenParts.add(pRef.tokens)
                imgPos0Parts.add(pRef.pos0)
                imgPos1Parts.add(pRef.pos1)
                imgPos2Parts.add(pRef.pos2)
            }
            if (refMethod == "index_timestep_zero") {
                timestepZeroIndex = imgTokens
            }
        }

        val imgCat = if (imgTokenParts.size == 1) imgTokenParts[0] else Tensor.cat(imgTokenParts, dim = 1)
        val imgEmb = weights.linear("first", imgCat, device, computeDtype)

        // 2. Timestep embedding -> t [B, 1, 6144], tvec [B, 1, 6*6144] (and t=0 branch if index_timestep_zero)
        val tStep = modelSampling.timestep(sigma)
        val tEmb = timestepEmbedding(tStep, bs.toInt(), device)
        val t = weights.linear("tmlp.2", weights.linear("tmlp.0", tEmb, device, computeDtype).gelu(approximate = true), device, computeDtype)
        val tvecMain = weights.linear("tproj.1", t.gelu(approximate = true), device, computeDtype)
        val tvecRef = if (timestepZeroIndex != null) {
            val t0Emb = timestepEmbedding(0f, bs.toInt(), device)
            val t0 = weights.linear("tmlp.2", weights.linear("tmlp.0", t0Emb, device, computeDtype).gelu(approximate = true), device, computeDtype)
            weights.linear("tproj.1", t0.gelu(approximate = true), device, computeDtype)
        } else null

        // 3. Text conditioning (either pre-projected in prepareConditioning or projected on the fly)
        var txtEmb = if (entry.metadata["krea2_projected"] == true) {
            entry.cond.to(device = device, dtype = computeDtype)
        } else {
            projectContext(entry.cond, device)
        }
        if (txtEmb.size(0) < bs) {
            txtEmb = txtEmb.repeat(bs, 1L, 1L)
        }
        val txtLen = txtEmb.size(1)

        // 4. Concatenate [text, img] and build 3-axis Flux RoPE
        var combined = Tensor.cat(listOf(txtEmb, imgEmb), dim = 1)
        val totalLen = combined.size(1).toInt()
        val tZeroIdx = timestepZeroIndex?.let { it + txtLen }

        val pos0 = FloatArray(totalLen)
        val pos1 = FloatArray(totalLen)
        val pos2 = FloatArray(totalLen)
        var cursor = txtLen.toInt() // text tokens sit at (0, 0, 0)
        for (pIdx in imgPos0Parts.indices) {
            val a0 = imgPos0Parts[pIdx]; val a1 = imgPos1Parts[pIdx]; val a2 = imgPos2Parts[pIdx]
            a0.copyInto(pos0, cursor)
            a1.copyInto(pos1, cursor)
            a2.copyInto(pos2, cursor)
            cursor += a0.size
        }
        val (ropeCos, ropeSin) = buildFluxRope3D(pos0, pos1, pos2, device)

        // 5. 28 Single-Stream Transformer Blocks with automatic comfy-aimdo VBAR per-layer streaming!
        combined = TransformerBlockContext.onBoundary(0, layers, combined, tokenStart = txtLen, tokenEnd = txtLen + imgTokens, patchSize = patch)
        for (i in 0 until layers) {
            val bp = "blocks.$i"
            val nextCombined = weights.withLayerOnDevice("$bp.", device) {
                tensorScope {
                    val modLin = weights.weight("$bp.mod.lin", device, computeDtype)
                    val mods = (tvecMain + modLin).chunk(6, dim = -1)
                    val prescale = mods[0]; val preshift = mods[1]; val pregate = mods[2]
                    val postscale = mods[3]; val postshift = mods[4]; val postgate = mods[5]

                    if (tZeroIdx != null && tvecRef != null) {
                        val refMods = (tvecRef + modLin).chunk(6, dim = -1)
                        val rPreS = refMods[0]; val rPreSh = refMods[1]; val rPreG = refMods[2]
                        val rPostS = refMods[3]; val rPostSh = refMods[4]; val rPostG = refMods[5]
                        val preNorm = rmsNorm(combined, "$bp.prenorm.scale", device)
                        val preA = preNorm.slice(1, 0, tZeroIdx) * (prescale + 1.0) + preshift
                        val preB = preNorm.slice(1, tZeroIdx, combined.size(1)) * (rPreS + 1.0) + rPreSh
                        val attn = runAttention("$bp.attn", Tensor.cat(listOf(preA, preB), dim = 1), heads, kvheads, ropeCos, ropeSin, device)
                        val attnGated = Tensor.cat(
                            listOf(
                                attn.slice(1, 0, tZeroIdx) * pregate,
                                attn.slice(1, tZeroIdx, attn.size(1)) * rPreG,
                            ),
                            dim = 1,
                        )
                        val x1 = combined + attnGated

                        val postNorm = rmsNorm(x1, "$bp.postnorm.scale", device)
                        val postA = postNorm.slice(1, 0, tZeroIdx) * (postscale + 1.0) + postshift
                        val postB = postNorm.slice(1, tZeroIdx, x1.size(1)) * (rPostS + 1.0) + rPostSh
                        val mlp = runSwiGLU("$bp.mlp", Tensor.cat(listOf(postA, postB), dim = 1), device)
                        val mlpGated = Tensor.cat(
                            listOf(
                                mlp.slice(1, 0, tZeroIdx) * postgate,
                                mlp.slice(1, tZeroIdx, mlp.size(1)) * rPostG,
                            ),
                            dim = 1,
                        )
                        x1 + mlpGated
                    } else {
                        val pre = rmsNorm(combined, "$bp.prenorm.scale", device) * (prescale + 1.0) + preshift
                        val attn = runAttention("$bp.attn", pre, heads, kvheads, ropeCos, ropeSin, device)
                        val x1 = combined.addcmul(pregate, attn)

                        val post = rmsNorm(x1, "$bp.postnorm.scale", device) * (postscale + 1.0) + postshift
                        val mlp = runSwiGLU("$bp.mlp", post, device)
                        x1.addcmul(postgate, mlp)
                    }
                }
            }
            release(combined)
            combined = TransformerBlockContext.onBoundary(i + 1, layers, nextCombined, tokenStart = txtLen, tokenEnd = txtLen + imgTokens, patchSize = patch)
        }

        // 6. LastLayer: SimpleModulation -> RMSNorm -> Linear -> unpatchify image tokens
        val lastModLin = weights.weight("last.modulation.lin", device, computeDtype).unsqueeze(0) // [1, 2, features]
        val (lastScale, lastShift) = (t + lastModLin).chunk(2, dim = 1)
        val imgSlice = combined.slice(1, txtLen, txtLen + imgTokens)
        val normedLast = rmsNorm(imgSlice, "last.norm.scale", device) * (lastScale + 1.0) + lastShift
        val outTokens = weights.linear("last.linear", normedLast, device, computeDtype)

        val hP = mainImg.hPatches.toLong()
        val wP = mainImg.wPatches.toLong()
        var out = outTokens
            .reshape(bs, hP, wP, channels.toLong(), patch.toLong(), patch.toLong())
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .reshape(bs, channels.toLong(), hP * patch, wP * patch)
            .slice(2, 0, hOrig)
            .slice(3, 0, wOrig)

        if (temporal) {
            out = out.reshape(b5, t5, channels.toLong(), hOrig, wOrig).permute(0, 2, 1, 3, 4).contiguous()
        }
        out
    }
}
