package ai.quirkyui.plugins.microraptor

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File
import kotlin.math.PI
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch `dinac3_96` Autoencoder (`vae/dinac3_96.safetensors`):
 * 96 channels at stride 16, whitened.
 *
 * - **Encoder:** DINOv3-B ViT (12 layers, hidden=768, 12 heads, 4 register tokens, patch=16, 2D RoPE)
 *   concatenating all 12 layers' normed patch tokens -> standardize -> Linear(9216, 96) -> whiten.
 * - **Decoder:** unwhiten -> 1x1 conv (96->1152) -> 4-block RoPE ViT trunk (interleaved Flux RoPE!)
 *   -> ConvUpHead (ChannelRMSNorm + 4x native `convTranspose2d(k=4, s=2, p=1)` + 12 ResBlocks -> RGB).
 */
class Dinac3Vae(
    val weights: WeightStore,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "DiNAC3-96 VAE",
) : VaeModel {

    override val spatialDownscaleRatio: Int = 16
    override val latentChannels: Int = CHANNELS
    override val weightStore: WeightStore get() = weights

    companion object {
        private val logger = LoggerFactory.getLogger(Dinac3Vae::class.java)
        const val WIDTH = 1152
        const val HEADS = 18
        const val HEAD_DIM = WIDTH / HEADS // 64
        const val CHANNELS = 96

        fun isDinac3(entries: Map<String, SafetensorEntry>): Boolean =
            "decoder.conv_up_head.handoff_proj.weight" in entries && "latent_std" in entries

        fun load(file: File): Dinac3Vae {
            logger.info("Loading DiNAC3-96 VAE: {}", file.name)
            SafetensorsFile(file).use { st ->
                val weights = WeightStore.loadFromSafetensors(st, file.name, floatTargetDtype = DType.BFLOAT16)
                logger.info("Loaded DiNAC3-96 VAE '{}' ({} MB)", file.name, weights.estimatedVramBytes / (1024 * 1024))
                return Dinac3Vae(weights, DType.BFLOAT16, "${file.name} (DiNAC3-96)")
            }
        }
    }

    /** Interleaved Flux-style 2D RoPE matching `comfy.quant_ops.ck.apply_rope(q, k, rope)` in `vae.py`. */
    private fun buildDecoderRope(h: Int, w: Int, device: Device): Tensor = tensorScope {
        val qDim = HEAD_DIM / 4 // 16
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
        val angles = Tensor.cat(
            listOf(
                Tensor.fromFloatArray(ys, n.toLong(), 1L).to(device) * fT,
                Tensor.fromFloatArray(xs, n.toLong(), 1L).to(device) * fT,
            ),
            dim = 1,
        ) // [N, 32]
        val c = angles.cos()
        val s = angles.sin()
        // [1, 1, N, 32, 2, 2]
        Tensor.stack(listOf(c, -s, s, c), dim = -1).reshape(1L, 1L, n.toLong(), (HEAD_DIM / 2).toLong(), 2L, 2L)
    }

    private fun applyInterleavedRope(x: Tensor, freqsCis: Tensor): Tensor = tensorScope {
        // Exact match to comfy/ldm/flux/math.py `_apply_rope1`:
        // x [B, H, L, D] -> x_ [B, H, L, D/2, 1, 2]
        val b = x.size(0); val h = x.size(1); val l = x.size(2); val d = x.size(3)
        val xPair = x.float32().reshape(b, h, l, d / 2, 1L, 2L)
        val x0 = xPair.select(-1, 0) // [B, H, L, D/2, 1]
        val x1 = xPair.select(-1, 1) // [B, H, L, D/2, 1]
        val f0 = freqsCis.select(-1, 0) // [1, 1, L, D/2, 2]
        val f1 = freqsCis.select(-1, 1) // [1, 1, L, D/2, 2]
        val out = f0 * x0 + f1 * x1 // [B, H, L, D/2, 2]
        out.reshape(b, h, l, d).to(dtype = x.dtype)
    }

    private fun channelRmsNorm(x: Tensor, prefix: String, affine: Boolean, device: Device): Tensor = tensorScope {
        val sqMean = x.float32().pow(2.0).mean(longArrayOf(1), keepDim = true)
        val normed = x * (sqMean + 1e-6).rsqrt().to(dtype = x.dtype)
        if (!affine) return@tensorScope normed
        val w = weights.weight("$prefix.weight", device, x.dtype).reshape(1L, x.size(1), 1L, 1L)
        val b = weights.weight("$prefix.bias", device, x.dtype).reshape(1L, x.size(1), 1L, 1L)
        normed * w + b
    }

    private fun resBlock(x: Tensor, prefix: String, device: Device): Tensor = tensorScope {
        val h1 = channelRmsNorm(x, "$prefix.norm1", affine = true, device = device).silu()
        val c1 = h1.conv2d(
            weights.weight("$prefix.conv1.weight", device, computeDtype),
            weights.opt("$prefix.conv1.bias")?.to(device, computeDtype),
            padding = 1 to 1,
        )
        val h2 = channelRmsNorm(c1, "$prefix.norm2", affine = true, device = device).silu()
        val c2 = h2.conv2d(
            weights.weight("$prefix.conv2.weight", device, computeDtype),
            weights.opt("$prefix.conv2.bias")?.to(device, computeDtype),
            padding = 1 to 1,
        )
        val skip = if (weights.contains("$prefix.shortcut.weight")) {
            x.conv2d(
                weights.weight("$prefix.shortcut.weight", device, computeDtype),
                weights.opt("$prefix.shortcut.bias")?.to(device, computeDtype),
            )
        } else x
        skip + c2
    }

    private fun convTransposeUpsample(x: Tensor, prefix: String, device: Device): Tensor = tensorScope {
        x.convTranspose2d(
            weight = weights.weight("$prefix.weight", device, computeDtype),
            bias = weights.opt("$prefix.bias")?.to(device, computeDtype),
            stride = 2 to 2,
            padding = 1 to 1,
        )
    }

    private fun decodeInternal(latent: Tensor, clampTo01: Boolean): Tensor {
        val device = Device.default()
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 1_200_000_000L)

        return untrackedScope {
            tensorScope {
                var z = latent.to(device = device, dtype = computeDtype)
                if (z.ndim == 5) z = z.select(2, 0)
                val b = z.size(0)
                val h = z.size(2).toInt()
                val w = z.size(3).toInt()
                val n = (h * w).toLong()

                val lStd = weights.weight("latent_std", device, computeDtype)
                val lMean = weights.weight("latent_mean", device, computeDtype)
                z = z * lStd + lMean

                // 1. latent_up: Conv2d(96 -> 1152, k=1) -> [B, N, 1152]
                var x = z.conv2d(
                    weights.weight("decoder.latent_up.weight", device, computeDtype),
                    weights.opt("decoder.latent_up.bias")?.to(device, computeDtype),
                ).reshape(b, WIDTH.toLong(), n).transpose(1, 2)

                // 2. 4-block ViT trunk with interleaved 2D RoPE
                val rope = buildDecoderRope(h, w, device)
                for (i in 0 until 4) {
                    val tp = "decoder.trunk.$i"
                    x = tensorScope {
                        val aIn = x.rmsNorm(weights.weight("$tp.attn_norm1.weight", device, computeDtype), 1e-6)
                        val qkvChunks = weights.linear("$tp.attn.qkv", aIn, device, computeDtype).chunk(3, dim = -1)
                        val q = qkvChunks[0].reshape(b, n, HEADS.toLong(), HEAD_DIM.toLong()).transpose(1, 2)
                            .rmsNorm(weights.weight("$tp.attn.q_norm.weight", device, computeDtype), 1e-6)
                        val k = qkvChunks[1].reshape(b, n, HEADS.toLong(), HEAD_DIM.toLong()).transpose(1, 2)
                            .rmsNorm(weights.weight("$tp.attn.k_norm.weight", device, computeDtype), 1e-6)
                        val v = qkvChunks[2].reshape(b, n, HEADS.toLong(), HEAD_DIM.toLong()).transpose(1, 2)
                        val qR = applyInterleavedRope(q, rope)
                        val kR = applyInterleavedRope(k, rope)
                        val attn = Tensor.sdpa(qR, kR, v)
                            .transpose(1, 2).contiguous().reshape(b, n, WIDTH.toLong())
                        val aOut = weights.linear("$tp.attn.proj_out", attn, device, computeDtype)
                            .rmsNorm(weights.weight("$tp.attn_norm2.weight", device, computeDtype), 1e-6)
                        val x1 = x + aOut

                        val mIn = x1.rmsNorm(weights.weight("$tp.mlp_norm1.weight", device, computeDtype), 1e-6)
                        val up = weights.linear("$tp.mlp.up", mIn, device, computeDtype).gelu(approximate = false)
                        val down = weights.linear("$tp.mlp.down", up, device, computeDtype)
                            .rmsNorm(weights.weight("$tp.mlp_norm2.weight", device, computeDtype), 1e-6)
                        x1 + down
                    }
                }

                // 3. ConvUpHead: [B, 1152, H, W] -> 16x upsample -> [B, 3, H*16, W*16]
                var feat = x.transpose(1, 2).contiguous().reshape(b, WIDTH.toLong(), h.toLong(), w.toLong())
                val hp = "decoder.conv_up_head"
                feat = channelRmsNorm(feat, "$hp.handoff_norm", affine = false, device = device)
                feat = feat.conv2d(
                    weights.weight("$hp.handoff_proj.weight", device, computeDtype),
                    weights.opt("$hp.handoff_proj.bias")?.to(device, computeDtype),
                )
                feat = convTransposeUpsample(feat, "$hp.handoff_upsample", device)

                for (i in 0 until 12) {
                    feat = resBlock(feat, "$hp.blocks.$i", device)
                    if (i % 3 == 2 && (i / 3) < 3) {
                        feat = convTransposeUpsample(feat, "$hp.upsamples.${i / 3}", device)
                    }
                }

                feat = channelRmsNorm(feat, "$hp.out_norm", affine = true, device = device).silu()
                val rgb = feat.conv2d(
                    weights.weight("$hp.out_proj.weight", device, computeDtype),
                    weights.opt("$hp.out_proj.bias")?.to(device, computeDtype),
                    padding = 1 to 1,
                )

                val mapped = (rgb.float32() + 1.0) * 0.5
                val out = if (clampTo01) mapped.clamp(0.0, 1.0) else mapped
                out.permute(0, 2, 3, 1).contiguous().cpu().detachFromScope()
            }
        }
    }

    override fun decode(latent: Tensor): ImageBatch = ImageBatch(decodeInternal(latent, clampTo01 = true))

    override fun decodeRaw(latent: Tensor): Tensor = decodeInternal(latent, clampTo01 = false)

    /** DINOv3-B Encoder for img2img / `VAEEncode`. */
    override fun encode(image: ImageBatch): Tensor {
        val device = Device.default()
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 1_200_000_000L)

        return untrackedScope {
            tensorScope {
                // ImageBatch is [B, H, W, 3] in [0, 1]
                val b = image.batchSize.toLong()
                val height = image.height
                val width = image.width
                val ph = height / 16
                val pw = width / 16
                val numPatches = (ph * pw).toLong()

                val pixMean = weights.weight("encoder.pixel_mean", device, computeDtype)
                val pixStd = weights.weight("encoder.pixel_std", device, computeDtype)
                val imgNchw = image.tensor.to(device = device, dtype = computeDtype).permute(0, 3, 1, 2).contiguous()
                val normImg = (imgNchw - pixMean) / pixStd

                // Patch embeddings + cls + 4 register tokens
                val bp = "encoder.backbone"
                val patches = normImg.conv2d(
                    weights.weight("$bp.embeddings.patch_embeddings.weight", device, computeDtype),
                    weights.opt("$bp.embeddings.patch_embeddings.bias")?.to(device, computeDtype),
                    stride = 16 to 16,
                ).reshape(b, 768L, numPatches).transpose(1, 2)
                val cls = weights.weight("$bp.embeddings.cls_token", device, computeDtype).expand(b, 1L, 768L)
                val reg = weights.weight("$bp.embeddings.register_tokens", device, computeDtype).expand(b, 4L, 768L)
                var x = Tensor.cat(listOf(cls, reg, patches), dim = 1) // [B, 5 + numPatches, 768]
                val numPrefix = 5L
                val totalTokens = numPrefix + numPatches

                // DINOv3 2D RoPE with bf16-rounded periods (matching `vae.py:38-43`)
                val periodsF = FloatArray(16) { i ->
                    val raw = 100.0.pow(i.toDouble() / 16.0).toFloat()
                    val bits = java.lang.Float.floatToRawIntBits(raw)
                    val lsb = (bits ushr 16) and 1
                    java.lang.Float.intBitsToFloat((bits + 0x7FFF + lsb) and 0xFFFF0000.toInt())
                }
                val anglesArr = FloatArray(numPatches.toInt() * 64)
                var pIdx = 0
                for (yy in 0 until ph) {
                    val cy = 2.0 * ((yy + 0.5) / ph) - 1.0
                    for (xx in 0 until pw) {
                        val cx = 2.0 * ((xx + 0.5) / pw) - 1.0
                        val base = pIdx * 64
                        for (k in 0 until 16) {
                            val ay = (2.0 * PI * cy / periodsF[k]).toFloat()
                            val ax = (2.0 * PI * cx / periodsF[k]).toFloat()
                            anglesArr[base + k] = ay
                            anglesArr[base + 16 + k] = ax
                            anglesArr[base + 32 + k] = ay
                            anglesArr[base + 48 + k] = ax
                        }
                        pIdx++
                    }
                }
                val angT = Tensor.fromFloatArray(anglesArr, 1L, 1L, numPatches, 64L).to(device)
                val cosR = angT.cos().to(dtype = computeDtype)
                val sinR = angT.sin().to(dtype = computeDtype)

                fun applyDinoRope(t: Tensor): Tensor = tensorScope {
                    val pref = t.slice(2, 0, numPrefix)
                    val pat = t.slice(2, numPrefix, totalTokens)
                    val halves = pat.chunk(2, dim = -1)
                    val rot = pat * cosR + Tensor.cat(listOf(-halves[1], halves[0]), dim = -1) * sinR
                    Tensor.cat(listOf(pref, rot), dim = 2)
                }

                val normW = weights.weight("$bp.norm.weight", device, computeDtype)
                val normB = weights.weight("$bp.norm.bias", device, computeDtype)
                val features = ArrayList<Tensor>(12)

                for (i in 0 until 12) {
                    val lp = "$bp.layer.$i"
                    x = tensorScope {
                        val n1 = x.layerNorm(
                            longArrayOf(768L),
                            weights.weight("$lp.norm1.weight", device, computeDtype),
                            weights.weight("$lp.norm1.bias", device, computeDtype),
                            1e-5,
                        )
                        val q = applyDinoRope(
                            weights.linear("$lp.attention.q_proj", n1, device, computeDtype)
                                .reshape(b, totalTokens, 12L, 64L).transpose(1, 2)
                        )
                        val k = applyDinoRope(
                            weights.linear("$lp.attention.k_proj", n1, device, computeDtype)
                                .reshape(b, totalTokens, 12L, 64L).transpose(1, 2)
                        )
                        val v = weights.linear("$lp.attention.v_proj", n1, device, computeDtype)
                            .reshape(b, totalTokens, 12L, 64L).transpose(1, 2)
                        val attn = Tensor.sdpa(q, k, v).transpose(1, 2).contiguous().reshape(b, totalTokens, 768L)
                        val aOut = weights.linear("$lp.attention.o_proj", attn, device, computeDtype) *
                            weights.weight("$lp.layer_scale1.lambda1", device, computeDtype)
                        val x1 = x + aOut

                        val n2 = x1.layerNorm(
                            longArrayOf(768L),
                            weights.weight("$lp.norm2.weight", device, computeDtype),
                            weights.weight("$lp.norm2.bias", device, computeDtype),
                            1e-5,
                        )
                        val mlp = weights.linear(
                            "$lp.mlp.down_proj",
                            weights.linear("$lp.mlp.up_proj", n2, device, computeDtype).gelu(approximate = false),
                            device,
                            computeDtype,
                        ) * weights.weight("$lp.layer_scale2.lambda1", device, computeDtype)
                        x1 + mlp
                    }
                    val normed = x.layerNorm(longArrayOf(768L), normW, normB, 1e-5)
                        .slice(1, numPrefix, totalTokens)
                    features.add(normed)
                }

                val cat = Tensor.cat(features, dim = -1) // [B, numPatches, 9216]
                val lMean = weights.weight("encoder.layer_mean", device, computeDtype)
                val lStd = weights.weight("encoder.layer_std", device, computeDtype)
                val stdFeat = (cat - lMean) / lStd
                val z = weights.linear("encoder.projection", stdFeat, device, computeDtype)
                    .transpose(1, 2).contiguous().reshape(b, CHANNELS.toLong(), ph.toLong(), pw.toLong())

                val zMean = weights.weight("latent_mean", device, computeDtype)
                val zStd = weights.weight("latent_std", device, computeDtype)
                ((z - zMean) / zStd).float32().cpu().detachFromScope()
            }
        }
    }
}
