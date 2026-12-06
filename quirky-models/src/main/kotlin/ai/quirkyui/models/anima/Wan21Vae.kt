package ai.quirkyui.models.anima

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.models.samplers.VaeTiling
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*
import kotlin.math.sqrt

/**
 * Pure Kotlin + QuirkyTorch Wan 2.1 3D Causal VAE (`wan_2.1_vae.safetensors`),
 * used by Anima (with `T = 1` single-frame image latents `[B, 16, 1, H/8, W/8]`).
 */
class Wan21Vae(
    val weights: WeightStore,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Wan 2.1 VAE",
) : VaeModel {

    override val spatialDownscaleRatio: Int = 8
    override val latentChannels: Int = 16
    override val weightStore: WeightStore get() = weights

    private fun estimateReserveBytes(pixels: Long): Long {
        val megapixels = pixels.toDouble() / (1024.0 * 1024.0)
        return (megapixels * 1_500_000_000.0 + 450_000_000.0).toLong().coerceIn(1_500_000_000L, 6_000_000_000L)
    }

    private fun <T> runWithOomFallback(device: Device, reserveBytes: Long, block: () -> T): T {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = reserveBytes)
        return try {
            block()
        } catch (e: TorchException) {
            if (device.isCuda && e.message?.contains("out of memory", ignoreCase = true) == true) {
                VramCoordinator.evictOthers(except = weights, targetDevice = device, neededFreeBytes = Long.MAX_VALUE)
                TorchRuntime.emptyCache()
                block()
            } else throw e
        }
    }

    private fun rmsNorm(x: Tensor, gammaKey: String, device: Device): Tensor = tensorScope {
        val c = x.size(1).toDouble()
        val gamma = weights.weight(gammaKey, device, computeDtype)
        val scaleGamma = gamma * sqrt(c)
        val normed = x.l2Normalize(dim = 1, eps = 1e-12)
        val out = normed * scaleGamma
        release(normed)
        release(scaleGamma)
        out
    }

    private fun causalConv3d(
        x: Tensor,
        wKey: String,
        bKey: String,
        padSpatial: Int,
        device: Device,
    ): Tensor = tensorScope {
        val w = weights.weight(wKey, device, computeDtype)
        val b = weights.opt(bKey)?.to(device, computeDtype)
        val kT = w.size(2).toInt()
        // For single-frame images (T == 1), causal left-padding with (kT - 1) zeros means only
        // the last temporal kernel slice w[:, :, kT - 1, :, :] multiplies non-zero inputs.
        // Using 2D conv avoids allocating a 3x-larger padded 5D tensor and 3D im2col workspace.
        if (x.size(2) == 1L) {
            val x2d = x.select(2, 0)
            val w2d = w.select(2, (kT - 1).toLong()).contiguous()
            val y2d = x2d.conv2d(
                weight = w2d,
                bias = b,
                stride = 1 to 1,
                padding = padSpatial to padSpatial,
            )
            release(w2d)
            release(x2d)
            return@tensorScope y2d.unsqueeze(2)
        }
        val padT = if (kT > 1) kT - 1 else 0
        val padded = if (padT > 0) {
            // Causal temporal left-padding (2 zeros on left for kT=3)
            x.pad(longArrayOf(0, 0, 0, 0, padT.toLong(), 0), mode = "constant", value = 0.0)
        } else x
        val out = padded.conv3d(
            weight = w,
            bias = b,
            stride = Triple(1, 1, 1),
            padding = Triple(0, padSpatial, padSpatial),
        )
        if (padded !== x) release(padded)
        out
    }

    private fun residualBlock(bp: String, x: Tensor, device: Device): Tensor = tensorScope {
        val h1 = rmsNorm(x, "$bp.residual.0.gamma", device).siluInplace()
        val c1 = causalConv3d(h1, "$bp.residual.2.weight", "$bp.residual.2.bias", padSpatial = 1, device = device)
        release(h1)
        val h2 = rmsNorm(c1, "$bp.residual.3.gamma", device).siluInplace()
        release(c1)
        val c2 = causalConv3d(h2, "$bp.residual.6.weight", "$bp.residual.6.bias", padSpatial = 1, device = device)
        release(h2)
        val skip = if (weights.contains("$bp.shortcut.weight")) {
            causalConv3d(x, "$bp.shortcut.weight", "$bp.shortcut.bias", padSpatial = 0, device = device)
        } else x
        val out = skip + c2
        release(c2)
        if (skip !== x) release(skip)
        out
    }

    private fun attentionBlock(bp: String, x: Tensor, device: Device): Tensor = tensorScope {
        val b = x.size(0); val c = x.size(1); val t = x.size(2); val h = x.size(3); val w = x.size(4)
        val x2d = x.permute(0, 2, 1, 3, 4).contiguous().reshape(b * t, c, h, w)
        val normed = rmsNorm(x2d, "$bp.norm.gamma", device)
        release(x2d)
        val qkv = normed.conv2d(
            weights.weight("$bp.to_qkv.weight", device, computeDtype),
            weights.opt("$bp.to_qkv.bias")?.to(device, computeDtype),
        )
        release(normed)
        val (qRaw, kRaw, vRaw) = qkv.chunk(3, dim = 1)
        release(qkv)
        // Make last dim contiguous (stride(-1) == 1) so fused Memory-Efficient/Flash SDPA runs
        // instead of falling back to O((H*W)^2) math SDPA.
        val q = qRaw.reshape(b * t, 1, c, h * w).transpose(2, 3).contiguous()
        val k = kRaw.reshape(b * t, 1, c, h * w).transpose(2, 3).contiguous()
        val v = vRaw.reshape(b * t, 1, c, h * w).transpose(2, 3).contiguous()
        release(qRaw); release(kRaw); release(vRaw)
        val attn = Tensor.sdpa(q, k, v).transpose(2, 3).contiguous().reshape(b * t, c, h, w)
        release(q); release(k); release(v)
        val proj = attn.conv2d(
            weights.weight("$bp.proj.weight", device, computeDtype),
            weights.opt("$bp.proj.bias")?.to(device, computeDtype),
        )
        release(attn)
        val out = proj.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        release(proj)
        val res = x + out
        release(out)
        res
    }

    private fun upsampleResample(bp: String, x: Tensor, device: Device): Tensor = tensorScope {
        val b = x.size(0); val c = x.size(1); val t = x.size(2); val h = x.size(3); val w = x.size(4)
        val x2d = x.permute(0, 2, 1, 3, 4).contiguous().reshape(b * t, c, h, w)
        val up = x2d.interpolate2d(h * 2, w * 2, mode = "nearest-exact")
        release(x2d)
        val conv = up.conv2d(
            weights.weight("$bp.resample.1.weight", device, computeDtype),
            weights.opt("$bp.resample.1.bias")?.to(device, computeDtype),
            padding = 1 to 1,
        )
        release(up)
        val outC = conv.size(1)
        val out = conv.reshape(b, t, outC, h * 2, w * 2).permute(0, 2, 1, 3, 4).contiguous()
        release(conv)
        out
    }

    private fun downsampleResample(bp: String, x: Tensor, device: Device): Tensor = tensorScope {
        val b = x.size(0); val c = x.size(1); val t = x.size(2); val h = x.size(3); val w = x.size(4)
        val x2d = x.permute(0, 2, 1, 3, 4).contiguous().reshape(b * t, c, h, w)
        val padded = x2d.pad(longArrayOf(0, 1, 0, 1), mode = "constant", value = 0.0)
        release(x2d)
        val conv = padded.conv2d(
            weights.weight("$bp.resample.1.weight", device, computeDtype),
            weights.opt("$bp.resample.1.bias")?.to(device, computeDtype),
            stride = 2 to 2,
        )
        release(padded)
        val outC = conv.size(1); val outH = conv.size(2); val outW = conv.size(3)
        val out = conv.reshape(b, t, outC, outH, outW).permute(0, 2, 1, 3, 4).contiguous()
        release(conv)
        out
    }

    override fun decode(latent: Tensor): ImageBatch = VaeTiling.decodeWithTiledOomFallback(this, latent) {
        val device = Device.default()
        val b = latent.size(0).coerceAtLeast(1L)
        val t = if (latent.ndim == 5) latent.size(2).coerceAtLeast(1L) else 1L
        val outH = latent.size(latent.ndim - 2) * 8L
        val outW = latent.size(latent.ndim - 1) * 8L
        val img = runWithOomFallback(device, estimateReserveBytes(b * t * outH * outW)) {
            untrackedScope {
                tensorScope {
                    val z5d = (if (latent.ndim == 4) latent.unsqueeze(2) else latent).to(device = device, dtype = computeDtype)
                    var h = causalConv3d(z5d, "conv2.weight", "conv2.bias", padSpatial = 0, device = device)
                    release(z5d)

                    fun step(fn: (Tensor) -> Tensor) {
                        val next = fn(h)
                        release(h)
                        h = next
                    }

                    step { causalConv3d(it, "decoder.conv1.weight", "decoder.conv1.bias", padSpatial = 1, device = device) }
                    step { residualBlock("decoder.middle.0", it, device) }
                    step { attentionBlock("decoder.middle.1", it, device) }
                    step { residualBlock("decoder.middle.2", it, device) }

                    for (i in 0..14) {
                        val bp = "decoder.upsamples.$i"
                        step { cur ->
                            if (weights.contains("$bp.resample.1.weight")) upsampleResample(bp, cur, device)
                            else residualBlock(bp, cur, device)
                        }
                    }

                    step { rmsNorm(it, "decoder.head.0.gamma", device).siluInplace() }
                    step { causalConv3d(it, "decoder.head.2.weight", "decoder.head.2.bias", padSpatial = 1, device = device) }

                    // [B, 3, T, H, W] -> take T frames flattened as batch [B*T, H, W, 3] in [0, 1] float32 CPU
                    val bb = h.size(0); val tt = h.size(2); val oh = h.size(3); val ow = h.size(4)
                    val frames = h.permute(0, 2, 3, 4, 1).contiguous().reshape(bb * tt, oh, ow, h.size(1))
                    ((frames.float32() + 1.0) * 0.5).clamp(0.0, 1.0).cpu()
                }
            }
        }
        if (device.isCuda) TorchRuntime.emptyCache()
        ImageBatch(img)
    }

    override fun encode(image: ImageBatch): Tensor = VaeTiling.encodeWithTiledOomFallback(this, image) {
        val device = Device.default()
        val pixels = image.batchSize.toLong() * image.height.toLong() * image.width.toLong()
        runWithOomFallback(device, estimateReserveBytes(pixels)) {
            untrackedScope {
                tensorScope {
                    // [B, H, W, 3] -> [B, 3, 1, H, W] in [-1, 1]
                    var h = ((image.tensor.to(device = device, dtype = computeDtype) * 2.0) - 1.0)
                        .permute(0, 3, 1, 2).unsqueeze(2).contiguous()

                    fun step(fn: (Tensor) -> Tensor) {
                        val next = fn(h)
                        release(h)
                        h = next
                    }

                    step { causalConv3d(it, "encoder.conv1.weight", "encoder.conv1.bias", padSpatial = 1, device = device) }

                    for (i in 0..10) {
                        val bp = "encoder.downsamples.$i"
                        step { cur ->
                            if (weights.contains("$bp.resample.1.weight")) downsampleResample(bp, cur, device)
                            else residualBlock(bp, cur, device)
                        }
                    }

                    step { residualBlock("encoder.middle.0", it, device) }
                    step { attentionBlock("encoder.middle.1", it, device) }
                    step { residualBlock("encoder.middle.2", it, device) }

                    step { rmsNorm(it, "encoder.head.0.gamma", device).siluInplace() }
                    step { causalConv3d(it, "encoder.head.2.weight", "encoder.head.2.bias", padSpatial = 1, device = device) }
                    step { causalConv3d(it, "conv1.weight", "conv1.bias", padSpatial = 0, device = device) }
                    val (mu, _) = h.chunk(2, dim = 1)
                    mu.float32().cpu()
                }
            }
        }.also { if (device.isCuda) TorchRuntime.emptyCache() }
    }
}
