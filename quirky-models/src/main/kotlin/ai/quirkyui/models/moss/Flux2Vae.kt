package ai.quirkyui.models.moss

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.models.samplers.VaeTiling
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*

/**
 * Pure Kotlin + QuirkyTorch Flux 2 AutoencoderKL VAE (`flux2-vae.safetensors`),
 * used by MOSS-Image & Flux 2 (128-channel 16x latent -> 2x2 unpatchify + BN -> 32ch AutoencoderKL decoder).
 */
class Flux2Vae(
    val weights: WeightStore,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Flux 2 VAE",
) : VaeModel {

    override val spatialDownscaleRatio: Int = 16
    override val latentChannels: Int = 128
    override val weightStore: WeightStore get() = weights

    private val bnEps = 1e-4

    private fun estimateDecodeReserveBytes(latent: Tensor): Long {
        val b = latent.size(0).coerceAtLeast(1L)
        val outH = latent.size(latent.ndim - 2) * 16L
        val outW = latent.size(latent.ndim - 1) * 16L
        val megapixels = (b * outH * outW).toDouble() / (1024.0 * 1024.0)
        // With deterministic resBlock release(), 1024x1024 (1 MP) peaks at ~1.3-1.6 GB activations.
        // Scale headroom proportionally for larger resolutions, bounded so 1 MP coexists with MOSS on 12 GB!
        return (megapixels * 1_650_000_000.0 + 450_000_000.0).toLong().coerceIn(1_600_000_000L, 6_000_000_000L)
    }

    private fun estimateEncodeReserveBytes(image: ImageBatch): Long {
        val megapixels = (image.batchSize.toLong() * image.height.toLong() * image.width.toLong()).toDouble() / (1024.0 * 1024.0)
        return (megapixels * 1_650_000_000.0 + 450_000_000.0).toLong().coerceIn(1_600_000_000L, 6_000_000_000L)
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

    private fun resBlock(bp: String, x: Tensor, device: Device): Tensor = tensorScope {
        val h1 = x.groupNorm(32, weights.weight("$bp.norm1.weight", device, computeDtype), weights.weight("$bp.norm1.bias", device, computeDtype), 1e-6).siluInplace()
        val c1 = h1.conv2d(weights.weight("$bp.conv1.weight", device, computeDtype), weights.weight("$bp.conv1.bias", device, computeDtype), padding = 1 to 1)
        release(h1)
        val h2 = c1.groupNorm(32, weights.weight("$bp.norm2.weight", device, computeDtype), weights.weight("$bp.norm2.bias", device, computeDtype), 1e-6).siluInplace()
        release(c1)
        val c2 = h2.conv2d(weights.weight("$bp.conv2.weight", device, computeDtype), weights.weight("$bp.conv2.bias", device, computeDtype), padding = 1 to 1)
        release(h2)
        val skip = if (weights.contains("$bp.nin_shortcut.weight")) {
            x.conv2d(weights.weight("$bp.nin_shortcut.weight", device, computeDtype), weights.weight("$bp.nin_shortcut.bias", device, computeDtype))
        } else x
        val out = skip + c2
        release(c2)
        if (skip !== x) release(skip)
        out
    }

    private fun attnBlock(bp: String, x: Tensor, device: Device): Tensor = tensorScope {
        val b = x.size(0); val c = x.size(1); val h = x.size(2); val w = x.size(3)
        val hNorm = x.groupNorm(32, weights.weight("$bp.norm.weight", device, computeDtype), weights.weight("$bp.norm.bias", device, computeDtype), 1e-6)
        val q = hNorm.conv2d(weights.weight("$bp.q.weight", device, computeDtype), weights.weight("$bp.q.bias", device, computeDtype))
            .reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
        val k = hNorm.conv2d(weights.weight("$bp.k.weight", device, computeDtype), weights.weight("$bp.k.bias", device, computeDtype))
            .reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
        val v = hNorm.conv2d(weights.weight("$bp.v.weight", device, computeDtype), weights.weight("$bp.v.bias", device, computeDtype))
            .reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
        release(hNorm)
        val attn = Tensor.sdpa(q, k, v).transpose(2, 3).contiguous().reshape(b, c, h, w)
        release(q); release(k); release(v)
        val out = attn.conv2d(weights.weight("$bp.proj_out.weight", device, computeDtype), weights.weight("$bp.proj_out.bias", device, computeDtype))
        release(attn)
        x + out
    }

    override fun decode(latent: Tensor): ImageBatch = VaeTiling.decodeWithTiledOomFallback(this, latent) {
        val device = Device.default()
        val img = runWithOomFallback(device, estimateDecodeReserveBytes(latent)) {
            untrackedScope {
                tensorScope {
                    var z = latent.to(device = device, dtype = DType.FLOAT32)
                    // 1. BatchNorm denormalization + 2x2 unpatchify: [B, 128, H, W] -> [B, 32, 2H, 2W]
                    if (weights.contains("bn.running_mean") && weights.contains("bn.running_var")) {
                        val runningVar = weights.weight("bn.running_var", device, DType.FLOAT32).reshape(1, -1, 1, 1)
                        val runningMean = weights.weight("bn.running_mean", device, DType.FLOAT32).reshape(1, -1, 1, 1)
                        val s = (runningVar + bnEps).sqrt()
                        z = z * s + runningMean
                        val b = z.size(0); val h = z.size(2); val w = z.size(3)
                        val c = z.size(1) / 4
                        // "... (c pi pj) i j -> ... c (i pi) (j pj)" with pi=2, pj=2
                        z = z.reshape(b, c, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).contiguous().reshape(b, c, h * 2, w * 2)
                    }

                    z = z.to(dtype = computeDtype)
                    val postConvPrefix = if (weights.contains("decoder.post_quant_conv.weight")) "decoder.post_quant_conv" else "post_quant_conv"
                    if (weights.contains("$postConvPrefix.weight")) {
                        z = z.conv2d(weights.weight("$postConvPrefix.weight", device, computeDtype), weights.weight("$postConvPrefix.bias", device, computeDtype))
                    }

                    var h = z.conv2d(weights.weight("decoder.conv_in.weight", device, computeDtype), weights.weight("decoder.conv_in.bias", device, computeDtype), padding = 1 to 1)
                    release(z)

                    fun step(fn: (Tensor) -> Tensor) {
                        val next = fn(h)
                        release(h)
                        h = next
                    }

                    step { resBlock("decoder.mid.block_1", it, device) }
                    step { attnBlock("decoder.mid.attn_1", it, device) }
                    step { resBlock("decoder.mid.block_2", it, device) }

                    for (i in 3 downTo 0) {
                        for (j in 0 until 3) {
                            step { resBlock("decoder.up.$i.block.$j", it, device) }
                        }
                        if (i > 0) {
                            step { cur ->
                                tensorScope {
                                    val up = cur.interpolate2d(cur.size(2) * 2, cur.size(3) * 2, mode = "nearest")
                                    val out = up.conv2d(
                                        weights.weight("decoder.up.$i.upsample.conv.weight", device, computeDtype),
                                        weights.weight("decoder.up.$i.upsample.conv.bias", device, computeDtype),
                                        padding = 1 to 1,
                                    )
                                    release(up)
                                    out
                                }
                            }
                        }
                    }

                    step { it.groupNorm(32, weights.weight("decoder.norm_out.weight", device, computeDtype), weights.weight("decoder.norm_out.bias", device, computeDtype), 1e-6).siluInplace() }
                    step { it.conv2d(weights.weight("decoder.conv_out.weight", device, computeDtype), weights.weight("decoder.conv_out.bias", device, computeDtype), padding = 1 to 1) }
                    ((h.float32() + 1.0) * 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous().cpu()
                }
            }
        }
        if (device.isCuda) TorchRuntime.emptyCache()
        ImageBatch(img)
    }

    override fun encode(image: ImageBatch): Tensor = VaeTiling.encodeWithTiledOomFallback(this, image) {
        val device = Device.default()
        runWithOomFallback(device, estimateEncodeReserveBytes(image)) {
            untrackedScope {
                tensorScope {
                    var h = ((image.tensor.to(device = device, dtype = computeDtype).permute(0, 3, 1, 2).contiguous()) * 2.0) - 1.0
                    fun step(fn: (Tensor) -> Tensor) {
                        val next = fn(h)
                        release(h)
                        h = next
                    }

                    step { it.conv2d(weights.weight("encoder.conv_in.weight", device, computeDtype), weights.weight("encoder.conv_in.bias", device, computeDtype), padding = 1 to 1) }
                    for (i in 0..3) {
                        for (j in 0..1) {
                            step { resBlock("encoder.down.$i.block.$j", it, device) }
                        }
                        if (i < 3) {
                            step { cur ->
                                tensorScope {
                                    val padded = cur.pad(longArrayOf(0, 1, 0, 1), mode = "constant", value = 0.0)
                                    val out = padded.conv2d(
                                        weights.weight("encoder.down.$i.downsample.conv.weight", device, computeDtype),
                                        weights.weight("encoder.down.$i.downsample.conv.bias", device, computeDtype),
                                        stride = 2 to 2,
                                    )
                                    release(padded)
                                    out
                                }
                            }
                        }
                    }
                    step { resBlock("encoder.mid.block_1", it, device) }
                    step { attnBlock("encoder.mid.attn_1", it, device) }
                    step { resBlock("encoder.mid.block_2", it, device) }
                    step { it.groupNorm(32, weights.weight("encoder.norm_out.weight", device, computeDtype), weights.weight("encoder.norm_out.bias", device, computeDtype), 1e-6).siluInplace() }
                    step { it.conv2d(weights.weight("encoder.conv_out.weight", device, computeDtype), weights.weight("encoder.conv_out.bias", device, computeDtype), padding = 1 to 1) }

                    val quantPrefix = if (weights.contains("encoder.quant_conv.weight")) "encoder.quant_conv" else "quant_conv"
                    if (weights.contains("$quantPrefix.weight")) {
                        step { it.conv2d(weights.weight("$quantPrefix.weight", device, computeDtype), weights.weight("$quantPrefix.bias", device, computeDtype)) }
                    }
                    val (mean, _) = h.chunk(2, dim = 1)
                    var z = mean.float32()
                    if (weights.contains("bn.running_mean") && weights.contains("bn.running_var")) {
                        val b = z.size(0); val c = z.size(1); val hh = z.size(2) / 2; val ww = z.size(3) / 2
                        // "... c (i 2) (j 2) -> ... (c 2 2) i j"
                        z = z.reshape(b, c, hh, 2, ww, 2).permute(0, 1, 3, 5, 2, 4).contiguous().reshape(b, c * 4, hh, ww)
                        val runningVar = weights.weight("bn.running_var", device, DType.FLOAT32).reshape(1, -1, 1, 1)
                        val runningMean = weights.weight("bn.running_mean", device, DType.FLOAT32).reshape(1, -1, 1, 1)
                        z = (z - runningMean) / (runningVar + bnEps).sqrt()
                    }
                    z.cpu()
                }
            }
        }.also { if (device.isCuda) TorchRuntime.emptyCache() }
    }
}
