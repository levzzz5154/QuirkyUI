package ai.quirkyui.models.sdxl

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.models.samplers.VaeTiling
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*

/**
 * Pure Kotlin + QuirkyTorch SDXL AutoencoderKL VAE (decoder + encoder).
 * Runs in BF16/FP32 on GPU (SDXL VAE overflows in FP16, so BF16/FP32 is used just like ComfyUI).
 */
class SdxlVae(
    val weights: WeightStore,
    val prefix: String = "first_stage_model.",
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "SDXL VAE",
) : VaeModel {

    override val weightStore: WeightStore get() = weights

    private fun k(sub: String): String = "$prefix$sub"

    private fun estimateReserveBytes(pixels: Long): Long {
        val megapixels = pixels.toDouble() / (1024.0 * 1024.0)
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
            .reshape(b, 1, c, h * w).transpose(2, 3).contiguous() // [B, 1, HW, C]
        val kv = hNorm.conv2d(weights.weight("$bp.k.weight", device, computeDtype), weights.weight("$bp.k.bias", device, computeDtype))
            .reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
        val v = hNorm.conv2d(weights.weight("$bp.v.weight", device, computeDtype), weights.weight("$bp.v.bias", device, computeDtype))
            .reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
        release(hNorm)
        val attn = Tensor.sdpa(q, kv, v).transpose(2, 3).contiguous().reshape(b, c, h, w)
        release(q); release(kv); release(v)
        val out = attn.conv2d(weights.weight("$bp.proj_out.weight", device, computeDtype), weights.weight("$bp.proj_out.bias", device, computeDtype))
        release(attn)
        x + out
    }

    override fun decode(latent: Tensor): ImageBatch = VaeTiling.decodeWithTiledOomFallback(this, latent) {
        val device = Device.default()
        val b = latent.size(0).coerceAtLeast(1L)
        val outH = latent.size(latent.ndim - 2) * 8L
        val outW = latent.size(latent.ndim - 1) * 8L
        val imgTensor = runWithOomFallback(device, estimateReserveBytes(b * outH * outW)) {
            untrackedScope {
                tensorScope {
                    var z = latent.to(device = device, dtype = computeDtype)
                    if (weights.contains(k("post_quant_conv.weight"))) {
                        val next = z.conv2d(weights.weight(k("post_quant_conv.weight"), device, computeDtype), weights.weight(k("post_quant_conv.bias"), device, computeDtype))
                        release(z); z = next
                    }
                    var h = z.conv2d(weights.weight(k("decoder.conv_in.weight"), device, computeDtype), weights.weight(k("decoder.conv_in.bias"), device, computeDtype), padding = 1 to 1)
                    release(z)

                    fun step(fn: (Tensor) -> Tensor) {
                        val next = fn(h)
                        release(h)
                        h = next
                    }

                    step { resBlock(k("decoder.mid.block_1"), it, device) }
                    step { attnBlock(k("decoder.mid.attn_1"), it, device) }
                    step { resBlock(k("decoder.mid.block_2"), it, device) }

                    for (i in 3 downTo 0) {
                        for (j in 0 until 3) {
                            step { resBlock(k("decoder.up.$i.block.$j"), it, device) }
                        }
                        if (i > 0) {
                            step { cur ->
                                tensorScope {
                                    val up = cur.interpolate2d(cur.size(2) * 2, cur.size(3) * 2, mode = "nearest")
                                    val out = up.conv2d(
                                        weights.weight(k("decoder.up.$i.upsample.conv.weight"), device, computeDtype),
                                        weights.weight(k("decoder.up.$i.upsample.conv.bias"), device, computeDtype),
                                        padding = 1 to 1,
                                    )
                                    release(up)
                                    out
                                }
                            }
                        }
                    }
                    step { it.groupNorm(32, weights.weight(k("decoder.norm_out.weight"), device, computeDtype), weights.weight(k("decoder.norm_out.bias"), device, computeDtype), 1e-6).siluInplace() }
                    step { it.conv2d(weights.weight(k("decoder.conv_out.weight"), device, computeDtype), weights.weight(k("decoder.conv_out.bias"), device, computeDtype), padding = 1 to 1) }
                    // [-1, 1] NCHW -> [0, 1] NHWC float32 on CPU
                    ((h.float32() + 1.0) * 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous().cpu()
                }
            }
        }
        if (device.isCuda) TorchRuntime.emptyCache()
        ImageBatch(imgTensor)
    }

    override fun encode(image: ImageBatch): Tensor = VaeTiling.encodeWithTiledOomFallback(this, image) {
        val device = Device.default()
        val pixels = image.batchSize.toLong() * image.height.toLong() * image.width.toLong()
        runWithOomFallback(device, estimateReserveBytes(pixels)) {
            untrackedScope {
                tensorScope {
                    var h = (image.tensor.to(device = device, dtype = computeDtype).permute(0, 3, 1, 2).contiguous() * 2.0) - 1.0
                    fun step(fn: (Tensor) -> Tensor) {
                        val next = fn(h)
                        release(h)
                        h = next
                    }

                    step { it.conv2d(weights.weight(k("encoder.conv_in.weight"), device, computeDtype), weights.weight(k("encoder.conv_in.bias"), device, computeDtype), padding = 1 to 1) }
                    for (i in 0..3) {
                        for (j in 0..1) {
                            step { resBlock(k("encoder.down.$i.block.$j"), it, device) }
                        }
                        if (i < 3) {
                            step { cur ->
                                tensorScope {
                                    val padded = cur.pad(longArrayOf(0, 1, 0, 1), mode = "constant", value = 0.0)
                                    val out = padded.conv2d(
                                        weights.weight(k("encoder.down.$i.downsample.conv.weight"), device, computeDtype),
                                        weights.weight(k("encoder.down.$i.downsample.conv.bias"), device, computeDtype),
                                        stride = 2 to 2,
                                    )
                                    release(padded)
                                    out
                                }
                            }
                        }
                    }
                    step { resBlock(k("encoder.mid.block_1"), it, device) }
                    step { attnBlock(k("encoder.mid.attn_1"), it, device) }
                    step { resBlock(k("encoder.mid.block_2"), it, device) }
                    step { it.groupNorm(32, weights.weight(k("encoder.norm_out.weight"), device, computeDtype), weights.weight(k("encoder.norm_out.bias"), device, computeDtype), 1e-6).siluInplace() }
                    step { it.conv2d(weights.weight(k("encoder.conv_out.weight"), device, computeDtype), weights.weight(k("encoder.conv_out.bias"), device, computeDtype), padding = 1 to 1) }
                    if (weights.contains(k("quant_conv.weight"))) {
                        step { it.conv2d(weights.weight(k("quant_conv.weight"), device, computeDtype), weights.weight(k("quant_conv.bias"), device, computeDtype)) }
                    }
                    val (mean, _) = h.chunk(2, dim = 1)
                    mean.float32().cpu()
                }
            }
        }.also { if (device.isCuda) TorchRuntime.emptyCache() }
    }
}
