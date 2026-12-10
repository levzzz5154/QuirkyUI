package ai.quirkyui.models.qwenimage21

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.models.samplers.VaeTiling
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*
import kotlin.math.sqrt

/**
 * Pure Kotlin + QuirkyTorch Qwen-Image 2.1 VAE (`qwen_image_2.1_vae_bf16.safetensors` /
 * `texture_fix_vae_for_qwen_image_2.1_bf16.safetensors`), matching ComfyUI `comfy/ldm/wan/vae2_2.py`
 * configured with `temporal_kernel=1`, `patch_size=1`, `z_dim=64`, `dim=96`, `dec_dim=144`,
 * `dim_mult=[1, 2, 4, 8, 8]`, `num_res_blocks=2`, `image_channels=4` (RGBA).
 *
 * - 64-channel 16x spatial downscale latent space
 * - Pads RGB input `[B, 3, H, W]` with opaque alpha `1.0` on encode, slices RGB `[:, :3]` on decode
 * - All temporal kernels have `kT = 1`, so single-image encode/decode runs purely via fast 2D convolutions!
 */
class QwenImage21Vae(
    val weights: WeightStore,
    val encDim: Int = 96,
    val decDim: Int = 144,
    val imageChannels: Int = 4,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Qwen-Image 2.1 VAE",
) : VaeModel {

    override val spatialDownscaleRatio: Int = 16
    override val latentChannels: Int = 64
    override val weightStore: WeightStore get() = weights

    private val dimMult = intArrayOf(1, 2, 4, 8, 8)
    private val numResBlocks = 2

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

    /** 2D equivalent of Wan2.2 `RMS_norm(dim, images=False)` on `[B, C, H, W]`. */
    private fun rmsNorm2d(x: Tensor, gammaKey: String, device: Device): Tensor = tensorScope {
        val c = x.size(1).toDouble()
        val gamma = weights.weight(gammaKey, device, computeDtype)
        // Stored gamma is [C, 1, 1, 1] -> reshape to [1, C, 1, 1]
        val gamma2d = gamma.reshape(1L, x.size(1), 1L, 1L) * sqrt(c)
        val normed = x.l2Normalize(dim = 1, eps = 1e-12)
        val out = normed * gamma2d
        release(normed)
        release(gamma2d)
        out
    }

    /** 2D conv from a stored 5D `[out, in, 1, kH, kW]` (or 4D `[out, in, kH, kW]`) weight. */
    private fun conv2dFromWeight(
        x: Tensor,
        wKey: String,
        bKey: String,
        stride: Int = 1,
        pad: Int = 0,
        device: Device,
    ): Tensor = tensorScope {
        val wRaw = weights.weight(wKey, device, computeDtype)
        val w = if (wRaw.ndim == 5) wRaw.select(2, wRaw.size(2) - 1L).contiguous() else wRaw
        val b = weights.opt(bKey)?.to(device, computeDtype)
        val out = x.conv2d(w, b, stride = stride to stride, padding = pad to pad)
        if (w !== wRaw) release(w)
        out
    }

    private fun residualBlock(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val h1 = rmsNorm2d(x, "$prefix.residual.0.gamma", device).siluInplace()
        val c1 = conv2dFromWeight(h1, "$prefix.residual.2.weight", "$prefix.residual.2.bias", pad = 1, device = device)
        release(h1)
        val h2 = rmsNorm2d(c1, "$prefix.residual.3.gamma", device).siluInplace()
        release(c1)
        val c2 = conv2dFromWeight(h2, "$prefix.residual.6.weight", "$prefix.residual.6.bias", pad = 1, device = device)
        release(h2)
        val skip = if (weights.contains("$prefix.shortcut.weight")) {
            conv2dFromWeight(x, "$prefix.shortcut.weight", "$prefix.shortcut.bias", pad = 0, device = device)
        } else x
        val out = skip + c2
        release(c2)
        if (skip !== x) release(skip)
        out
    }

    private fun attentionBlock(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val b = x.size(0); val c = x.size(1); val h = x.size(2); val w = x.size(3)
        val normed = rmsNorm2d(x, "$prefix.norm.gamma", device)
        val qkv = conv2dFromWeight(normed, "$prefix.to_qkv.weight", "$prefix.to_qkv.bias", pad = 0, device = device)
            .reshape(b, 3L, c, h * w).permute(1, 0, 3, 2) // [3, B, HW, C]
        release(normed)
        val q = qkv.select(0, 0).unsqueeze(1).contiguous() // [B, 1, HW, C]
        val k = qkv.select(0, 1).unsqueeze(1).contiguous()
        val v = qkv.select(0, 2).unsqueeze(1).contiguous()
        release(qkv)
        val attn = Tensor.sdpa(q, k, v).squeeze(1).transpose(1, 2).contiguous().reshape(b, c, h, w)
        release(q); release(k); release(v)
        val proj = conv2dFromWeight(attn, "$prefix.proj.weight", "$prefix.proj.bias", pad = 0, device = device)
        release(attn)
        val out = x + proj
        release(proj)
        out
    }

    /** 2D equivalent of `AvgDown3D(inChannels, outChannels, factor_t=1, factor_s=factorS)` on `[B, C, H, W]`. */
    private fun avgDown2d(x: Tensor, outChannels: Int, factorS: Int): Tensor = tensorScope {
        val b = x.size(0)
        val c = x.size(1)
        val h = x.size(2)
        val w = x.size(3)
        val factor = factorS * factorS
        val groupSize = (c * factor) / outChannels
        // Match vae2_2.py: view(B, C, H/fs, fs, W/fs, fs) -> permute(0, 1, 3, 5, 2, 4) -> view(B, outCh, groupSize, H/fs, W/fs).mean(dim=2)
        val reshaped = x.reshape(b, c, h / factorS, factorS.toLong(), w / factorS, factorS.toLong())
            .permute(0, 1, 3, 5, 2, 4).contiguous()
            .reshape(b, outChannels.toLong(), groupSize, h / factorS, w / factorS)
        val out = reshaped.mean(longArrayOf(2L), keepDim = false)
        release(reshaped)
        out
    }

    /** 2D equivalent of `DupUp3D(inChannels, outChannels, factor_t=1, factor_s=2)` on `[B, C, H, W]`. */
    private fun dupUp2d(x: Tensor, outChannels: Int, factorS: Int): Tensor = tensorScope {
        val b = x.size(0)
        val c = x.size(1)
        val h = x.size(2)
        val w = x.size(3)
        val factor = factorS * factorS
        val repeats = (outChannels.toLong() * factor) / c
        val rep = x.repeatInterleave(repeats, dim = 1)
        val out = rep.reshape(b, outChannels.toLong(), factorS.toLong(), factorS.toLong(), h, w)
            .permute(0, 1, 4, 2, 5, 3).contiguous()
            .reshape(b, outChannels.toLong(), h * factorS, w * factorS)
        release(rep)
        out
    }

    override fun decode(latent: Tensor): ImageBatch = VaeTiling.decodeWithTiledOomFallback(this, latent) {
        val device = Device.default()
        val b = latent.size(0).coerceAtLeast(1L)
        val outPixels = b * latent.size(latent.ndim - 2) * 16L * latent.size(latent.ndim - 1) * 16L
        val img = runWithOomFallback(device, estimateReserveBytes(outPixels)) {
            untrackedScope {
                tensorScope {
                    val z4d = if (latent.ndim == 5) latent.select(2, 0) else latent
                    var x = conv2dFromWeight(z4d.to(device = device, dtype = computeDtype), "conv2.weight", "conv2.bias", pad = 0, device = device)
                    x = conv2dFromWeight(x, "decoder.conv1.weight", "decoder.conv1.bias", pad = 1, device = device)

                    // Middle: Res -> Attn -> Res
                    x = residualBlock("decoder.middle.0", x, device)
                    x = attentionBlock("decoder.middle.1", x, device)
                    x = residualBlock("decoder.middle.2", x, device)

                    // Upsamples: dimMult reversed -> [8, 8, 4, 2, 1] * decDim
                    val revMult = dimMult.reversed()
                    val dims = intArrayOf(decDim * dimMult.last()) + revMult.map { decDim * it }.toIntArray()
                    for (i in revMult.indices) {
                        val upFlag = i != revMult.lastIndex
                        val outDim = dims[i + 1]
                        val xCopy = if (upFlag) x else null
                        val bp = "decoder.upsamples.$i.upsamples"
                        for (r in 0 until (numResBlocks + 1)) {
                            val next = residualBlock("$bp.$r", x, device)
                            if (x !== xCopy) release(x)
                            x = next
                        }
                        if (upFlag) {
                            val resIdx = numResBlocks + 1
                            val up = x.interpolate2d(x.size(2) * 2L, x.size(3) * 2L, mode = "nearest")
                            if (x !== xCopy) release(x)
                            val mainOut = conv2dFromWeight(up, "$bp.$resIdx.resample.1.weight", "$bp.$resIdx.resample.1.bias", pad = 1, device = device)
                            release(up)
                            val shortcut = dupUp2d(xCopy!!, outDim, factorS = 2)
                            release(xCopy)
                            x = mainOut + shortcut
                            release(mainOut)
                            release(shortcut)
                        }
                    }

                    // Head: RMSNorm -> SiLU -> Conv -> slice RGB
                    val hNorm = rmsNorm2d(x, "decoder.head.0.gamma", device).siluInplace()
                    release(x)
                    val rgba = conv2dFromWeight(hNorm, "decoder.head.2.weight", "decoder.head.2.bias", pad = 1, device = device)
                    release(hNorm)
                    val rgb = if (rgba.size(1) > 3L) rgba.slice(1, 0L, 3L) else rgba
                    val nhwc = ((rgb.float32() + 1.0) * 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous().cpu()
                    release(rgba)
                    if (rgb !== rgba) release(rgb)
                    keep(nhwc)
                }
            }
        }
        ImageBatch(img)
    }

    override fun encode(image: ImageBatch): Tensor {
        val device = Device.default()
        val pixels = image.batchSize.toLong() * image.height.toLong() * image.width.toLong()
        return runWithOomFallback(device, estimateReserveBytes(pixels)) {
            untrackedScope {
                tensorScope {
                    val rgb = (image.tensor.to(device = device, dtype = computeDtype) * 2.0 - 1.0).permute(0, 3, 1, 2).contiguous()
                    var x = if (imageChannels == 4 && rgb.size(1) == 3L) {
                        val alpha = Tensor.ones(rgb.size(0), 1L, rgb.size(2), rgb.size(3), dtype = computeDtype, device = device)
                        Tensor.cat(listOf(rgb, alpha), dim = 1)
                    } else rgb

                    x = conv2dFromWeight(x, "encoder.conv1.weight", "encoder.conv1.bias", pad = 1, device = device)

                    val dims = intArrayOf(encDim) + dimMult.map { encDim * it }.toIntArray()
                    for (i in dimMult.indices) {
                        val downFlag = i != dimMult.lastIndex
                        val outDim = dims[i + 1]
                        val xCopy = x
                        val bp = "encoder.downsamples.$i.downsamples"
                        for (r in 0 until numResBlocks) {
                            val next = residualBlock("$bp.$r", x, device)
                            if (x !== xCopy) release(x)
                            x = next
                        }
                        if (downFlag) {
                            val padX = x.pad(longArrayOf(0, 1, 0, 1))
                            if (x !== xCopy) release(x)
                            x = conv2dFromWeight(padX, "$bp.$numResBlocks.resample.1.weight", "$bp.$numResBlocks.resample.1.bias", stride = 2, pad = 0, device = device)
                            release(padX)
                        }
                        val shortcut = avgDown2d(xCopy, outDim, factorS = if (downFlag) 2 else 1)
                        val sum = x + shortcut
                        if (x !== xCopy) release(x)
                        release(xCopy)
                        release(shortcut)
                        x = sum
                    }

                    x = residualBlock("encoder.middle.0", x, device)
                    x = attentionBlock("encoder.middle.1", x, device)
                    x = residualBlock("encoder.middle.2", x, device)

                    val hNorm = rmsNorm2d(x, "encoder.head.0.gamma", device).siluInplace()
                    release(x)
                    val headOut = conv2dFromWeight(hNorm, "encoder.head.2.weight", "encoder.head.2.bias", pad = 1, device = device)
                    release(hNorm)
                    val moments = conv2dFromWeight(headOut, "conv1.weight", "conv1.bias", pad = 0, device = device)
                    release(headOut)
                    val mu = moments.chunk(2, dim = 1)[0].float32().cpu()
                    release(moments)
                    keep(mu)
                }
            }
        }
    }
}
