package ai.quirkyui.models.samplers

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.torch.Tensor
import ai.quirkyui.torch.TorchException
import ai.quirkyui.torch.TorchRuntime
import ai.quirkyui.torch.tensorScope
import ai.quirkyui.torch.untrackedScope
import org.slf4j.LoggerFactory
import kotlin.math.max
import kotlin.math.min

/**
 * Shared spatial tiled VAE encode/decode utilities, used both by explicit
 * `VAEDecodeTiled`/`VAEEncodeTiled` nodes and as an automatic OOM fallback
 * inside full-resolution `VaeModel.decode`/`encode` calls (matching ComfyUI).
 */
object VaeTiling {
    private val logger = LoggerFactory.getLogger(VaeTiling::class.java)
    private val inTiledCall = ThreadLocal.withInitial { false }

    val isInTiledCall: Boolean get() = inTiledCall.get()

    fun isCudaOom(e: Throwable): Boolean =
        e is TorchException && e.message?.contains("out of memory", ignoreCase = true) == true

    fun decodeTiled(
        vae: VaeModel,
        latent: Tensor,
        tileSize: Int = 512,
        overlap: Int = 64,
    ): ImageBatch {
        val scale = vae.spatialDownscaleRatio.coerceAtLeast(1)
        val tilePx = tileSize.coerceAtLeast(scale * 4)
        val overlapPx = overlap.coerceIn(0, tilePx / 2)
        val tileLat = (tilePx / scale).coerceAtLeast(4)
        val overlapLat = (overlapPx / scale).coerceIn(0, tileLat / 2)

        val is5d = latent.ndim == 5
        val hLat = latent.size(-2).toInt()
        val wLat = latent.size(-1).toInt()
        if (hLat <= tileLat && wLat <= tileLat) {
            return withTiledGuard { vae.decode(latent) }
        }

        val b = latent.size(0).toInt()
        val t = if (is5d) latent.size(2).toInt() else 1
        val outB = b * t
        val outH = hLat * scale
        val outW = wLat * scale
        val outData = FloatArray(outB * outH * outW * 3)
        val wAcc = FloatArray(outH * outW)
        val strideLat = (tileLat - overlapLat).coerceAtLeast(1)

        withTiledGuard {
            var y0 = 0
            while (y0 < hLat) {
                val y1 = min(hLat, y0 + tileLat)
                val sy = max(0, y1 - tileLat)
                var x0 = 0
                while (x0 < wLat) {
                    val x1 = min(wLat, x0 + tileLat)
                    val sx = max(0, x1 - tileLat)
                    val sub = untrackedScope {
                        tensorScope {
                            val hDim = if (is5d) 3L else 2L
                            val wDim = if (is5d) 4L else 3L
                            val cropped = latent.slice(hDim, sy.toLong(), y1.toLong())
                                .slice(wDim, sx.toLong(), x1.toLong()).contiguous()
                            keep(cropped)
                            cropped
                        }
                    }
                    val decoded = try {
                        vae.decode(sub)
                    } finally {
                        sub.close()
                    }
                    val th = decoded.height
                    val tw = decoded.width
                    val tileFloats = try {
                        tensorScope { decoded.tensor.float32().cpu().contiguous().toFloatArray() }
                    } finally {
                        decoded.tensor.close()
                    }

                    val pyBase = sy * scale
                    val pxBase = sx * scale
                    val feather = max(1, overlapPx)
                    for (ty in 0 until th) {
                        val wy = min(
                            if (sy > 0) (ty + 1f) / feather else 1f,
                            if (y1 < hLat) (th - ty) / feather.toFloat() else 1f,
                        ).coerceIn(0.01f, 1f)
                        val gy = pyBase + ty
                        if (gy >= outH) continue
                        for (tx in 0 until tw) {
                            val wx = min(
                                if (sx > 0) (tx + 1f) / feather else 1f,
                                if (x1 < wLat) (tw - tx) / feather.toFloat() else 1f,
                            ).coerceIn(0.01f, 1f)
                            val gx = pxBase + tx
                            if (gx >= outW) continue
                            val wgt = wy * wx
                            wAcc[gy * outW + gx] += wgt
                            for (bi in 0 until outB) {
                                val srcIdx = ((bi * th + ty) * tw + tx) * 3
                                val dstIdx = ((bi * outH + gy) * outW + gx) * 3
                                outData[dstIdx] += tileFloats[srcIdx] * wgt
                                outData[dstIdx + 1] += tileFloats[srcIdx + 1] * wgt
                                outData[dstIdx + 2] += tileFloats[srcIdx + 2] * wgt
                            }
                        }
                    }
                    if (x1 >= wLat) break
                    x0 += strideLat
                }
                if (y1 >= hLat) break
                y0 += strideLat
            }
        }

        for (bi in 0 until outB) {
            val bOff = bi * outH * outW * 3
            for (p in 0 until outH * outW) {
                val inv = 1f / wAcc[p].coerceAtLeast(1e-6f)
                outData[bOff + p * 3] = (outData[bOff + p * 3] * inv).coerceIn(0f, 1f)
                outData[bOff + p * 3 + 1] = (outData[bOff + p * 3 + 1] * inv).coerceIn(0f, 1f)
                outData[bOff + p * 3 + 2] = (outData[bOff + p * 3 + 2] * inv).coerceIn(0f, 1f)
            }
        }
        val outTensor = untrackedScope { Tensor.fromFloatArray(outData, outB.toLong(), outH.toLong(), outW.toLong(), 3L) }
        return ImageBatch(outTensor)
    }

    fun encodeTiled(
        vae: VaeModel,
        image: ImageBatch,
        tileSize: Int = 512,
        overlap: Int = 64,
    ): Tensor {
        val scale = vae.spatialDownscaleRatio.coerceAtLeast(1)
        val tilePx = (tileSize / scale).coerceAtLeast(4) * scale
        val overlapPx = (overlap.coerceIn(0, tilePx / 2) / scale) * scale
        val h = image.height
        val w = image.width
        if (h <= tilePx && w <= tilePx) {
            return withTiledGuard { vae.encode(image) }
        }

        val b = image.batchSize
        val outH = h / scale
        val outW = w / scale
        // Align spatial extent to an exact multiple of `scale` so tile coordinates never drift by sub-latent pixels.
        val alignedH = outH * scale
        val alignedW = outW * scale
        if (alignedH <= 0 || alignedW <= 0) {
            return withTiledGuard { vae.encode(image) }
        }
        val ch = vae.latentChannels
        val outData = FloatArray(b * ch * outH * outW)
        val wAcc = FloatArray(outH * outW)
        val stridePx = (tilePx - overlapPx).coerceAtLeast(scale)
        var preserve5d = false

        withTiledGuard {
            var y0 = 0
            while (y0 < alignedH) {
                val y1 = min(alignedH, y0 + tilePx)
                val sy = max(0, y1 - tilePx)
                var x0 = 0
                while (x0 < alignedW) {
                    val x1 = min(alignedW, x0 + tilePx)
                    val sx = max(0, x1 - tilePx)
                    val tileImg = untrackedScope {
                        ImageBatch(
                            image.tensor.slice(1, sy.toLong(), y1.toLong())
                                .slice(2, sx.toLong(), x1.toLong()).contiguous()
                        )
                    }
                    val encoded = try {
                        vae.encode(tileImg)
                    } finally {
                        tileImg.tensor.close()
                    }
                    if (encoded.ndim == 5) preserve5d = true
                    val (tileLat, th, tw) = try {
                        tensorScope {
                            val e = if (encoded.ndim == 5) encoded.select(2, 0) else encoded
                            Triple(
                                e.float32().cpu().contiguous().toFloatArray(),
                                e.size(2).toInt(),
                                e.size(3).toInt(),
                            )
                        }
                    } finally {
                        encoded.close()
                    }

                    val lyBase = sy / scale
                    val lxBase = sx / scale
                    val feather = max(1, overlapPx / scale)
                    for (ty in 0 until th) {
                        val wy = min(
                            if (sy > 0) (ty + 1f) / feather else 1f,
                            if (y1 < alignedH) (th - ty) / feather.toFloat() else 1f,
                        ).coerceIn(0.01f, 1f)
                        val gy = lyBase + ty
                        if (gy >= outH) continue
                        for (tx in 0 until tw) {
                            val wx = min(
                                if (sx > 0) (tx + 1f) / feather else 1f,
                                if (x1 < alignedW) (tw - tx) / feather.toFloat() else 1f,
                            ).coerceIn(0.01f, 1f)
                            val gx = lxBase + tx
                            if (gx >= outW) continue
                            val wgt = wy * wx
                            wAcc[gy * outW + gx] += wgt
                            for (bi in 0 until b) {
                                for (ci in 0 until ch) {
                                    val sIdx = ((bi * ch + ci) * th + ty) * tw + tx
                                    val dIdx = ((bi * ch + ci) * outH + gy) * outW + gx
                                    outData[dIdx] += tileLat[sIdx] * wgt
                                }
                            }
                        }
                    }
                    if (x1 >= alignedW) break
                    x0 += stridePx
                }
                if (y1 >= alignedH) break
                y0 += stridePx
            }
        }

        for (bi in 0 until b) {
            for (ci in 0 until ch) {
                val base = (bi * ch + ci) * outH * outW
                for (p in 0 until outH * outW) {
                    outData[base + p] /= wAcc[p].coerceAtLeast(1e-6f)
                }
            }
        }
        return untrackedScope {
            if (preserve5d) {
                Tensor.fromFloatArray(outData, b.toLong(), ch.toLong(), 1L, outH.toLong(), outW.toLong())
            } else {
                Tensor.fromFloatArray(outData, b.toLong(), ch.toLong(), outH.toLong(), outW.toLong())
            }
        }
    }

    /**
     * Runs a full-resolution VAE decode, falling back to spatial tiling if CUDA OOM still
     * occurs even after evicting other models from VRAM.
     */
    fun decodeWithTiledOomFallback(
        vae: VaeModel,
        latent: Tensor,
        fullResDecode: () -> ImageBatch,
    ): ImageBatch {
        return try {
            fullResDecode()
        } catch (e: TorchException) {
            val scale = vae.spatialDownscaleRatio.coerceAtLeast(1)
            val hPx = latent.size(-2).toInt() * scale
            val wPx = latent.size(-1).toInt() * scale
            if (!isInTiledCall && isCudaOom(e) && (hPx > 512 || wPx > 512)) {
                logger.warn(
                    "CUDA OOM during regular VAE decode ({}x{}); automatically retrying with tiled VAE decode (tile=512, overlap=64)",
                    wPx, hPx,
                )
                TorchRuntime.emptyCache()
                decodeTiled(vae, latent, tileSize = 512, overlap = 64)
            } else {
                throw e
            }
        }
    }

    /**
     * Runs a full-resolution VAE encode, falling back to spatial tiling if CUDA OOM still
     * occurs even after evicting other models from VRAM.
     */
    fun encodeWithTiledOomFallback(
        vae: VaeModel,
        image: ImageBatch,
        fullResEncode: () -> Tensor,
    ): Tensor {
        return try {
            fullResEncode()
        } catch (e: TorchException) {
            if (!isInTiledCall && isCudaOom(e) && (image.height > 512 || image.width > 512)) {
                logger.warn(
                    "CUDA OOM during regular VAE encode ({}x{}); automatically retrying with tiled VAE encode (tile=512, overlap=64)",
                    image.width, image.height,
                )
                TorchRuntime.emptyCache()
                encodeTiled(vae, image, tileSize = 512, overlap = 64)
            } else {
                throw e
            }
        }
    }

    private inline fun <T> withTiledGuard(block: () -> T): T {
        val prev = inTiledCall.get()
        inTiledCall.set(true)
        return try {
            block()
        } finally {
            inTiledCall.set(prev)
        }
    }
}
