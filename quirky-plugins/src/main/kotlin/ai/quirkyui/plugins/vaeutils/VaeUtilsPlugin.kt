package ai.quirkyui.plugins.vaeutils

import ai.quirkyui.core.*
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.builtin.ModelCache
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Kotlin port of `ComfyUI-VAE-Utils` (spacepxl):
 * - `VAEUtils_CustomVAELoader`
 * - `VAEUtils_DisableVAEOffload`
 * - `VAEUtils_VAEDecodeTiled` (overlapping feathered tiled VAE decode + optional pixel-shuffle upscale)
 * - `VAEUtils_LatentUpscale`
 * - `VAEUtils_WanLatentPreview` (fast RGB linear projection preview from 16ch Wan2.1 latents)
 * - `VAEUtils_TileModelPatch` (overlapping feathered 2D/3D spatial-temporal tiled diffusion forward wrapper)
 * - `VAEUtils_VisualizeTiles`
 * - `VAEUtils_ScaleLatents` (`scale` / `unscale` via `LatentFormat.processIn` / `processOut`)
 */
class VaeUtilsPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-VAE-Utils"

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("VAEUtils_CustomVAELoader") {
            displayName = "Load VAE (VAE Utils)"
            category = "VAE-Utils"
            comboInput("vae_name") { FolderPaths.listFiles("vae").ifEmpty { listOf("none") } }
            boolInput("disable_offload", default = true)
            output("VAE", "VAE")
            execute { inp ->
                val name = inp.string("vae_name")
                val file = FolderPaths.resolveFile("vae", name)
                    ?: error("VAE '$name' not found in vae folders")
                NodeResult(listOf(ModelCache.getOrLoadVae(file)))
            }
        },

        quirkyNode("VAEUtils_DisableVAEOffload") {
            displayName = "Disable VAE Offload (VAE Utils)"
            category = "VAE-Utils"
            input("vae", "VAE")
            boolInput("disable_offload", default = true)
            output("VAE", "VAE")
            execute { inp ->
                NodeResult(listOf(inp.require<VaeModel>("vae")))
            }
        },

        quirkyNode("VAEUtils_VAEDecodeTiled") {
            displayName = "VAE Decode (VAE Utils)"
            category = "VAE-Utils"
            input("samples", "LATENT")
            input("vae", "VAE")
            intInput("upscale", default = -1, min = -1, max = 8)
            boolInput("tile", default = false)
            intInput("tile_size", default = 512, min = 64, max = 4096, step = 32)
            intInput("overlap", default = 64, min = 0, max = 4096, step = 32)
            intInput("temporal_size", default = 4096, min = 8, max = 4096, step = 4)
            intInput("temporal_overlap", default = 64, min = 4, max = 4096, step = 4)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val samples = inp.require<Latent>("samples")
                val vae = inp.require<VaeModel>("vae")
                val upscaleReq = inp.int("upscale", -1)
                val doTile = inp.bool("tile", false)
                val tileSize = inp.int("tile_size", 512)
                var overlap = inp.int("overlap", 64)
                if (tileSize < overlap * 4) overlap = tileSize / 4

                val comp = vae.spatialDownscaleRatio.coerceAtLeast(1)
                var img = if (!doTile) {
                    vae.decode(samples.samples).tensor
                } else {
                    decodeTiled2d(vae, samples.samples, max(8, tileSize / comp), max(0, overlap / comp))
                }

                // Pixel-shuffle post-upscale if VAE outputs packed channels (e.g. 12ch -> 2x RGB)
                val ch = img.size(-1).toInt()
                val upscale = if (upscaleReq < 1) {
                    if (ch == 3) 1 else if (ch % 3 == 0) sqrt((ch / 3).toDouble()).roundToInt() else 1
                } else upscaleReq
                if (upscale > 1 && ch == 3 * upscale * upscale) {
                    img = untrackedScope {
                        tensorScope {
                            val b = img.size(0); val h = img.size(1); val w = img.size(2)
                            val u = upscale.toLong()
                            img.permute(0, 3, 1, 2).contiguous()
                                .reshape(b, 3L, u, u, h, w)
                                .permute(0, 1, 4, 2, 5, 3).contiguous()
                                .reshape(b, 3L, h * u, w * u)
                                .permute(0, 2, 3, 1).contiguous()
                                .detachFromScope()
                        }
                    }
                }
                NodeResult(listOf(ImageBatch(img)))
            }
        },

        quirkyNode("VAEUtils_LatentUpscale") {
            displayName = "Latent Upscale (VAE Utils)"
            category = "VAE-Utils"
            input("samples", "LATENT")
            comboInput("model", listOf("bilinear_2x", "bicubic_2x", "nearest_2x"), default = "bicubic_2x")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val mode = when (inp.string("model", "bicubic_2x")) {
                    "bilinear_2x" -> "bilinear"
                    "nearest_2x" -> "nearest-exact"
                    else -> "bicubic"
                }
                val up = untrackedScope {
                    tensorScope {
                        val s = lat.samples
                        val h = s.size(-2) * 2
                        val w = s.size(-1) * 2
                        if (s.ndim == 5) {
                            val (b, c, t, oh, ow) = s.shape.let { listOf(it[0], it[1], it[2], it[3], it[4]) }
                            s.permute(0, 2, 1, 3, 4).contiguous().reshape(b * t, c, oh, ow)
                                .interpolate2d(h, w, mode = mode)
                                .reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
                                .detachFromScope()
                        } else {
                            s.interpolate2d(h, w, mode = mode).detachFromScope()
                        }
                    }
                }
                NodeResult(listOf(lat.copy(samples = up)))
            }
        },

        quirkyNode("VAEUtils_WanLatentPreview") {
            displayName = "Wan Latent Preview (VAE Utils)"
            category = "VAE-Utils"
            input("samples", "LATENT")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val img = LatentFormat.Wan21.toPreviewImage(lat.samples)
                    ?: error("Failed to render Wan2.1 latent preview")
                NodeResult(listOf(ImageCodec.bufferedImageToTensor(img)))
            }
        },

        quirkyNode("VAEUtils_TileModelPatch") {
            displayName = "Tile Model Patch (VAE Utils)"
            category = "VAE-Utils"
            input("model", "MODEL")
            intInput("tile_t", default = 13, min = 3, max = 1024)
            intInput("tile_h", default = 78, min = 16, max = 1024, step = 2)
            intInput("tile_w", default = 78, min = 16, max = 1024, step = 2)
            intInput("min_overlap_t", default = 5, min = 0, max = 512)
            intInput("min_overlap_h", default = 16, min = 0, max = 512, step = 2)
            intInput("min_overlap_w", default = 16, min = 0, max = 512, step = 2)
            intInput("drop_first_t", default = 2, min = 0, max = 64)
            boolInput("patch_memory_estimate", default = true)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val tileT = inp.int("tile_t", 13)
                val tileH = inp.int("tile_h", 78)
                val tileW = inp.int("tile_w", 78)
                val ovT = inp.int("min_overlap_t", 5)
                val ovH = inp.int("min_overlap_h", 16)
                val ovW = inp.int("min_overlap_w", 16)
                val dropFirstT = inp.int("drop_first_t", 2)

                val patched = model.withForwardWrapper { x, sigma, cond, device, isNeg, next ->
                    val hLen = x.size(-2).toInt()
                    val wLen = x.size(-1).toInt()
                    val hTiles = getTiles(hLen, tileH, ovH)
                    val wTiles = getTiles(wLen, tileW, ovW)
                    val tTiles = if (x.ndim == 5) getTiles(x.size(2).toInt(), tileT, ovT) else null

                    if (hTiles.size == 1 && wTiles.size == 1 && (tTiles == null || tTiles.size == 1)) {
                        next(x, sigma, cond, device, isNeg)
                    } else {
                        // Accumulate weighted tile predictions on CPU float32 for zero-seam blending
                        val shape = x.shape
                        val totalElems = x.numel.toInt()
                        val acc = FloatArray(totalElems)
                        val alpha = FloatArray(totalElems)
                        val b = shape[0].toInt()
                        val c = shape[1].toInt()

                        if (x.ndim == 4) {
                            for ((hi, hSpan) in hTiles.withIndex()) {
                                val mh = get1dMask(hi, hTiles)
                                for ((wi, wSpan) in wTiles.withIndex()) {
                                    val mw = get1dMask(wi, wTiles)
                                    val tileArr = tensorScope {
                                        val xTile = x.slice(2, hSpan.first.toLong(), hSpan.second.toLong())
                                            .slice(3, wSpan.first.toLong(), wSpan.second.toLong())
                                            .contiguous()
                                        next(xTile, sigma, cond, device, isNeg).float32().cpu().toFloatArray()
                                    }
                                    val th = hSpan.second - hSpan.first
                                    val tw = wSpan.second - wSpan.first
                                    var src = 0
                                    for (bi in 0 until b) {
                                        for (ci in 0 until c) {
                                            val bcOff = (bi * c + ci) * hLen * wLen
                                            for (y in 0 until th) {
                                                val wy = mh[y]
                                                val dstRow = bcOff + (hSpan.first + y) * wLen + wSpan.first
                                                for (xx in 0 until tw) {
                                                    val wgt = wy * mw[xx]
                                                    acc[dstRow + xx] += tileArr[src++] * wgt
                                                    alpha[dstRow + xx] += wgt
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            val tLen = shape[2].toInt()
                            for ((ti, tSpan) in tTiles!!.withIndex()) {
                                val mt = get1dMask(ti, tTiles, dropFirstT)
                                for ((hi, hSpan) in hTiles.withIndex()) {
                                    val mh = get1dMask(hi, hTiles)
                                    for ((wi, wSpan) in wTiles.withIndex()) {
                                        val mw = get1dMask(wi, wTiles)
                                        val tileArr = tensorScope {
                                            val xTile = x.slice(2, tSpan.first.toLong(), tSpan.second.toLong())
                                                .slice(3, hSpan.first.toLong(), hSpan.second.toLong())
                                                .slice(4, wSpan.first.toLong(), wSpan.second.toLong())
                                                .contiguous()
                                            next(xTile, sigma, cond, device, isNeg).float32().cpu().toFloatArray()
                                        }
                                        val tt = tSpan.second - tSpan.first
                                        val th = hSpan.second - hSpan.first
                                        val tw = wSpan.second - wSpan.first
                                        var src = 0
                                        for (bi in 0 until b) {
                                            for (ci in 0 until c) {
                                                val bcOff = (bi * c + ci) * tLen * hLen * wLen
                                                for (tf in 0 until tt) {
                                                    val wt = mt[tf]
                                                    val tOff = bcOff + (tSpan.first + tf) * hLen * wLen
                                                    for (y in 0 until th) {
                                                        val wty = wt * mh[y]
                                                        val dstRow = tOff + (hSpan.first + y) * wLen + wSpan.first
                                                        for (xx in 0 until tw) {
                                                            val wgt = wty * mw[xx]
                                                            acc[dstRow + xx] += tileArr[src++] * wgt
                                                            alpha[dstRow + xx] += wgt
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for (k in acc.indices) {
                            acc[k] = if (alpha[k] > 1e-8f) acc[k] / alpha[k] else 0f
                        }
                        Tensor.fromFloatArray(acc, *shape).to(device = device, dtype = x.dtype)
                    }
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("VAEUtils_VisualizeTiles") {
            displayName = "Visualize Tiles (VAE Utils)"
            category = "VAE-Utils"
            intInput("length", default = 21, min = 1, max = 4096)
            intInput("tile_size", default = 13, min = 1, max = 4096)
            intInput("min_overlap", default = 5, min = 0, max = 4096)
            intInput("drop_first", default = 2, min = 0, max = 512)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val length = inp.int("length", 21)
                val tileSize = inp.int("tile_size", 13)
                val minOv = inp.int("min_overlap", 5)
                val dropFirst = inp.int("drop_first", 2)
                val tiles = getTiles(length, tileSize, minOv)
                val rows = tiles.size
                val data = FloatArray(rows * length * 3)
                for ((idx, span) in tiles.withIndex()) {
                    val m = get1dMask(idx, tiles, dropFirst)
                    for (x in span.first until span.second) {
                        val v = m[x - span.first]
                        val p = (idx * length + x) * 3
                        data[p] = v; data[p + 1] = v; data[p + 2] = v
                    }
                }
                val img = untrackedScope {
                    tensorScope {
                        Tensor.fromFloatArray(data, 1L, rows.toLong(), length.toLong(), 3L)
                            .permute(0, 3, 1, 2).contiguous()
                            .interpolate2d((rows * 8).toLong(), (length * 8).toLong(), mode = "nearest-exact")
                            .permute(0, 2, 3, 1).contiguous()
                            .detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(img)))
            }
        },

        quirkyNode("VAEUtils_ScaleLatents") {
            displayName = "Scale/Unscale Latents (VAE Utils)"
            category = "VAE-Utils"
            input("latents", "LATENT")
            comboInput("direction", listOf("scale", "unscale"), default = "scale")
            comboInput("latent_type", listOf("SDXL", "Wan21", "Flux2"), default = "Wan21")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("latents")
                val dir = inp.string("direction", "scale")
                val fmt = when (inp.string("latent_type", "Wan21")) {
                    "SDXL" -> LatentFormat.SDXL
                    "Flux2" -> LatentFormat.Flux2
                    else -> LatentFormat.Wan21
                }
                val out = untrackedScope {
                    if (dir == "scale") fmt.processIn(lat.samples) else fmt.processOut(lat.samples)
                }
                NodeResult(listOf(lat.copy(samples = out)))
            }
        },
    )

    companion object {
        fun getTiles(length: Int, tileSizeIn: Int, minOverlapIn: Int): List<Pair<Int, Int>> {
            val tileSize = tileSizeIn.coerceAtLeast(1)
            if (length <= tileSize) return listOf(0 to length)
            val minOverlap = minOverlapIn.coerceIn(0, tileSize - 1)
            val stride = (tileSize - minOverlap).coerceAtLeast(1)
            val numTiles = ceil((length - tileSize).toDouble() / stride).toInt() + 1
            if (numTiles <= 1) return listOf(0 to length)
            val actualStride = (length - tileSize).toDouble() / (numTiles - 1)
            return List(numTiles) { i ->
                val s = (i * actualStride).roundToInt().coerceIn(0, length - tileSize)
                s to (s + tileSize).coerceAtMost(length)
            }
        }

        fun get1dMask(idx: Int, tiles: List<Pair<Int, Int>>, dropFirst: Int = 0): FloatArray {
            val (start, end) = tiles[idx]
            val len = end - start
            val mask = FloatArray(len) { 1.0f }
            if (idx > 0) {
                val prevEnd = tiles[idx - 1].second
                val ov = (prevEnd - start).coerceIn(0, len)
                val df = dropFirst.coerceIn(0, ov)
                for (i in 0 until df) mask[i] = 0.0f
                val ramp = ov - df
                if (ramp > 0) {
                    for (i in 0 until ramp) {
                        mask[df + i] = (i + 1).toFloat() / (ramp + 1).toFloat()
                    }
                }
            }
            if (idx < tiles.lastIndex) {
                val nextStart = tiles[idx + 1].first
                val ov = (end - nextStart).coerceIn(0, len)
                if (ov > 0) {
                    for (i in 0 until ov) {
                        val pos = len - ov + i
                        val w = (ov - i).toFloat() / (ov + 1).toFloat()
                        mask[pos] = min(mask[pos], w)
                    }
                }
            }
            return mask
        }

        private fun decodeTiled2d(vae: VaeModel, samples: Tensor, tileLat: Int, overlapLat: Int): Tensor {
            val s4 = if (samples.ndim == 5) samples.select(2, 0) else samples
            val b = s4.size(0).toInt()
            val hLat = s4.size(2).toInt()
            val wLat = s4.size(3).toInt()
            val hTiles = getTiles(hLat, tileLat, overlapLat)
            val wTiles = getTiles(wLat, tileLat, overlapLat)
            if (hTiles.size == 1 && wTiles.size == 1) return vae.decode(samples).tensor

            val scale = vae.spatialDownscaleRatio
            val outH = hLat * scale
            val outW = wLat * scale
            var acc: FloatArray? = null
            var alpha: FloatArray? = null
            var outC = 3

            for ((hi, hSpan) in hTiles.withIndex()) {
                val mh = get1dMask(hi, hTiles.map { (it.first * scale) to (it.second * scale) })
                for ((wi, wSpan) in wTiles.withIndex()) {
                    val mw = get1dMask(wi, wTiles.map { (it.first * scale) to (it.second * scale) })
                    val tileBatch = tensorScope {
                        val sub = s4.slice(2, hSpan.first.toLong(), hSpan.second.toLong())
                            .slice(3, wSpan.first.toLong(), wSpan.second.toLong())
                            .contiguous()
                        val subIn = if (samples.ndim == 5) sub.unsqueeze(2) else sub
                        vae.decode(subIn)
                    }
                    outC = tileBatch.channels
                    if (acc == null) {
                        acc = FloatArray(b * outH * outW * outC)
                        alpha = FloatArray(b * outH * outW)
                    }
                    val tileArr = tileBatch.tensor.float32().cpu().toFloatArray()
                    tileBatch.tensor.close()
                    val th = tileBatch.height
                    val tw = tileBatch.width
                    val y0 = hSpan.first * scale
                    val x0 = wSpan.first * scale
                    var src = 0
                    for (bi in 0 until b) {
                        for (y in 0 until th) {
                            val wy = mh[y.coerceAtMost(mh.lastIndex)]
                            for (x in 0 until tw) {
                                val wgt = wy * mw[x.coerceAtMost(mw.lastIndex)]
                                val pixIdx = (bi * outH + y0 + y) * outW + (x0 + x)
                                alpha!![pixIdx] += wgt
                                val dst = pixIdx * outC
                                for (ci in 0 until outC) {
                                    acc[dst + ci] += tileArr[src++] * wgt
                                }
                            }
                        }
                    }
                }
            }
            val finalArr = acc!!
            val wArr = alpha!!
            for (p in wArr.indices) {
                val inv = if (wArr[p] > 1e-8f) 1f / wArr[p] else 0f
                val base = p * outC
                for (ci in 0 until outC) finalArr[base + ci] = (finalArr[base + ci] * inv).coerceIn(0f, 1f)
            }
            return untrackedScope {
                Tensor.fromFloatArray(finalArr, b.toLong(), outH.toLong(), outW.toLong(), outC.toLong())
            }
        }
    }
}
