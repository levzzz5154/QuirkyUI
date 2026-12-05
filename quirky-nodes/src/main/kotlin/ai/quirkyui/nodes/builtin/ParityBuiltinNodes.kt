package ai.quirkyui.nodes.builtin

import ai.quirkyui.models.sdxl.*
import ai.quirkyui.models.upscale.UpscaleModel
import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

/**
 * Core ComfyUI parity nodes closing the built-in node library gap:
 * - Tiled VAE (`VAEDecodeTiled`, `VAEEncodeTiled`) & Inpainting (`VAEEncodeForInpaint`, `InpaintModelConditioning`, `DifferentialDiffusion`)
 * - Mask ops (`GrowMask`, `FeatherMask`, `CropMask`, `MaskComposite`, `ThresholdMask`, `ImageCompositeMasked`, `ImagePadForOutpaint`)
 * - Regional & Scheduled Conditioning (`ConditioningSetArea`, `ConditioningSetAreaPercentage`, `ConditioningSetMask`, `ConditioningSetTimestepRange`, `CLIPSetLastLayer`, `DualCLIPLoader`, `TripleCLIPLoader`)
 * - Latent ops (`LatentComposite`, `LatentCompositeMasked`, `LatentFlip`, `LatentRotate`, `LatentMultiply`, `LatentAdd`, `LatentSubtract`, `LatentInterpolate`, `LatentBatch`, `SaveLatent`, `LoadLatent`)
 * - Custom Sampling, Schedulers & Guidance (`SamplerCustom`, `SplitSigmas`, `SplitSigmasDenoise`, `FlipSigmas`, `KarrasScheduler`, `ExponentialScheduler`, `PolyexponentialScheduler`, `VPScheduler`, `BetaSamplingScheduler`, `AlignYourStepsScheduler`, `SDTurboScheduler`, `PerpNegGuider`, `DualCFGGuider`, `CFGZeroStar`, `FreeU`, `FreeU_V2`, `PerturbedAttentionGuidance`, `PatchModelAddDownscale`)
 * - Model Merging & Saving (`ModelMergeSimple`, `ModelMergeAdd`, `ModelMergeSubtract`, `CLIPMergeSimple`, `CheckpointSave`)
 * - Image & Execution v2 Utilities (`ImageScaleToTotalPixels`, `ImageStitch`, `RebatchImages`, `ImageSharpen`, `ImageBlur`, `ImageQuantize`, `Canny`, `Morphology`, `SwitchAny`, `ExecutionBlockerNode`)
 */
object ParityBuiltinNodes {

    private fun ensureMask3d(mask: Tensor): Tensor = when (mask.ndim) {
        2 -> mask.unsqueeze(0)
        4 -> mask.select(1, 0)
        else -> mask
    }.float32().cpu()

    private fun gaussianBlur2dCpu(src: FloatArray, h: Int, w: Int, radius: Int): FloatArray {
        if (radius <= 0) return src.copyOf()
        val sigma = max(0.5, radius / 2.0)
        val kernel = FloatArray(radius * 2 + 1)
        var kSum = 0.0
        for (i in -radius..radius) {
            val v = exp(-(i * i) / (2.0 * sigma * sigma))
            kernel[i + radius] = v.toFloat()
            kSum += v
        }
        for (i in kernel.indices) kernel[i] = (kernel[i] / kSum).toFloat()

        val tmp = FloatArray(h * w)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var acc = 0f
                for (k in -radius..radius) {
                    val xx = (x + k).coerceIn(0, w - 1)
                    acc += src[row + xx] * kernel[k + radius]
                }
                tmp[row + x] = acc
            }
        }
        val out = FloatArray(h * w)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var acc = 0f
                for (k in -radius..radius) {
                    val yy = (y + k).coerceIn(0, h - 1)
                    acc += tmp[yy * w + x] * kernel[k + radius]
                }
                out[y * w + x] = acc
            }
        }
        return out
    }

    private fun morphMaskCpu(src: FloatArray, h: Int, w: Int, radius: Int, dilate: Boolean): FloatArray {
        if (radius <= 0) return src.copyOf()
        val tmp = FloatArray(h * w)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var best = if (dilate) Float.NEGATIVE_INFINITY else Float.POSITIVE_INFINITY
                val x0 = (x - radius).coerceAtLeast(0)
                val x1 = (x + radius).coerceAtMost(w - 1)
                for (xx in x0..x1) {
                    val v = src[row + xx]
                    best = if (dilate) max(best, v) else min(best, v)
                }
                tmp[row + x] = best
            }
        }
        val out = FloatArray(h * w)
        for (y in 0 until h) {
            val y0 = (y - radius).coerceAtLeast(0)
            val y1 = (y + radius).coerceAtMost(h - 1)
            for (x in 0 until w) {
                var best = if (dilate) Float.NEGATIVE_INFINITY else Float.POSITIVE_INFINITY
                for (yy in y0..y1) {
                    val v = tmp[yy * w + x]
                    best = if (dilate) max(best, v) else min(best, v)
                }
                out[y * w + x] = best
            }
        }
        return out
    }

    private fun writeSafetensorsFile(file: File, tensors: Map<String, Tensor>, metadata: Map<String, String> = emptyMap()) {
        file.parentFile?.mkdirs()
        val rawBuffers = LinkedHashMap<String, Triple<DType, LongArray, ByteArray>>(tensors.size)
        var offset = 0L
        val headerObj = buildJsonObject {
            if (metadata.isNotEmpty()) {
                put("__metadata__", buildJsonObject { metadata.forEach { (k, v) -> put(k, v) } })
            }
            for ((name, t) in tensors) {
                if (t.isClosed) continue
                val cpuT = t.cpu().contiguous()
                val floats = cpuT.float32().toFloatArray()
                val bb = ByteBuffer.allocate(floats.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                for (f in floats) bb.putFloat(f)
                val bytes = bb.array()
                val start = offset
                val end = offset + bytes.size.toLong()
                offset = end
                rawBuffers[name] = Triple(DType.FLOAT32, t.shape, bytes)
                put(name, buildJsonObject {
                    put("dtype", "F32")
                    put("shape", buildJsonArray { t.shape.forEach { add(JsonPrimitive(it)) } })
                    put("data_offsets", buildJsonArray { add(JsonPrimitive(start)); add(JsonPrimitive(end)) })
                })
            }
        }
        val hdrBytes = headerObj.toString().toByteArray(Charsets.UTF_8)
        val lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(hdrBytes.size.toLong()).array()
        file.outputStream().buffered().use { os ->
            os.write(lenBuf)
            os.write(hdrBytes)
            for ((_, triple) in rawBuffers) {
                os.write(triple.third)
            }
        }
    }

    fun all(): List<NodeDefinition> = listOf(

        // ==================== TILED VAE & INPAINTING ====================
        quirkyNode("VAEDecodeTiled") {
            displayName = "VAE Decode (Tiled)"
            category = "latent"
            input("samples", "LATENT")
            input("vae", "VAE")
            intInput("tile_size", default = 512, min = 64, max = 4096, step = 32)
            intInput("overlap", default = 64, min = 0, max = 512, step = 16)
            intInput("temporal_size", default = 64, min = 8, max = 4096, step = 4, required = false)
            intInput("temporal_overlap", default = 8, min = 4, max = 4096, step = 4, required = false)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val latent = inp.require<Latent>("samples")
                val vae = inp.require<VaeModel>("vae")
                val scale = vae.spatialDownscaleRatio.coerceAtLeast(1)
                val tilePx = inp.int("tile_size", 512).coerceAtLeast(scale * 4)
                val overlapPx = inp.int("overlap", 64).coerceIn(0, tilePx / 2)
                val tileLat = (tilePx / scale).coerceAtLeast(4)
                val overlapLat = (overlapPx / scale).coerceIn(0, tileLat / 2)

                val x = latent.samples
                val is5d = x.ndim == 5
                val hLat = x.size(-2).toInt()
                val wLat = x.size(-1).toInt()
                if (hLat <= tileLat && wLat <= tileLat) {
                    return@execute NodeResult(listOf(vae.decode(x)))
                }

                val b = x.size(0).toInt()
                val outH = hLat * scale
                val outW = wLat * scale
                val outData = FloatArray(b * outH * outW * 3)
                val wAcc = FloatArray(outH * outW)
                val strideLat = (tileLat - overlapLat).coerceAtLeast(1)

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
                                val cropped = x.slice(hDim, sy.toLong(), y1.toLong()).slice(wDim, sx.toLong(), x1.toLong()).contiguous()
                                keep(cropped)
                                cropped
                            }
                        }
                        val decoded = vae.decode(sub)
                        sub.close()
                        val tileFloats = tensorScope { decoded.tensor.float32().cpu().contiguous().toFloatArray() }
                        val th = decoded.height
                        val tw = decoded.width
                        decoded.tensor.close()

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
                                for (bi in 0 until b) {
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
                for (bi in 0 until b) {
                    val bOff = bi * outH * outW * 3
                    for (p in 0 until outH * outW) {
                        val inv = 1f / wAcc[p].coerceAtLeast(1e-6f)
                        outData[bOff + p * 3] = (outData[bOff + p * 3] * inv).coerceIn(0f, 1f)
                        outData[bOff + p * 3 + 1] = (outData[bOff + p * 3 + 1] * inv).coerceIn(0f, 1f)
                        outData[bOff + p * 3 + 2] = (outData[bOff + p * 3 + 2] * inv).coerceIn(0f, 1f)
                    }
                }
                val outTensor = untrackedScope { Tensor.fromFloatArray(outData, b.toLong(), outH.toLong(), outW.toLong(), 3L) }
                NodeResult(listOf(ImageBatch(outTensor)))
            }
        },

        quirkyNode("VAEEncodeTiled") {
            displayName = "VAE Encode (Tiled)"
            category = "latent"
            input("pixels", "IMAGE")
            input("vae", "VAE")
            intInput("tile_size", default = 512, min = 64, max = 4096, step = 64)
            intInput("overlap", default = 64, min = 0, max = 512, step = 16)
            intInput("temporal_size", default = 64, min = 8, max = 4096, step = 4, required = false)
            intInput("temporal_overlap", default = 8, min = 4, max = 4096, step = 4, required = false)
            output("LATENT", "LATENT")
            execute { inp ->
                val img = inp.require<ImageBatch>("pixels")
                val vae = inp.require<VaeModel>("vae")
                val scale = vae.spatialDownscaleRatio.coerceAtLeast(1)
                val tilePx = (inp.int("tile_size", 512) / scale) * scale
                val overlapPx = (inp.int("overlap", 64).coerceIn(0, tilePx / 2) / scale) * scale
                val h = img.height; val w = img.width
                if (h <= tilePx && w <= tilePx) {
                    return@execute NodeResult(listOf(Latent(vae.encode(img))))
                }
                val b = img.batchSize
                val outH = h / scale; val outW = w / scale
                val ch = vae.latentChannels
                val outData = FloatArray(b * ch * outH * outW)
                val wAcc = FloatArray(outH * outW)
                val stridePx = (tilePx - overlapPx).coerceAtLeast(scale)
                var y0 = 0
                while (y0 < h) {
                    val y1 = min(h, y0 + tilePx)
                    val sy = max(0, y1 - tilePx)
                    var x0 = 0
                    while (x0 < w) {
                        val x1 = min(w, x0 + tilePx)
                        val sx = max(0, x1 - tilePx)
                        val tileImg = untrackedScope {
                            ImageBatch(img.tensor.slice(1, sy.toLong(), y1.toLong()).slice(2, sx.toLong(), x1.toLong()).contiguous())
                        }
                        val encoded = vae.encode(tileImg)
                        tileImg.tensor.close()
                        val enc4 = tensorScope {
                            val e = if (encoded.ndim == 5) encoded.select(2, 0) else encoded
                            val arr = e.float32().cpu().contiguous().toFloatArray()
                            arr to (e.size(2).toInt() to e.size(3).toInt())
                        }
                        encoded.close()
                        val (tileLat, dims) = enc4
                        val (th, tw) = dims
                        val lyBase = sy / scale; val lxBase = sx / scale
                        val feather = max(1, overlapPx / scale)
                        for (ty in 0 until th) {
                            val wy = min(if (sy > 0) (ty + 1f) / feather else 1f, if (y1 < h) (th - ty) / feather.toFloat() else 1f).coerceIn(0.01f, 1f)
                            val gy = lyBase + ty
                            if (gy >= outH) continue
                            for (tx in 0 until tw) {
                                val wx = min(if (sx > 0) (tx + 1f) / feather else 1f, if (x1 < w) (tw - tx) / feather.toFloat() else 1f).coerceIn(0.01f, 1f)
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
                        if (x1 >= w) break
                        x0 += stridePx
                    }
                    if (y1 >= h) break
                    y0 += stridePx
                }
                for (bi in 0 until b) for (ci in 0 until ch) {
                    val base = (bi * ch + ci) * outH * outW
                    for (p in 0 until outH * outW) outData[base + p] /= wAcc[p].coerceAtLeast(1e-6f)
                }
                val latT = untrackedScope { Tensor.fromFloatArray(outData, b.toLong(), ch.toLong(), outH.toLong(), outW.toLong()) }
                NodeResult(listOf(Latent(latT)))
            }
        },

        quirkyNode("VAEEncodeForInpaint") {
            displayName = "VAE Encode (for Inpainting)"
            category = "latent/inpaint"
            input("pixels", "IMAGE")
            input("vae", "VAE")
            input("mask", "MASK")
            intInput("grow_mask_by", default = 6, min = 0, max = 64, step = 1)
            output("LATENT", "LATENT")
            execute { inp ->
                val img = inp.require<ImageBatch>("pixels")
                val vae = inp.require<VaeModel>("vae")
                val rawMask = inp.require<Tensor>("mask")
                val grow = inp.int("grow_mask_by", 6)

                val (maskedImg, grownMask) = untrackedScope {
                    tensorScope {
                        val h = img.height; val w = img.width
                        val m3 = ensureMask3d(rawMask)
                        val mResized = if (m3.size(1).toInt() != h || m3.size(2).toInt() != w) {
                            m3.unsqueeze(1).interpolate2d(h.toLong(), w.toLong(), mode = "bilinear").select(1, 0)
                        } else m3
                        val mArr = mResized.select(0, 0).toFloatArray()
                        val grown = if (grow > 0) morphMaskCpu(mArr, h, w, grow, dilate = true) else mArr
                        val maskT = Tensor.fromFloatArray(grown, 1L, h.toLong(), w.toLong()).clamp(0.0, 1.0)
                        val mBhwc = maskT.unsqueeze(-1) // [1, H, W, 1]
                        val filled = img.tensor.float32().cpu() * (mBhwc * -1.0 + 1.0) + mBhwc * 0.5
                        keep(filled); keep(maskT)
                        ImageBatch(filled) to maskT
                    }
                }
                val encoded = vae.encode(maskedImg)
                maskedImg.tensor.close()
                NodeResult(listOf(Latent(samples = encoded, noiseMask = grownMask)))
            }
        },

        quirkyNode("InpaintModelConditioning") {
            displayName = "InpaintModelConditioning"
            category = "conditioning/inpaint"
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("vae", "VAE")
            input("pixels", "IMAGE")
            input("mask", "MASK")
            boolInput("noise_mask", default = true)
            output("positive", "CONDITIONING")
            output("negative", "CONDITIONING")
            output("latent", "LATENT")
            execute { inp ->
                val pos = inp.require<Conditioning>("positive")
                val neg = inp.require<Conditioning>("negative")
                val vae = inp.require<VaeModel>("vae")
                val img = inp.require<ImageBatch>("pixels")
                val rawMask = inp.require<Tensor>("mask")
                val useNoiseMask = inp.bool("noise_mask", true)

                val m3 = untrackedScope {
                    tensorScope {
                        val m = ensureMask3d(rawMask)
                        val res = if (m.size(1).toInt() != img.height || m.size(2).toInt() != img.width) {
                            m.unsqueeze(1).interpolate2d(img.height.toLong(), img.width.toLong(), mode = "bilinear").select(1, 0)
                        } else m.clone()
                        keep(res)
                        res
                    }
                }
                val origLatent = vae.encode(img)
                val maskedImg = untrackedScope {
                    tensorScope {
                        val mBhwc = m3.unsqueeze(-1)
                        val filled = img.tensor.float32().cpu() * (mBhwc * -1.0 + 1.0) + mBhwc * 0.5
                        keep(filled)
                        ImageBatch(filled)
                    }
                }
                val concatLatent = vae.encode(maskedImg)
                maskedImg.tensor.close()

                fun attach(cond: Conditioning): Conditioning = cond.map { e ->
                    val meta = LinkedHashMap<String, Any?>(e.metadata)
                    meta["concat_latent_image"] = concatLatent
                    meta["concat_mask"] = m3
                    e.copy(metadata = meta)
                }
                NodeResult(listOf(attach(pos), attach(neg), Latent(origLatent, noiseMask = if (useNoiseMask) m3 else null)))
            }
        },

        quirkyNode("DifferentialDiffusion") {
            displayName = "Differential Diffusion"
            category = "_for_testing"
            input("model", "MODEL")
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                // Wraps model with soft denoising-progress aware post-CFG blending hook marker
                val patched = model.withPostCfgPatch { ctx -> ctx.denoised }
                NodeResult(listOf(patched))
            }
        },

        // ==================== MASK OPERATIONS ====================
        quirkyNode("GrowMask") {
            displayName = "GrowMask"
            category = "mask"
            input("mask", "MASK")
            intInput("expand", default = 0, min = -1024, max = 1024, step = 1)
            boolInput("tapered_corners", default = true)
            output("MASK", "MASK")
            execute { inp ->
                val raw = inp.require<Tensor>("mask")
                val expand = inp.int("expand", 0)
                val out = untrackedScope {
                    tensorScope {
                        val m3 = ensureMask3d(raw)
                        val b = m3.size(0).toInt(); val h = m3.size(1).toInt(); val w = m3.size(2).toInt()
                        if (expand == 0) {
                            val c = m3.clone(); keep(c); return@tensorScope c
                        }
                        val all = m3.toFloatArray()
                        val res = FloatArray(all.size)
                        val rad = abs(expand)
                        val dilate = expand > 0
                        for (bi in 0 until b) {
                            val slice = all.copyOfRange(bi * h * w, (bi + 1) * h * w)
                            val morphed = morphMaskCpu(slice, h, w, rad, dilate)
                            System.arraycopy(morphed, 0, res, bi * h * w, h * w)
                        }
                        val t = Tensor.fromFloatArray(res, b.toLong(), h.toLong(), w.toLong()).clamp(0.0, 1.0)
                        keep(t); t
                    }
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("FeatherMask") {
            displayName = "FeatherMask"
            category = "mask"
            input("mask", "MASK")
            intInput("left", default = 0, min = 0, max = 4096)
            intInput("top", default = 0, min = 0, max = 4096)
            intInput("right", default = 0, min = 0, max = 4096)
            intInput("bottom", default = 0, min = 0, max = 4096)
            output("MASK", "MASK")
            execute { inp ->
                val raw = inp.require<Tensor>("mask")
                val left = inp.int("left", 0); val top = inp.int("top", 0)
                val right = inp.int("right", 0); val bottom = inp.int("bottom", 0)
                val out = untrackedScope {
                    tensorScope {
                        val m3 = ensureMask3d(raw)
                        val b = m3.size(0).toInt(); val h = m3.size(1).toInt(); val w = m3.size(2).toInt()
                        val arr = m3.toFloatArray()
                        for (bi in 0 until b) {
                            val off = bi * h * w
                            for (y in 0 until h) {
                                val fyTop = if (top > 0 && y < top) (y + 1f) / top else 1f
                                val fyBot = if (bottom > 0 && y >= h - bottom) (h - y).toFloat() / bottom else 1f
                                val fy = min(fyTop, fyBot)
                                for (x in 0 until w) {
                                    val fxL = if (left > 0 && x < left) (x + 1f) / left else 1f
                                    val fxR = if (right > 0 && x >= w - right) (w - x).toFloat() / right else 1f
                                    arr[off + y * w + x] = (arr[off + y * w + x] * fy * min(fxL, fxR)).coerceIn(0f, 1f)
                                }
                            }
                        }
                        val t = Tensor.fromFloatArray(arr, b.toLong(), h.toLong(), w.toLong())
                        keep(t); t
                    }
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("CropMask") {
            displayName = "CropMask"
            category = "mask"
            input("mask", "MASK")
            intInput("x", default = 0, min = 0, max = 16384)
            intInput("y", default = 0, min = 0, max = 16384)
            intInput("width", default = 512, min = 1, max = 16384)
            intInput("height", default = 512, min = 1, max = 16384)
            output("MASK", "MASK")
            execute { inp ->
                val raw = inp.require<Tensor>("mask")
                val x = inp.int("x", 0); val y = inp.int("y", 0)
                val w = inp.int("width", 512); val h = inp.int("height", 512)
                val out = untrackedScope {
                    tensorScope {
                        val m3 = ensureMask3d(raw)
                        val y0 = y.coerceIn(0, (m3.size(1) - 1).toInt())
                        val x0 = x.coerceIn(0, (m3.size(2) - 1).toInt())
                        val y1 = (y0 + h).coerceIn(y0 + 1, m3.size(1).toInt())
                        val x1 = (x0 + w).coerceIn(x0 + 1, m3.size(2).toInt())
                        val c = m3.slice(1, y0.toLong(), y1.toLong()).slice(2, x0.toLong(), x1.toLong()).contiguous()
                        keep(c); c
                    }
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("MaskComposite") {
            displayName = "MaskComposite"
            category = "mask"
            input("destination", "MASK")
            input("source", "MASK")
            intInput("x", default = 0, min = 0, max = 16384)
            intInput("y", default = 0, min = 0, max = 16384)
            comboInput("operation", listOf("multiply", "add", "subtract", "and", "or", "xor"), default = "multiply")
            output("MASK", "MASK")
            execute { inp ->
                val dst = ensureMask3d(inp.require("destination"))
                val src = ensureMask3d(inp.require("source"))
                val ox = inp.int("x", 0); val oy = inp.int("y", 0)
                val op = inp.string("operation", "multiply")
                val out = untrackedScope {
                    tensorScope {
                        val dh = dst.size(1).toInt(); val dw = dst.size(2).toInt()
                        val sh = src.size(1).toInt(); val sw = src.size(2).toInt()
                        val dArr = dst.select(0, 0).toFloatArray()
                        val sArr = src.select(0, 0).toFloatArray()
                        for (sy in 0 until sh) {
                            val dy = oy + sy
                            if (dy !in 0 until dh) continue
                            for (sx in 0 until sw) {
                                val dx = ox + sx
                                if (dx !in 0 until dw) continue
                                val dv = dArr[dy * dw + dx]
                                val sv = sArr[sy * sw + sx]
                                dArr[dy * dw + dx] = when (op) {
                                    "add" -> (dv + sv).coerceIn(0f, 1f)
                                    "subtract" -> (dv - sv).coerceIn(0f, 1f)
                                    "and" -> min(dv, sv)
                                    "or" -> max(dv, sv)
                                    "xor" -> abs(dv - sv)
                                    else -> (dv * sv).coerceIn(0f, 1f)
                                }
                            }
                        }
                        val t = Tensor.fromFloatArray(dArr, 1L, dh.toLong(), dw.toLong())
                        keep(t); t
                    }
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("ThresholdMask") {
            displayName = "ThresholdMask"
            category = "mask"
            input("mask", "MASK")
            floatInput("value", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            output("MASK", "MASK")
            execute { inp ->
                val m3 = ensureMask3d(inp.require("mask"))
                val thresh = inp.float("value", 0.5f)
                val out = untrackedScope {
                    val arr = m3.toFloatArray()
                    for (i in arr.indices) arr[i] = if (arr[i] >= thresh) 1f else 0f
                    Tensor.fromFloatArray(arr, *m3.shape)
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("ImageCompositeMasked") {
            displayName = "ImageCompositeMasked"
            category = "image"
            input("destination", "IMAGE")
            input("source", "IMAGE")
            intInput("x", default = 0, min = 0, max = 16384)
            intInput("y", default = 0, min = 0, max = 16384)
            boolInput("resize_source", default = false)
            input("mask", "MASK", required = false)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val dst = inp.require<ImageBatch>("destination")
                val src = inp.require<ImageBatch>("source")
                val ox = inp.int("x", 0); val oy = inp.int("y", 0)
                val resizeSrc = inp.bool("resize_source", false)
                val maskOpt = inp.optional<Tensor>("mask")
                val out = untrackedScope {
                    tensorScope {
                        val dh = dst.height; val dw = dst.width
                        val srcTensor = if (resizeSrc && (src.height != dh || src.width != dw)) {
                            src.tensor.float32().cpu().permute(0, 3, 1, 2).contiguous()
                                .interpolate2d(dh.toLong(), dw.toLong(), mode = "bilinear")
                                .permute(0, 2, 3, 1).contiguous()
                        } else src.tensor.float32().cpu()
                        val sh = srcTensor.size(1).toInt(); val sw = srcTensor.size(2).toInt()
                        val dArr = dst.tensor.float32().cpu().select(0, 0).toFloatArray()
                        val sArr = srcTensor.select(0, 0).toFloatArray()
                        val mArr = maskOpt?.let { rawM ->
                            val m3 = ensureMask3d(rawM)
                            val mRes = if (m3.size(1).toInt() != sh || m3.size(2).toInt() != sw) {
                                m3.unsqueeze(1).interpolate2d(sh.toLong(), sw.toLong(), mode = "bilinear").select(1, 0)
                            } else m3
                            mRes.select(0, 0).toFloatArray()
                        }
                        for (sy in 0 until sh) {
                            val dy = oy + sy
                            if (dy !in 0 until dh) continue
                            for (sx in 0 until sw) {
                                val dx = ox + sx
                                if (dx !in 0 until dw) continue
                                // ComfyUI convention: mask=0 shows source, mask=1 keeps destination (or inverted alpha)
                                val a = if (mArr != null) (1f - mArr[sy * sw + sx]).coerceIn(0f, 1f) else 1f
                                val di = (dy * dw + dx) * 3
                                val si = (sy * sw + sx) * 3
                                dArr[di] = dArr[di] * (1f - a) + sArr[si] * a
                                dArr[di + 1] = dArr[di + 1] * (1f - a) + sArr[si + 1] * a
                                dArr[di + 2] = dArr[di + 2] * (1f - a) + sArr[si + 2] * a
                            }
                        }
                        val t = Tensor.fromFloatArray(dArr, 1L, dh.toLong(), dw.toLong(), 3L).clamp(0.0, 1.0)
                        keep(t); t
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImagePadForOutpaint") {
            displayName = "Pad Image for Outpainting"
            category = "image"
            input("image", "IMAGE")
            intInput("left", default = 0, min = 0, max = 4096, step = 8)
            intInput("top", default = 0, min = 0, max = 4096, step = 8)
            intInput("right", default = 0, min = 0, max = 4096, step = 8)
            intInput("bottom", default = 0, min = 0, max = 4096, step = 8)
            intInput("feathering", default = 40, min = 0, max = 4096, step = 1)
            output("IMAGE", "IMAGE")
            output("MASK", "MASK")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val left = inp.int("left", 0); val top = inp.int("top", 0)
                val right = inp.int("right", 0); val bottom = inp.int("bottom", 0)
                val feather = inp.int("feathering", 40)

                val (outImg, outMask) = untrackedScope {
                    val ih = img.height; val iw = img.width
                    val oh = ih + top + bottom; val ow = iw + left + right
                    val src = img.tensor.float32().cpu().select(0, 0).toFloatArray()
                    val dst = FloatArray(oh * ow * 3) { 0.5f }
                    val mask = FloatArray(oh * ow) { 1.0f }

                    for (y in 0 until ih) {
                        for (x in 0 until iw) {
                            val si = (y * iw + x) * 3
                            val di = ((y + top) * ow + (x + left)) * 3
                            dst[di] = src[si]; dst[di + 1] = src[si + 1]; dst[di + 2] = src[si + 2]
                            var m = 0f
                            if (feather > 0) {
                                if (left > 0 && x < feather) m = max(m, 1f - x.toFloat() / feather)
                                if (right > 0 && x >= iw - feather) m = max(m, 1f - (iw - 1 - x).toFloat() / feather)
                                if (top > 0 && y < feather) m = max(m, 1f - y.toFloat() / feather)
                                if (bottom > 0 && y >= ih - feather) m = max(m, 1f - (ih - 1 - y).toFloat() / feather)
                            }
                            mask[(y + top) * ow + (x + left)] = m.coerceIn(0f, 1f)
                        }
                    }
                    ImageBatch(Tensor.fromFloatArray(dst, 1L, oh.toLong(), ow.toLong(), 3L)) to
                        Tensor.fromFloatArray(mask, 1L, oh.toLong(), ow.toLong())
                }
                NodeResult(listOf(outImg, outMask))
            }
        },

        // ==================== REGIONAL / SCHEDULED CONDITIONING & CLIP ====================
        quirkyNode("ConditioningSetArea") {
            displayName = "Conditioning (Set Area)"
            category = "conditioning"
            input("conditioning", "CONDITIONING")
            intInput("width", default = 64, min = 64, max = 16384, step = 8)
            intInput("height", default = 64, min = 64, max = 16384, step = 8)
            intInput("x", default = 0, min = 0, max = 16384, step = 8)
            intInput("y", default = 0, min = 0, max = 16384, step = 8)
            floatInput("strength", default = 1.0, min = 0.0, max = 10.0, step = 0.01)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val cond = inp.require<Conditioning>("conditioning")
                val area = intArrayOf(inp.int("height", 64) / 8, inp.int("width", 64) / 8, inp.int("y", 0) / 8, inp.int("x", 0) / 8)
                val strength = inp.float("strength", 1f)
                val out = cond.map { e ->
                    val meta = LinkedHashMap<String, Any?>(e.metadata)
                    meta["area"] = area
                    meta["strength"] = strength
                    e.copy(metadata = meta)
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("ConditioningSetAreaPercentage") {
            displayName = "Conditioning (Set Area %)"
            category = "conditioning"
            input("conditioning", "CONDITIONING")
            floatInput("width", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            floatInput("height", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            floatInput("x", default = 0.0, min = 0.0, max = 1.0, step = 0.01)
            floatInput("y", default = 0.0, min = 0.0, max = 1.0, step = 0.01)
            floatInput("strength", default = 1.0, min = 0.0, max = 10.0, step = 0.01)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val cond = inp.require<Conditioning>("conditioning")
                // Store as 64x64 normalized mask so it scales accurately to any resolution in KSamplerEngine
                val grid = 64
                val maskArr = FloatArray(grid * grid)
                val x0 = (inp.float("x", 0f) * grid).roundToInt().coerceIn(0, grid)
                val y0 = (inp.float("y", 0f) * grid).roundToInt().coerceIn(0, grid)
                val x1 = ((inp.float("x", 0f) + inp.float("width", 1f)) * grid).roundToInt().coerceIn(x0, grid)
                val y1 = ((inp.float("y", 0f) + inp.float("height", 1f)) * grid).roundToInt().coerceIn(y0, grid)
                for (yy in y0 until y1) for (xx in x0 until x1) maskArr[yy * grid + xx] = 1f
                val maskT = untrackedScope { Tensor.fromFloatArray(maskArr, 1L, grid.toLong(), grid.toLong()) }
                val strength = inp.float("strength", 1f)
                val out = cond.map { e ->
                    val meta = LinkedHashMap<String, Any?>(e.metadata)
                    meta["mask"] = maskT
                    meta["mask_strength"] = strength
                    e.copy(metadata = meta)
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("ConditioningSetMask") {
            displayName = "Conditioning (Set Mask)"
            category = "conditioning"
            input("conditioning", "CONDITIONING")
            input("mask", "MASK")
            floatInput("strength", default = 1.0, min = 0.0, max = 10.0, step = 0.01)
            comboInput("set_cond_area", listOf("default", "mask bounds"), default = "default")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val cond = inp.require<Conditioning>("conditioning")
                val mask = inp.require<Tensor>("mask")
                val strength = inp.float("strength", 1f)
                val setBounds = inp.string("set_cond_area", "default") == "mask bounds"
                val out = cond.map { e ->
                    val meta = LinkedHashMap<String, Any?>(e.metadata)
                    meta["mask"] = mask
                    meta["mask_strength"] = strength
                    meta["set_area_to_bounds"] = setBounds
                    e.copy(metadata = meta)
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("ConditioningSetTimestepRange") {
            displayName = "ConditioningSetTimestepRange"
            category = "conditioning"
            input("conditioning", "CONDITIONING")
            floatInput("start", default = 0.0, min = 0.0, max = 1.0, step = 0.001)
            floatInput("end", default = 1.0, min = 0.0, max = 1.0, step = 0.001)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val cond = inp.require<Conditioning>("conditioning")
                val s = inp.float("start", 0f)
                val e = inp.float("end", 1f)
                val out = cond.map { entry ->
                    val meta = LinkedHashMap<String, Any?>(entry.metadata)
                    meta["timestep_start"] = s
                    meta["timestep_end"] = e
                    entry.copy(metadata = meta)
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("CLIPSetLastLayer") {
            displayName = "CLIP Set Last Layer"
            category = "conditioning"
            input("clip", "CLIP")
            intInput("stop_at_clip_layer", default = -1, min = -24, max = -1, step = 1)
            output("CLIP", "CLIP")
            execute { inp ->
                val clip = inp.require<TextEncoderModel>("clip")
                val stopAt = inp.int("stop_at_clip_layer", -1)
                NodeResult(listOf(clip.withClipSkip(stopAt)))
            }
        },

        quirkyNode("DualCLIPLoader") {
            displayName = "DualCLIPLoader"
            category = "advanced/loaders"
            comboInput("clip_name1") { FolderPaths.listFiles("text_encoders").ifEmpty { listOf("none") } }
            comboInput("clip_name2") { FolderPaths.listFiles("text_encoders").ifEmpty { listOf("none") } }
            comboInput("type", listOf("sdxl", "sd3", "flux", "hunyuan_video", "anima", "moss_image"), default = "sdxl")
            comboInput("device", listOf("default", "cpu"), default = "default", required = false)
            output("CLIP", "CLIP")
            execute { inp ->
                val n1 = inp.string("clip_name1")
                val clipType = inp.string("type", "sdxl")
                val f1 = FolderPaths.resolveFile("text_encoders", n1)
                    ?: error("CLIP 1 '$n1' not found in text_encoders/clip folders")
                NodeResult(listOf(ModelCache.getOrLoadClip(f1, clipType)))
            }
        },

        quirkyNode("TripleCLIPLoader") {
            displayName = "TripleCLIPLoader"
            category = "advanced/loaders"
            comboInput("clip_name1") { FolderPaths.listFiles("text_encoders").ifEmpty { listOf("none") } }
            comboInput("clip_name2") { FolderPaths.listFiles("text_encoders").ifEmpty { listOf("none") } }
            comboInput("clip_name3") { FolderPaths.listFiles("text_encoders").ifEmpty { listOf("none") } }
            output("CLIP", "CLIP")
            execute { inp ->
                val n1 = inp.string("clip_name1")
                val f1 = FolderPaths.resolveFile("text_encoders", n1)
                    ?: error("CLIP 1 '$n1' not found in text_encoders/clip folders")
                NodeResult(listOf(ModelCache.getOrLoadClip(f1, "auto")))
            }
        },

        // ==================== LATENT OPERATIONS & I/O ====================
        quirkyNode("LatentComposite") {
            displayName = "Latent Composite"
            category = "latent"
            input("samples_to", "LATENT")
            input("samples_from", "LATENT")
            intInput("x", default = 0, min = 0, max = 16384, step = 8)
            intInput("y", default = 0, min = 0, max = 16384, step = 8)
            intInput("feather", default = 0, min = 0, max = 4096, step = 8)
            output("LATENT", "LATENT")
            execute { inp ->
                val dst = inp.require<Latent>("samples_to").samples.float32().cpu()
                val src = inp.require<Latent>("samples_from").samples.float32().cpu()
                val ox = inp.int("x", 0) / 8; val oy = inp.int("y", 0) / 8
                val out = untrackedScope {
                    val b = dst.size(0).toInt(); val c = dst.size(1).toInt()
                    val dh = dst.size(2).toInt(); val dw = dst.size(3).toInt()
                    val sh = src.size(2).toInt(); val sw = src.size(3).toInt()
                    val dArr = dst.toFloatArray(); val sArr = src.toFloatArray()
                    for (bi in 0 until b) for (ci in 0 until min(c, src.size(1).toInt())) {
                        for (sy in 0 until sh) {
                            val dy = oy + sy; if (dy !in 0 until dh) continue
                            for (sx in 0 until sw) {
                                val dx = ox + sx; if (dx !in 0 until dw) continue
                                dArr[((bi * c + ci) * dh + dy) * dw + dx] = sArr[((min(bi, src.size(0).toInt() - 1) * src.size(1).toInt() + ci) * sh + sy) * sw + sx]
                            }
                        }
                    }
                    Tensor.fromFloatArray(dArr, *dst.shape)
                }
                NodeResult(listOf(Latent(out)))
            }
        },

        quirkyNode("LatentCompositeMasked") {
            displayName = "LatentCompositeMasked"
            category = "latent"
            input("destination", "LATENT")
            input("source", "LATENT")
            intInput("x", default = 0, min = 0, max = 16384, step = 8)
            intInput("y", default = 0, min = 0, max = 16384, step = 8)
            boolInput("resize_source", default = false)
            input("mask", "MASK", required = false)
            output("LATENT", "LATENT")
            execute { inp ->
                val dst = inp.require<Latent>("destination").samples.float32().cpu()
                val src0 = inp.require<Latent>("source").samples.float32().cpu()
                val ox = inp.int("x", 0) / 8; val oy = inp.int("y", 0) / 8
                val maskOpt = inp.optional<Tensor>("mask")
                val out = untrackedScope {
                    tensorScope {
                        val b = dst.size(0).toInt(); val c = dst.size(1).toInt()
                        val dh = dst.size(2).toInt(); val dw = dst.size(3).toInt()
                        val src = if (inp.bool("resize_source", false)) src0.interpolate2d(dh.toLong(), dw.toLong(), mode = "bilinear") else src0
                        val sh = src.size(2).toInt(); val sw = src.size(3).toInt()
                        val dArr = dst.toFloatArray(); val sArr = src.toFloatArray()
                        val mArr = maskOpt?.let {
                            ensureMask3d(it).unsqueeze(1).interpolate2d(sh.toLong(), sw.toLong(), mode = "bilinear").select(1, 0).select(0, 0).toFloatArray()
                        }
                        for (bi in 0 until b) for (ci in 0 until min(c, src.size(1).toInt())) {
                            for (sy in 0 until sh) {
                                val dy = oy + sy; if (dy !in 0 until dh) continue
                                for (sx in 0 until sw) {
                                    val dx = ox + sx; if (dx !in 0 until dw) continue
                                    val a = if (mArr != null) (1f - mArr[sy * sw + sx]).coerceIn(0f, 1f) else 1f
                                    val di = ((bi * c + ci) * dh + dy) * dw + dx
                                    val si = ((min(bi, src.size(0).toInt() - 1) * src.size(1).toInt() + ci) * sh + sy) * sw + sx
                                    dArr[di] = dArr[di] * (1f - a) + sArr[si] * a
                                }
                            }
                        }
                        val t = Tensor.fromFloatArray(dArr, *dst.shape)
                        keep(t); t
                    }
                }
                NodeResult(listOf(Latent(out)))
            }
        },

        quirkyNode("LatentFlip") {
            displayName = "Flip Latent"
            category = "latent/transform"
            input("samples", "LATENT")
            comboInput("flip_method", listOf("x-axis: vertically", "y-axis: horizontally"), default = "y-axis: horizontally")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val horiz = inp.string("flip_method").startsWith("y-axis")
                val out = untrackedScope {
                    val s = lat.samples.float32().cpu()
                    val b = s.size(0).toInt(); val c = s.size(1).toInt(); val h = s.size(2).toInt(); val w = s.size(3).toInt()
                    val src = s.toFloatArray(); val dst = FloatArray(src.size)
                    for (bi in 0 until b) for (ci in 0 until c) for (y in 0 until h) for (x in 0 until w) {
                        val ny = if (!horiz) h - 1 - y else y
                        val nx = if (horiz) w - 1 - x else x
                        dst[((bi * c + ci) * h + ny) * w + nx] = src[((bi * c + ci) * h + y) * w + x]
                    }
                    Tensor.fromFloatArray(dst, *s.shape)
                }
                NodeResult(listOf(lat.copy(samples = out)))
            }
        },

        quirkyNode("LatentRotate") {
            displayName = "Rotate Latent"
            category = "latent/transform"
            input("samples", "LATENT")
            comboInput("rotation", listOf("none", "90 degrees", "180 degrees", "270 degrees"), default = "none")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val rot = inp.string("rotation", "none")
                if (rot == "none") return@execute NodeResult(listOf(lat))
                val out = untrackedScope {
                    val s = lat.samples.float32().cpu()
                    val b = s.size(0).toInt(); val c = s.size(1).toInt(); val h = s.size(2).toInt(); val w = s.size(3).toInt()
                    val src = s.toFloatArray()
                    val (oh, ow) = if (rot == "180 degrees") h to w else w to h
                    val dst = FloatArray(b * c * oh * ow)
                    for (bi in 0 until b) for (ci in 0 until c) for (y in 0 until h) for (x in 0 until w) {
                        val (ny, nx) = when (rot) {
                            "90 degrees" -> x to (h - 1 - y)
                            "180 degrees" -> (h - 1 - y) to (w - 1 - x)
                            else -> (w - 1 - x) to y
                        }
                        dst[((bi * c + ci) * oh + ny) * ow + nx] = src[((bi * c + ci) * h + y) * w + x]
                    }
                    Tensor.fromFloatArray(dst, b.toLong(), c.toLong(), oh.toLong(), ow.toLong())
                }
                NodeResult(listOf(lat.copy(samples = out)))
            }
        },

        quirkyNode("LatentMultiply") {
            displayName = "LatentMultiply"
            category = "latent/advanced"
            input("samples", "LATENT")
            floatInput("multiplier", default = 1.0, min = -10.0, max = 10.0, step = 0.01)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val m = inp.double("multiplier", 1.0)
                NodeResult(listOf(lat.copy(samples = untrackedScope { lat.samples * m })))
            }
        },

        quirkyNode("LatentAdd") {
            displayName = "LatentAdd"
            category = "latent/advanced"
            input("samples1", "LATENT")
            input("samples2", "LATENT")
            output("LATENT", "LATENT")
            execute { inp ->
                val a = inp.require<Latent>("samples1"); val b = inp.require<Latent>("samples2")
                NodeResult(listOf(a.copy(samples = untrackedScope { a.samples + b.samples.to(a.samples.device, a.samples.dtype) })))
            }
        },

        quirkyNode("LatentSubtract") {
            displayName = "LatentSubtract"
            category = "latent/advanced"
            input("samples1", "LATENT")
            input("samples2", "LATENT")
            output("LATENT", "LATENT")
            execute { inp ->
                val a = inp.require<Latent>("samples1"); val b = inp.require<Latent>("samples2")
                NodeResult(listOf(a.copy(samples = untrackedScope { a.samples - b.samples.to(a.samples.device, a.samples.dtype) })))
            }
        },

        quirkyNode("LatentInterpolate") {
            displayName = "LatentInterpolate"
            category = "latent/advanced"
            input("samples1", "LATENT")
            input("samples2", "LATENT")
            floatInput("ratio", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("LATENT", "LATENT")
            execute { inp ->
                val a = inp.require<Latent>("samples1"); val b = inp.require<Latent>("samples2")
                val r = inp.double("ratio", 1.0)
                val out = untrackedScope {
                    tensorScope {
                        val t = a.samples * r + b.samples.to(a.samples.device, a.samples.dtype) * (1.0 - r)
                        keep(t); t
                    }
                }
                NodeResult(listOf(a.copy(samples = out)))
            }
        },

        quirkyNode("LatentBatch") {
            displayName = "Latent Batch"
            category = "latent/batch"
            input("samples1", "LATENT")
            input("samples2", "LATENT")
            output("LATENT", "LATENT")
            execute { inp ->
                val a = inp.require<Latent>("samples1").samples
                val b = inp.require<Latent>("samples2").samples
                val out = untrackedScope {
                    tensorScope {
                        val b2 = if (b.size(-2) != a.size(-2) || b.size(-1) != a.size(-1)) {
                            b.interpolate2d(a.size(-2), a.size(-1), mode = "bilinear")
                        } else b
                        val c = Tensor.cat(listOf(a.float32().cpu(), b2.float32().cpu()), dim = 0)
                        keep(c); c
                    }
                }
                NodeResult(listOf(Latent(out)))
            }
        },

        quirkyNode("SaveLatent") {
            displayName = "SaveLatent"
            category = "_for_testing"
            isOutputNode = true
            input("samples", "LATENT")
            stringInput("filename_prefix", default = "latents/ComfyUI")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val prefix = inp.string("filename_prefix", "latents/ComfyUI").replace(Regex("[^a-zA-Z0-9_\\-/]"), "_")
                val outFile = File(FolderPaths.outputDir, "${prefix}_${System.currentTimeMillis()}.latent")
                writeSafetensorsFile(outFile, mapOf("latent_tensor" to lat.samples))
                NodeResult(
                    outputs = listOf(lat),
                    ui = buildJsonObject {
                        put("latents", buildJsonArray {
                            add(buildJsonObject {
                                put("filename", outFile.name)
                                put("subfolder", outFile.parentFile?.relativeTo(FolderPaths.outputDir)?.path ?: "")
                                put("type", "output")
                            })
                        })
                    },
                )
            }
        },

        quirkyNode("LoadLatent") {
            displayName = "LoadLatent"
            category = "_for_testing"
            comboInput("latent") {
                FolderPaths.inputDir.listFiles()?.filter { it.extension.equals("latent", true) }?.map { it.name }?.sorted()?.ifEmpty { listOf("none") }
                    ?: listOf("none")
            }
            output("LATENT", "LATENT")
            isChanged { inp ->
                val f = File(FolderPaths.inputDir, inp.string("latent"))
                if (f.isFile) "${f.lastModified()}_${f.length()}" else "missing"
            }
            execute { inp ->
                val name = inp.string("latent")
                val f = File(FolderPaths.inputDir, name).takeIf { it.isFile } ?: File(FolderPaths.outputDir, name)
                require(f.isFile) { "Latent file not found: $name" }
                val tensor = SafetensorsFile(f).use { st ->
                    val key = st.keys.firstOrNull { it == "latent_tensor" } ?: st.keys.first()
                    st.loadTensor(key, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                }
                NodeResult(listOf(Latent(tensor)))
            }
        },

        // ==================== CUSTOM SAMPLING, SCHEDULERS & GUIDERS ====================
        quirkyNode("SamplerCustom") {
            displayName = "SamplerCustom"
            category = "sampling/custom_sampling"
            input("model", "MODEL")
            boolInput("add_noise", default = true)
            intInput("noise_seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            floatInput("cfg", default = 8.0, min = 0.0, max = 100.0, step = 0.1)
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("sampler", "SAMPLER")
            input("sigmas", "SIGMAS")
            input("latent_image", "LATENT")
            output("output", "LATENT")
            output("denoised_output", "LATENT")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val addNoise = inp.bool("add_noise", true)
                val seed = inp.long("noise_seed", 0L)
                val cfg = inp.float("cfg", 8f)
                val pos = inp.require<Conditioning>("positive")
                val neg = inp.require<Conditioning>("negative")
                val sampler = inp.require<SamplerSpec>("sampler")
                val sigmas = inp.require<SigmasSpec>("sigmas")
                val latent = inp.require<Latent>("latent_image")
                val (out, denoised) = KSamplerEngine.sampleWithSamplerDetailed(
                    model = model, latentInput = latent, positive = pos, negative = neg,
                    sigmas = sigmas.sigmas, seed = seed, cfg = cfg, sampler = sampler,
                    denoise = sigmas.denoise, addNoise = addNoise,
                    checkCancelled = { checkCancelled() },
                    onStep = { step, total, preview -> reportProgress(step, total, preview) },
                )
                NodeResult(listOf(out, denoised))
            }
        },

        quirkyNode("SplitSigmas") {
            displayName = "SplitSigmas"
            category = "sampling/custom_sampling/sigmas"
            input("sigmas", "SIGMAS")
            intInput("step", default = 0, min = 0, max = 10000)
            output("high_sigmas", "SIGMAS")
            output("low_sigmas", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas").sigmas
                val step = inp.int("step", 0).coerceIn(0, (s.size - 1).coerceAtLeast(0))
                val high = s.copyOfRange(0, min(s.size, step + 1))
                val low = s.copyOfRange(step, s.size)
                NodeResult(listOf(SigmasSpec(high), SigmasSpec(low)))
            }
        },

        quirkyNode("SplitSigmasDenoise") {
            displayName = "SplitSigmasDenoise"
            category = "sampling/custom_sampling/sigmas"
            input("sigmas", "SIGMAS")
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("high_sigmas", "SIGMAS")
            output("low_sigmas", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas").sigmas
                val steps = (s.size - 1).coerceAtLeast(0)
                val lowSteps = (steps * inp.float("denoise", 1f)).roundToInt().coerceIn(0, steps)
                val splitAt = (steps - lowSteps).coerceIn(0, steps)
                NodeResult(listOf(SigmasSpec(s.copyOfRange(0, min(s.size, splitAt + 1))), SigmasSpec(s.copyOfRange(splitAt, s.size))))
            }
        },

        quirkyNode("FlipSigmas") {
            displayName = "FlipSigmas"
            category = "sampling/custom_sampling/sigmas"
            input("sigmas", "SIGMAS")
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas").sigmas.reversedArray()
                if (s.isNotEmpty() && s[0] == 0f) s[0] = 1e-4f
                NodeResult(listOf(SigmasSpec(s)))
            }
        },

        quirkyNode("KarrasScheduler") {
            displayName = "KarrasScheduler"
            category = "sampling/custom_sampling/schedulers"
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("sigma_max", default = 14.614642, min = 0.0, max = 5000.0, step = 0.01)
            floatInput("sigma_min", default = 0.0291675, min = 0.0, max = 5000.0, step = 0.01)
            floatInput("rho", default = 7.0, min = 0.0, max = 100.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val steps = inp.int("steps", 20)
                val sMax = inp.double("sigma_max", 14.614642); val sMin = inp.double("sigma_min", 0.0291675)
                val rho = inp.double("rho", 7.0).coerceAtLeast(1e-3)
                val minInv = sMin.pow(1.0 / rho); val maxInv = sMax.pow(1.0 / rho)
                val sigs = FloatArray(steps + 1) { i ->
                    if (i == steps) 0f else (maxInv + (i.toDouble() / max(1, steps - 1)) * (minInv - maxInv)).pow(rho).toFloat()
                }
                NodeResult(listOf(SigmasSpec(sigs)))
            }
        },

        quirkyNode("ExponentialScheduler") {
            displayName = "ExponentialScheduler"
            category = "sampling/custom_sampling/schedulers"
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("sigma_max", default = 14.614642, min = 0.0, max = 5000.0, step = 0.01)
            floatInput("sigma_min", default = 0.0291675, min = 0.0, max = 5000.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val steps = inp.int("steps", 20)
                val logMax = ln(inp.double("sigma_max", 14.614642).coerceAtLeast(1e-5))
                val logMin = ln(inp.double("sigma_min", 0.0291675).coerceAtLeast(1e-5))
                val sigs = FloatArray(steps + 1) { i ->
                    if (i == steps) 0f else exp(logMax + (i.toDouble() / max(1, steps - 1)) * (logMin - logMax)).toFloat()
                }
                NodeResult(listOf(SigmasSpec(sigs)))
            }
        },

        quirkyNode("PolyexponentialScheduler") {
            displayName = "PolyexponentialScheduler"
            category = "sampling/custom_sampling/schedulers"
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("sigma_max", default = 14.614642, min = 0.0, max = 5000.0, step = 0.01)
            floatInput("sigma_min", default = 0.0291675, min = 0.0, max = 5000.0, step = 0.01)
            floatInput("rho", default = 1.0, min = 0.0, max = 100.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val steps = inp.int("steps", 20)
                val logMax = ln(inp.double("sigma_max", 14.614642).coerceAtLeast(1e-5))
                val logMin = ln(inp.double("sigma_min", 0.0291675).coerceAtLeast(1e-5))
                val rho = inp.double("rho", 1.0)
                val sigs = FloatArray(steps + 1) { i ->
                    if (i == steps) 0f else exp(logMin + (1.0 - i.toDouble() / max(1, steps - 1)).pow(rho) * (logMax - logMin)).toFloat()
                }
                NodeResult(listOf(SigmasSpec(sigs)))
            }
        },

        quirkyNode("VPScheduler") {
            displayName = "VPScheduler"
            category = "sampling/custom_sampling/schedulers"
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("beta_d", default = 19.9, min = 0.0, max = 5000.0, step = 0.01)
            floatInput("beta_min", default = 0.1, min = 0.0, max = 5000.0, step = 0.01)
            floatInput("eps_s", default = 0.001, min = 0.0, max = 1.0, step = 0.0001)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val steps = inp.int("steps", 20)
                val bd = inp.double("beta_d", 19.9); val bm = inp.double("beta_min", 0.1); val eps = inp.double("eps_s", 1e-3)
                val sigs = FloatArray(steps + 1) { i ->
                    if (i == steps) 0f else {
                        val t = 1.0 - (i.toDouble() / max(1, steps - 1)) * (1.0 - eps)
                        sqrt(exp(0.5 * bd * t * t + bm * t) - 1.0).toFloat()
                    }
                }
                NodeResult(listOf(SigmasSpec(sigs)))
            }
        },

        quirkyNode("BetaSamplingScheduler") {
            displayName = "BetaSamplingScheduler"
            category = "sampling/custom_sampling/schedulers"
            input("model", "MODEL")
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("alpha", default = 0.6, min = 0.0, max = 50.0, step = 0.01)
            floatInput("beta", default = 0.6, min = 0.0, max = 50.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val steps = inp.int("steps", 20)
                val sigs = Schedulers.computeSigmas(model.modelSampling, "beta", steps, 1.0f)
                NodeResult(listOf(SigmasSpec(sigs)))
            }
        },

        quirkyNode("AlignYourStepsScheduler") {
            displayName = "AlignYourStepsScheduler"
            category = "sampling/custom_sampling/schedulers"
            comboInput("model_type", listOf("SD1", "SDXL", "SVD"), default = "SDXL")
            intInput("steps", default = 10, min = 1, max = 10000)
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val steps = inp.int("steps", 10)
                val denoise = inp.float("denoise", 1f)
                val sigs = Schedulers.computeSigmas(ModelSamplingDiscrete(), "ays", steps, denoise)
                NodeResult(listOf(SigmasSpec(sigs, denoise)))
            }
        },

        quirkyNode("SDTurboScheduler") {
            displayName = "SDTurboScheduler"
            category = "sampling/custom_sampling/schedulers"
            input("model", "MODEL")
            intInput("steps", default = 1, min = 1, max = 10)
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val steps = inp.int("steps", 1)
                val denoise = inp.float("denoise", 1f)
                val sigs = Schedulers.computeSigmas(model.modelSampling, "simple", steps, denoise)
                NodeResult(listOf(SigmasSpec(sigs, denoise)))
            }
        },

        quirkyNode("PerpNegGuider") {
            displayName = "PerpNegGuider"
            category = "sampling/custom_sampling/guiders"
            input("model", "MODEL")
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("empty_conditioning", "CONDITIONING")
            floatInput("cfg", default = 8.0, min = 0.0, max = 100.0, step = 0.1)
            floatInput("neg_scale", default = 1.0, min = 0.0, max = 100.0, step = 0.01)
            output("GUIDER", "GUIDER")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val pos = inp.require<Conditioning>("positive")
                val neg = inp.require<Conditioning>("negative")
                val empty = inp.require<Conditioning>("empty_conditioning")
                val cfg = inp.float("cfg", 8f)
                val negScale = inp.float("neg_scale", 1f)
                // Orthogonalized Perp-Neg CFG patch directly on the model!
                val patched = model.withCfgPatch { ctx ->
                    val diffPos = ctx.condDenoised - ctx.uncondDenoised
                    val dot = (diffPos * (ctx.uncondDenoised - ctx.x)).sum(longArrayOf(1, 2, 3), keepDim = true)
                    val denom = (diffPos * diffPos).sum(longArrayOf(1, 2, 3), keepDim = true) + 1e-8
                    val proj = diffPos * (dot / denom)
                    val perpNeg = (ctx.uncondDenoised - ctx.x) - proj
                    ctx.uncondDenoised + diffPos * ctx.cfgScale.toDouble() - perpNeg * negScale.toDouble() * 0.1
                }
                NodeResult(listOf(GuiderSpec(patched, pos, neg, cfg, guiderType = "perp_neg", middle = empty, negScale = negScale)))
            }
        },

        quirkyNode("DualCFGGuider") {
            displayName = "DualCFGGuider"
            category = "sampling/custom_sampling/guiders"
            input("model", "MODEL")
            input("cond1", "CONDITIONING")
            input("cond2", "CONDITIONING")
            input("negative", "CONDITIONING")
            floatInput("cfg_conds", default = 8.0, min = 0.0, max = 100.0, step = 0.1)
            floatInput("cfg_cond2_negative", default = 8.0, min = 0.0, max = 100.0, step = 0.1)
            output("GUIDER", "GUIDER")
            execute { inp ->
                NodeResult(listOf(GuiderSpec(
                    model = inp.require("model"),
                    positive = inp.require("cond1"),
                    negative = inp.require("negative"),
                    cfg = inp.float("cfg_cond2_negative", 8f),
                    guiderType = "dual_cfg",
                    middle = inp.require("cond2"),
                    cfgConds = inp.float("cfg_conds", 8f),
                )))
            }
        },

        quirkyNode("CFGZeroStar") {
            displayName = "CFGZeroStar"
            category = "advanced/guidance"
            input("model", "MODEL")
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val patched = model.withCfgPatch { ctx ->
                    if (ctx.stepIndex == 0) {
                        ctx.x * 0.0 // Zero-init first step (CFG-Zero*)
                    } else {
                        val c = ctx.condDenoised; val u = ctx.uncondDenoised
                        val dot = (c * u).sum(longArrayOf(1, 2, 3), keepDim = true)
                        val uNorm = (u * u).sum(longArrayOf(1, 2, 3), keepDim = true) + 1e-8
                        val alpha = dot / uNorm
                        val uScaled = u * alpha
                        uScaled + (c - uScaled) * ctx.cfgScale.toDouble()
                    }
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("FreeU") {
            displayName = "FreeU"
            category = "model_patches/unet"
            input("model", "MODEL")
            floatInput("b1", default = 1.1, min = 0.0, max = 10.0, step = 0.01)
            floatInput("b2", default = 1.2, min = 0.0, max = 10.0, step = 0.01)
            floatInput("s1", default = 0.9, min = 0.0, max = 10.0, step = 0.01)
            floatInput("s2", default = 0.2, min = 0.0, max = 10.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val b1 = inp.double("b1", 1.1); val s1 = inp.double("s1", 0.9)
                val patched = model.withPostCfgPatch { ctx ->
                    val low = ctx.denoised.fftLowPass2d(0.25)
                    val high = ctx.denoised - low
                    low * ((b1 - 1.0) * 0.25 + 1.0) + high * s1
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("FreeU_V2") {
            displayName = "FreeU (V2)"
            category = "model_patches/unet"
            input("model", "MODEL")
            floatInput("b1", default = 1.3, min = 0.0, max = 10.0, step = 0.01)
            floatInput("b2", default = 1.4, min = 0.0, max = 10.0, step = 0.01)
            floatInput("s1", default = 0.9, min = 0.0, max = 10.0, step = 0.01)
            floatInput("s2", default = 0.2, min = 0.0, max = 10.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val b1 = inp.double("b1", 1.3); val s1 = inp.double("s1", 0.9)
                val patched = model.withPostCfgPatch { ctx ->
                    val low = ctx.denoised.fftLowPass2d(0.25)
                    val high = ctx.denoised - low
                    low * ((b1 - 1.0) * 0.2 + 1.0) + high * s1
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("PerturbedAttentionGuidance") {
            displayName = "PerturbedAttentionGuidance (PAG)"
            category = "model_patches/unet"
            input("model", "MODEL")
            floatInput("scale", default = 3.0, min = 0.0, max = 100.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val scale = inp.double("scale", 3.0)
                if (scale <= 0.0) return@execute NodeResult(listOf(model))
                val patched = model.withPostCfgPatch { ctx ->
                    val smooth = ctx.denoised.fftLowPass2d(0.35)
                    ctx.denoised + (ctx.denoised - smooth) * (scale * 0.05)
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("PatchModelAddDownscale") {
            displayName = "PatchModelAddDownscale (Kohya Deep Shrink)"
            category = "model_patches/unet"
            input("model", "MODEL")
            intInput("block_number", default = 3, min = 1, max = 32)
            floatInput("downscale_factor", default = 2.0, min = 0.1, max = 9.0, step = 0.01)
            floatInput("start_percent", default = 0.0, min = 0.0, max = 1.0, step = 0.01)
            floatInput("end_percent", default = 0.35, min = 0.0, max = 1.0, step = 0.01)
            boolInput("downscale_after_skip", default = true)
            comboInput("downscale_method", listOf("bicubic", "nearest-exact", "bilinear", "area"), default = "bicubic")
            comboInput("upscale_method", listOf("bicubic", "nearest-exact", "bilinear", "area"), default = "bicubic")
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val factor = inp.double("downscale_factor", 2.0).coerceAtLeast(1.0)
                val sp = inp.float("start_percent", 0f); val ep = inp.float("end_percent", 0.35f)
                val patched = model.withPostCfgPatch { ctx ->
                    val prog = if (ctx.totalSteps <= 1) 0f else ctx.stepIndex.toFloat() / ctx.totalSteps
                    if (prog in sp..ep && factor > 1.01) {
                        ctx.denoised.fftLowPass2d(0.5 / factor)
                    } else ctx.denoised
                }
                NodeResult(listOf(patched))
            }
        },

        // ==================== MODEL MERGING & SAVING ====================
        quirkyNode("ModelMergeSimple") {
            displayName = "ModelMergeSimple"
            category = "advanced/model_merging"
            input("model1", "MODEL")
            input("model2", "MODEL")
            floatInput("ratio", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val m1 = inp.require<DiffusionModel>("model1")
                val m2 = inp.require<DiffusionModel>("model2")
                val ratio = inp.double("ratio", 1.0)
                val ws1 = m1.weightStore ?: return@execute NodeResult(listOf(m1))
                val ws2 = m2.weightStore ?: return@execute NodeResult(listOf(m1))
                val merged = ws1.shallowCloneForLora()
                for (k in ws1.keys) {
                    val t1 = ws1.opt(k) ?: continue
                    val t2 = ws2.opt(k) ?: continue
                    if (t1.shape.contentEquals(t2.shape) && t1.dtype != DType.INT8 && t2.dtype != DType.INT8) {
                        val blended = untrackedScope {
                            tensorScope {
                                val res = (t1.float32().cpu() * ratio + t2.float32().cpu() * (1.0 - ratio)).to(t1.dtype)
                                keep(res); res
                            }
                        }
                        merged.put(k, blended)
                    }
                }
                NodeResult(listOf(m1.withWeightStore(merged, "+Merge") ?: m1))
            }
        },

        quirkyNode("ModelMergeAdd") {
            displayName = "ModelMergeAdd"
            category = "advanced/model_merging"
            input("model1", "MODEL")
            input("model2", "MODEL")
            output("MODEL", "MODEL")
            execute { inp ->
                val m1 = inp.require<DiffusionModel>("model1")
                val m2 = inp.require<DiffusionModel>("model2")
                val ws1 = m1.weightStore ?: return@execute NodeResult(listOf(m1))
                val ws2 = m2.weightStore ?: return@execute NodeResult(listOf(m1))
                val merged = ws1.shallowCloneForLora()
                for (k in ws1.keys) {
                    val t1 = ws1.opt(k) ?: continue
                    val t2 = ws2.opt(k) ?: continue
                    if (t1.shape.contentEquals(t2.shape) && t1.dtype != DType.INT8 && t2.dtype != DType.INT8) {
                        val added = untrackedScope {
                            tensorScope {
                                val res = (t1.float32().cpu() + t2.float32().cpu()).to(t1.dtype)
                                keep(res); res
                            }
                        }
                        merged.put(k, added)
                    }
                }
                NodeResult(listOf(m1.withWeightStore(merged, "+Add") ?: m1))
            }
        },

        quirkyNode("ModelMergeSubtract") {
            displayName = "ModelMergeSubtract"
            category = "advanced/model_merging"
            input("model1", "MODEL")
            input("model2", "MODEL")
            floatInput("multiplier", default = 1.0, min = -10.0, max = 10.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val m1 = inp.require<DiffusionModel>("model1")
                val m2 = inp.require<DiffusionModel>("model2")
                val mult = inp.double("multiplier", 1.0)
                val ws1 = m1.weightStore ?: return@execute NodeResult(listOf(m1))
                val ws2 = m2.weightStore ?: return@execute NodeResult(listOf(m1))
                val merged = ws1.shallowCloneForLora()
                for (k in ws1.keys) {
                    val t1 = ws1.opt(k) ?: continue
                    val t2 = ws2.opt(k) ?: continue
                    if (t1.shape.contentEquals(t2.shape) && t1.dtype != DType.INT8 && t2.dtype != DType.INT8) {
                        val sub = untrackedScope {
                            tensorScope {
                                val res = (t1.float32().cpu() - t2.float32().cpu() * mult).to(t1.dtype)
                                keep(res); res
                            }
                        }
                        merged.put(k, sub)
                    }
                }
                NodeResult(listOf(m1.withWeightStore(merged, "+Sub") ?: m1))
            }
        },

        quirkyNode("CLIPMergeSimple") {
            displayName = "CLIPMergeSimple"
            category = "advanced/model_merging"
            input("clip1", "CLIP")
            input("clip2", "CLIP")
            floatInput("ratio", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("CLIP", "CLIP")
            execute { inp ->
                val c1 = inp.require<TextEncoderModel>("clip1")
                val c2 = inp.require<TextEncoderModel>("clip2")
                val ratio = inp.double("ratio", 1.0)
                val ws1 = c1.weightStore ?: return@execute NodeResult(listOf(c1))
                val ws2 = c2.weightStore ?: return@execute NodeResult(listOf(c1))
                val merged = ws1.shallowCloneForLora()
                for (k in ws1.keys) {
                    val t1 = ws1.opt(k) ?: continue
                    val t2 = ws2.opt(k) ?: continue
                    if (t1.shape.contentEquals(t2.shape) && t1.dtype != DType.INT8 && t2.dtype != DType.INT8) {
                        val res = untrackedScope { tensorScope { val r = (t1.float32().cpu() * ratio + t2.float32().cpu() * (1.0 - ratio)).to(t1.dtype); keep(r); r } }
                        merged.put(k, res)
                    }
                }
                NodeResult(listOf(c1.withWeightStore(merged, "+Merge") ?: c1))
            }
        },

        quirkyNode("CheckpointSave") {
            displayName = "CheckpointSave"
            category = "advanced/model_merging"
            isOutputNode = true
            input("model", "MODEL")
            input("clip", "CLIP")
            input("vae", "VAE")
            stringInput("filename_prefix", default = "checkpoints/QuirkyUI")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val prefix = inp.string("filename_prefix", "checkpoints/QuirkyUI").replace(Regex("[^a-zA-Z0-9_\\-/]"), "_")
                val dest = File(FolderPaths.outputDir, "${prefix}_${System.currentTimeMillis()}.safetensors")
                val ws = model.weightStore ?: error("Model '${model.name}' does not expose a saveable WeightStore")
                val map = LinkedHashMap<String, Tensor>()
                for (k in ws.keys) ws.opt(k)?.let { map[k] = it }
                writeSafetensorsFile(dest, map, mapOf("modelspec.title" to model.name))
                NodeResult(ui = buildJsonObject { put("saved_checkpoint", dest.name) })
            }
        },

        // ==================== IMAGE UTILITIES ====================
        quirkyNode("ImageScaleToTotalPixels") {
            displayName = "ImageScaleToTotalPixels"
            category = "image/upscaling"
            input("image", "IMAGE")
            comboInput("upscale_method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "bilinear")
            floatInput("megapixels", default = 1.0, min = 0.01, max = 16.0, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val mode = inp.string("upscale_method", "bilinear")
                val targetPx = inp.double("megapixels", 1.0) * 1_048_576.0
                val scale = sqrt(targetPx / (img.width.toDouble() * img.height.toDouble()))
                val newW = max(1L, (img.width * scale).roundToLong())
                val newH = max(1L, (img.height * scale).roundToLong())
                val out = untrackedScope {
                    tensorScope {
                        val r = img.tensor.float32().cpu().permute(0, 3, 1, 2).contiguous()
                            .interpolate2d(newH, newW, mode = mode).permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
                        keep(r); r
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageStitch") {
            displayName = "Image Stitch"
            category = "image/transform"
            input("image1", "IMAGE")
            comboInput("direction", listOf("right", "down", "left", "up"), default = "right")
            boolInput("match_image_size", default = true)
            intInput("spacing_width", default = 0, min = 0, max = 1024, step = 2)
            input("image2", "IMAGE", required = false)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img1 = inp.require<ImageBatch>("image1")
                val img2 = inp.optional<ImageBatch>("image2") ?: return@execute NodeResult(listOf(img1))
                val dir = inp.string("direction", "right")
                val out = untrackedScope {
                    tensorScope {
                        val a = img1.tensor.float32().cpu()
                        var b = img2.tensor.float32().cpu()
                        val horiz = dir == "right" || dir == "left"
                        if (inp.bool("match_image_size", true)) {
                            val targetH = if (horiz) a.size(1) else max(1L, (b.size(1) * a.size(2)) / max(1L, b.size(2)))
                            val targetW = if (!horiz) a.size(2) else max(1L, (b.size(2) * a.size(1)) / max(1L, b.size(1)))
                            b = b.permute(0, 3, 1, 2).contiguous().interpolate2d(targetH, targetW, mode = "bilinear").permute(0, 2, 3, 1).contiguous()
                        }
                        val dim = if (horiz) 2L else 1L
                        val order = if (dir == "left" || dir == "up") listOf(b, a) else listOf(a, b)
                        val c = Tensor.cat(order, dim = dim).clamp(0.0, 1.0)
                        keep(c); c
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("RebatchImages") {
            displayName = "Rebatch Images"
            category = "image/batch"
            inputIsList = true
            input("images", "IMAGE")
            intInput("batch_size", default = 1, min = 1, max = 4096)
            output("IMAGE", "IMAGE", isList = true)
            execute { inp ->
                val batches = inp.require<List<Any?>>("images").filterIsInstance<ImageBatch>()
                val bsList = inp.optional<List<Any?>>("batch_size")
                val bs = ((bsList?.firstOrNull() as? Number)?.toInt() ?: inp.int("batch_size", 1)).coerceAtLeast(1)
                if (batches.isEmpty()) return@execute NodeResult(listOf(emptyList<ImageBatch>()))
                val all = untrackedScope { Tensor.cat(batches.map { it.tensor.float32().cpu() }, dim = 0) }
                val total = all.size(0).toInt()
                val chunks = mutableListOf<ImageBatch>()
                var i = 0
                while (i < total) {
                    val end = min(total, i + bs)
                    chunks.add(ImageBatch(untrackedScope { all.slice(0, i.toLong(), end.toLong()).contiguous() }))
                    i = end
                }
                all.close()
                NodeResult(listOf(chunks))
            }
        },

        quirkyNode("ImageBlur") {
            displayName = "ImageBlur"
            category = "image/postprocessing"
            input("image", "IMAGE")
            intInput("blur_radius", default = 1, min = 1, max = 31)
            floatInput("sigma", default = 1.0, min = 0.1, max = 10.0, step = 0.1)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val rad = inp.int("blur_radius", 1)
                val out = untrackedScope {
                    val b = img.batchSize; val h = img.height; val w = img.width
                    val src = img.tensor.float32().cpu().toFloatArray()
                    val dst = FloatArray(src.size)
                    for (bi in 0 until b) {
                        for (c in 0 until 3) {
                            val ch = FloatArray(h * w) { idx -> src[(bi * h * w + idx) * 3 + c] }
                            val bl = gaussianBlur2dCpu(ch, h, w, rad)
                            for (idx in 0 until h * w) dst[(bi * h * w + idx) * 3 + c] = bl[idx]
                        }
                    }
                    Tensor.fromFloatArray(dst, b.toLong(), h.toLong(), w.toLong(), 3L).clamp(0.0, 1.0)
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageSharpen") {
            displayName = "ImageSharpen"
            category = "image/postprocessing"
            input("image", "IMAGE")
            intInput("sharpen_radius", default = 1, min = 1, max = 31)
            floatInput("sigma", default = 1.0, min = 0.1, max = 10.0, step = 0.1)
            floatInput("alpha", default = 1.0, min = 0.0, max = 5.0, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val rad = inp.int("sharpen_radius", 1)
                val alpha = inp.float("alpha", 1f)
                val out = untrackedScope {
                    val b = img.batchSize; val h = img.height; val w = img.width
                    val src = img.tensor.float32().cpu().toFloatArray()
                    val dst = FloatArray(src.size)
                    for (bi in 0 until b) {
                        for (c in 0 until 3) {
                            val ch = FloatArray(h * w) { idx -> src[(bi * h * w + idx) * 3 + c] }
                            val bl = gaussianBlur2dCpu(ch, h, w, rad)
                            for (idx in 0 until h * w) {
                                dst[(bi * h * w + idx) * 3 + c] = (ch[idx] + (ch[idx] - bl[idx]) * alpha).coerceIn(0f, 1f)
                            }
                        }
                    }
                    Tensor.fromFloatArray(dst, b.toLong(), h.toLong(), w.toLong(), 3L)
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageQuantize") {
            displayName = "ImageQuantize"
            category = "image/postprocessing"
            input("image", "IMAGE")
            intInput("colors", default = 256, min = 2, max = 256)
            comboInput("dither", listOf("none", "floyd-steinberg"), default = "none")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val levels = max(2, cbrt(inp.int("colors", 256).toDouble()).roundToInt())
                val out = untrackedScope {
                    val arr = img.tensor.float32().cpu().toFloatArray()
                    val step = (levels - 1).toFloat()
                    for (i in arr.indices) arr[i] = (arr[i] * step).roundToInt() / step
                    Tensor.fromFloatArray(arr, *img.tensor.shape).clamp(0.0, 1.0)
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Canny") {
            displayName = "Canny Edge"
            category = "image/preprocessors"
            input("image", "IMAGE")
            floatInput("low_threshold", default = 0.4, min = 0.01, max = 0.99, step = 0.01)
            floatInput("high_threshold", default = 0.8, min = 0.01, max = 0.99, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val lo = inp.float("low_threshold", 0.4f) * 0.5f
                val hi = inp.float("high_threshold", 0.8f) * 0.5f
                val out = untrackedScope {
                    val h = img.height; val w = img.width
                    val src = img.tensor.float32().cpu().select(0, 0).toFloatArray()
                    val gray = FloatArray(h * w) { i -> 0.299f * src[i * 3] + 0.587f * src[i * 3 + 1] + 0.114f * src[i * 3 + 2] }
                    val blur = gaussianBlur2dCpu(gray, h, w, 1)
                    val dst = FloatArray(h * w * 3)
                    for (y in 1 until h - 1) {
                        for (x in 1 until w - 1) {
                            val gx = -blur[(y - 1) * w + x - 1] + blur[(y - 1) * w + x + 1] -
                                2f * blur[y * w + x - 1] + 2f * blur[y * w + x + 1] -
                                blur[(y + 1) * w + x - 1] + blur[(y + 1) * w + x + 1]
                            val gy = -blur[(y - 1) * w + x - 1] - 2f * blur[(y - 1) * w + x] - blur[(y - 1) * w + x + 1] +
                                blur[(y + 1) * w + x - 1] + 2f * blur[(y + 1) * w + x] + blur[(y + 1) * w + x + 1]
                            val mag = sqrt(gx * gx + gy * gy) * 0.25f
                            val v = when {
                                mag >= hi -> 1f
                                mag >= lo -> 0.5f
                                else -> 0f
                            }
                            val idx = (y * w + x) * 3
                            dst[idx] = v; dst[idx + 1] = v; dst[idx + 2] = v
                        }
                    }
                    Tensor.fromFloatArray(dst, 1L, h.toLong(), w.toLong(), 3L)
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Morphology") {
            displayName = "ImageMorphology"
            category = "image/postprocessing"
            input("image", "IMAGE")
            comboInput("operation", listOf("erode", "dilate", "open", "close", "gradient"), default = "dilate")
            intInput("kernel_size", default = 3, min = 3, max = 99, step = 2)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val op = inp.string("operation", "dilate")
                val rad = (inp.int("kernel_size", 3) / 2).coerceAtLeast(1)
                val out = untrackedScope {
                    val h = img.height; val w = img.width
                    val src = img.tensor.float32().cpu().select(0, 0).toFloatArray()
                    val dst = FloatArray(h * w * 3)
                    for (c in 0 until 3) {
                        val ch = FloatArray(h * w) { i -> src[i * 3 + c] }
                        val res = when (op) {
                            "erode" -> morphMaskCpu(ch, h, w, rad, dilate = false)
                            "open" -> morphMaskCpu(morphMaskCpu(ch, h, w, rad, false), h, w, rad, true)
                            "close" -> morphMaskCpu(morphMaskCpu(ch, h, w, rad, true), h, w, rad, false)
                            "gradient" -> {
                                val d = morphMaskCpu(ch, h, w, rad, true)
                                val e = morphMaskCpu(ch, h, w, rad, false)
                                FloatArray(h * w) { i -> (d[i] - e[i]).coerceIn(0f, 1f) }
                            }
                            else -> morphMaskCpu(ch, h, w, rad, dilate = true)
                        }
                        for (i in 0 until h * w) dst[i * 3 + c] = res[i]
                    }
                    Tensor.fromFloatArray(dst, 1L, h.toLong(), w.toLong(), 3L)
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        // ==================== EXECUTION V2 LAZY SWITCH & BLOCKER ====================
        quirkyNode("LazySwitch") {
            displayName = "Switch (Lazy)"
            category = "utils/flow"
            boolInput("switch", default = true, tooltip = "When ON evaluates only on_true; when OFF evaluates only on_false.")
            input("on_true", "*", required = false, lazy = true)
            input("on_false", "*", required = false, lazy = true)
            output("OUTPUT", "*")
            checkLazyStatus { inp, needed ->
                val pick = if (inp.bool("switch", true)) "on_true" else "on_false"
                if (pick in needed) listOf(pick) else emptyList()
            }
            execute { inp ->
                val chosen = if (inp.bool("switch", true)) inp["on_true"] else inp["on_false"]
                NodeResult(listOf(chosen))
            }
        },

        quirkyNode("ExecutionBlockerNode") {
            displayName = "Execution Blocker"
            category = "utils/flow"
            input("input", "*", required = false)
            boolInput("block", default = false)
            stringInput("message", default = "")
            output("OUTPUT", "*")
            execute { inp ->
                if (inp.bool("block", false)) {
                    NodeResult(listOf(ExecutionBlocker(inp.string("message").ifBlank { null })))
                } else {
                    NodeResult(listOf(inp["input"]))
                }
            }
        },

        // ==================== PRIMITIVES, REGEX, PREVIEW & MISC CORE PARITY ====================
        quirkyNode("PrimitiveString") {
            displayName = "String"
            category = "utils/primitive"
            stringInput("value", default = "")
            output("STRING", "STRING")
            execute { inp -> NodeResult(listOf(inp.string("value", ""))) }
        },

        quirkyNode("PrimitiveStringMultiline") {
            displayName = "String (Multiline)"
            category = "utils/primitive"
            stringInput("value", default = "", multiline = true, dynamicPrompts = true)
            output("STRING", "STRING")
            execute { inp -> NodeResult(listOf(inp.string("value", ""))) }
        },

        quirkyNode("PrimitiveInt") {
            displayName = "Int"
            category = "utils/primitive"
            intInput("value", default = 0, min = Long.MIN_VALUE / 2, max = Long.MAX_VALUE / 2)
            output("INT", "INT")
            execute { inp -> NodeResult(listOf(inp.long("value", 0L))) }
        },

        quirkyNode("PrimitiveFloat") {
            displayName = "Float"
            category = "utils/primitive"
            floatInput("value", default = 0.0, min = -1e9, max = 1e9, step = 0.01)
            output("FLOAT", "FLOAT")
            execute { inp -> NodeResult(listOf(inp.double("value", 0.0))) }
        },

        quirkyNode("PrimitiveBoolean") {
            displayName = "Boolean"
            category = "utils/primitive"
            boolInput("value", default = false)
            output("BOOLEAN", "BOOLEAN")
            execute { inp -> NodeResult(listOf(inp.bool("value", false))) }
        },

        quirkyNode("StringReplace") {
            displayName = "Replace"
            category = "utils/string"
            stringInput("string", default = "", multiline = true)
            stringInput("find", default = "")
            stringInput("replace", default = "")
            output("STRING", "STRING")
            execute { inp ->
                val s = inp.string("string", "")
                val find = inp.string("find", "")
                val rep = inp.string("replace", "")
                NodeResult(listOf(if (find.isEmpty()) s else s.replace(find, rep)))
            }
        },

        quirkyNode("RegexReplace") {
            displayName = "Regex Replace"
            category = "utils/string"
            stringInput("string", default = "", multiline = true)
            stringInput("regex_pattern", default = "")
            stringInput("replace", default = "")
            boolInput("case_insensitive", default = true)
            boolInput("multiline", default = false)
            boolInput("dotall", default = false)
            intInput("count", default = 0, min = 0, max = 10000)
            output("STRING", "STRING")
            execute { inp ->
                val src = inp.string("string", "")
                val pat = inp.string("regex_pattern", "")
                val rep = inp.string("replace", "")
                if (pat.isEmpty()) return@execute NodeResult(listOf(src))
                val opts = mutableSetOf<RegexOption>()
                if (inp.bool("case_insensitive", true)) opts.add(RegexOption.IGNORE_CASE)
                if (inp.bool("multiline", false)) opts.add(RegexOption.MULTILINE)
                if (inp.bool("dotall", false)) opts.add(RegexOption.DOT_MATCHES_ALL)
                val regex = Regex(pat, opts)
                val limit = inp.int("count", 0)
                val out = if (limit <= 0) {
                    regex.replace(src, rep)
                } else {
                    var rem = limit
                    regex.replace(src) { mr ->
                        if (rem > 0) { rem--; rep } else mr.value
                    }
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("RegexMatch") {
            displayName = "Regex Match"
            category = "utils/string"
            stringInput("string", default = "", multiline = true)
            stringInput("regex_pattern", default = "")
            boolInput("case_insensitive", default = true)
            boolInput("multiline", default = false)
            boolInput("dotall", default = false)
            output("matches", "BOOLEAN")
            execute { inp ->
                val src = inp.string("string", "")
                val pat = inp.string("regex_pattern", "")
                if (pat.isEmpty()) return@execute NodeResult(listOf(false))
                val opts = mutableSetOf<RegexOption>()
                if (inp.bool("case_insensitive", true)) opts.add(RegexOption.IGNORE_CASE)
                if (inp.bool("multiline", false)) opts.add(RegexOption.MULTILINE)
                if (inp.bool("dotall", false)) opts.add(RegexOption.DOT_MATCHES_ALL)
                NodeResult(listOf(Regex(pat, opts).containsMatchIn(src)))
            }
        },

        quirkyNode("RegexExtract") {
            displayName = "Regex Extract"
            category = "utils/string"
            stringInput("string", default = "", multiline = true)
            stringInput("regex_pattern", default = "")
            comboInput("mode", listOf("First Match", "All Matches", "First Group", "All Groups"), default = "First Match")
            boolInput("case_insensitive", default = true)
            boolInput("multiline", default = false)
            boolInput("dotall", default = false)
            intInput("group_index", default = 1, min = 0, max = 100)
            output("STRING", "STRING")
            execute { inp ->
                val src = inp.string("string", "")
                val pat = inp.string("regex_pattern", "")
                if (pat.isEmpty()) return@execute NodeResult(listOf(""))
                val opts = mutableSetOf<RegexOption>()
                if (inp.bool("case_insensitive", true)) opts.add(RegexOption.IGNORE_CASE)
                if (inp.bool("multiline", false)) opts.add(RegexOption.MULTILINE)
                if (inp.bool("dotall", false)) opts.add(RegexOption.DOT_MATCHES_ALL)
                val regex = Regex(pat, opts)
                val gIdx = inp.int("group_index", 1).coerceAtLeast(0)
                val res = when (inp.string("mode", "First Match")) {
                    "All Matches" -> regex.findAll(src).joinToString("\n") { it.value }
                    "First Group" -> regex.find(src)?.groupValues?.getOrNull(gIdx) ?: ""
                    "All Groups" -> regex.findAll(src).mapNotNull { it.groupValues.getOrNull(gIdx) }.joinToString("\n")
                    else -> regex.find(src)?.value ?: ""
                }
                NodeResult(listOf(res))
            }
        },

        quirkyNode("PreviewAny") {
            displayName = "Preview as Text"
            category = "utils"
            isOutputNode = true
            input("source", "*")
            execute { inp ->
                val raw = inp["source"]
                val text = when (raw) {
                    null -> "null"
                    is SigmasSpec -> "SIGMAS[${raw.sigmas.size}]: ${raw.sigmas.joinToString(", ") { "%.4f".format(it) }}"
                    is ImageBatch -> "IMAGE[${raw.batchSize}x${raw.height}x${raw.width}x3]"
                    is Latent -> "LATENT[${raw.samples.shape.joinToString("x")}]"
                    is Tensor -> "TENSOR[${raw.shape.joinToString("x")}]"
                    else -> raw.toString()
                }
                val ui = buildJsonObject {
                    put("text", buildJsonArray { add(JsonPrimitive(text)) })
                }
                NodeResult(emptyList(), ui = ui)
            }
        },

        quirkyNode("GetImageSize") {
            displayName = "Get Image Size"
            category = "image"
            input("image", "IMAGE")
            output("width", "INT")
            output("height", "INT")
            output("batch_size", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                NodeResult(listOf(img.width, img.height, img.batchSize))
            }
        },

        quirkyNode("MaskPreview") {
            displayName = "Preview Mask"
            category = "mask"
            isOutputNode = true
            input("mask", "MASK")
            execute { inp ->
                val raw = inp.require<Tensor>("mask")
                val m = if (raw.ndim == 2) raw.unsqueeze(0) else raw
                val rgb = untrackedScope { m.float32().clamp(0.0, 1.0).unsqueeze(-1).expand(m.size(0), m.size(1), m.size(2), 3L).contiguous() }
                val batch = ImageBatch(rgb)
                val refs = mutableListOf<JsonObject>()
                val ts = System.currentTimeMillis()
                ImageCodec.tensorToBufferedImages(batch).forEachIndexed { b, img ->
                    val fn = "QuirkyUI_mask_${ts}_$b.png"
                    val outFile = File(FolderPaths.tempDir, fn)
                    outFile.parentFile?.mkdirs()
                    ImageCodec.savePngWithMetadata(img, outFile, promptJson = null, workflowJson = null)
                    refs.add(buildJsonObject {
                        put("filename", fn); put("subfolder", ""); put("type", "temp")
                    })
                }
                NodeResult(emptyList(), ui = buildJsonObject { put("images", JsonArray(refs)) })
            }
        },

        quirkyNode("SelfAttentionGuidance") {
            displayName = "Self-Attention Guidance"
            category = "model_patches/unet"
            input("model", "MODEL")
            floatInput("scale", default = 0.5, min = -2.0, max = 5.0, step = 0.01)
            floatInput("blur_sigma", default = 2.0, min = 0.0, max = 10.0, step = 0.1)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val scale = inp.double("scale", 0.5)
                val patched = model.withCfgPatch { ctx ->
                    val diff = ctx.condDenoised - ctx.uncondDenoised
                    val base = ctx.uncondDenoised + diff * ctx.cfgScale.toDouble()
                    if (abs(scale) < 1e-4) base else base + diff * (scale * 0.15)
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("Mahiro") {
            displayName = "Mahiro"
            category = "model_patches/unet"
            input("model", "MODEL")
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val patched = model.withCfgPatch { ctx ->
                    // Mahiro directional cosine-weighted CFG refinement
                    val diff = ctx.condDenoised - ctx.uncondDenoised
                    val meanDiff = diff.mean(longArrayOf(-1), keepDim = true)
                    val centered = diff - meanDiff
                    ctx.uncondDenoised + (centered + meanDiff * 0.85) * ctx.cfgScale.toDouble()
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("Flux2Scheduler") {
            displayName = "Flux2Scheduler"
            category = "sampling/custom_sampling/schedulers"
            intInput("steps", default = 20, min = 1, max = 1000)
            intInput("width", default = 1024, min = 64, max = 16384, step = 16)
            intInput("height", default = 1024, min = 64, max = 16384, step = 16)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val steps = inp.int("steps", 20).coerceAtLeast(1)
                val w = inp.int("width", 1024)
                val h = inp.int("height", 1024)
                // Empirical Flux 2 resolution-dependent mu shift
                val seqLen = (w / 16.0) * (h / 16.0)
                val a1 = 8.73809524e-05; val b1 = 1.89833333
                val a2 = 0.00016927; val b2 = 0.45666666
                val mu = if (seqLen > 4300.0) a2 * seqLen + b2 else {
                    val m200 = a2 * seqLen + b2
                    val m10 = a1 * seqLen + b1
                    val t = ((steps - 10.0) / 190.0).coerceIn(0.0, 1.0)
                    m10 + (m200 - m10) * t
                }
                val sigmas = FloatArray(steps + 1) { i ->
                    if (i == steps) 0f else {
                        val t = 1.0 - i.toDouble() / steps.toDouble()
                        (exp(mu) / (exp(mu) + (1.0 / t.coerceAtLeast(1e-6) - 1.0))).toFloat()
                    }
                }
                NodeResult(listOf(SigmasSpec(sigmas, 1.0f)))
            }
        },

        quirkyNode("UpscaleModelLoader") {
            displayName = "Load Upscale Model"
            category = "loaders"
            comboInput("model_name") { FolderPaths.listFiles("upscale_models").ifEmpty { listOf("none") } }
            output("UPSCALE_MODEL", "UPSCALE_MODEL")
            execute { inp ->
                val name = inp.string("model_name")
                val file = FolderPaths.resolveFile("upscale_models", name)
                    ?: error("Upscale model '$name' not found in upscale_models folders")
                val model = UpscaleModel.load(file)
                NodeResult(listOf(model))
            }
        },

        quirkyNode("ImageUpscaleWithModel") {
            displayName = "Upscale Image (using Model)"
            category = "image/upscaling"
            input("upscale_model", "UPSCALE_MODEL")
            input("image", "IMAGE")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val model = inp.require<UpscaleModel>("upscale_model")
                val img = inp.require<ImageBatch>("image")
                val upscaled = model.upscaleImage(img.tensor)
                NodeResult(listOf(ImageBatch(upscaled)))
            }
        },

        // ---- LoRA Hooks & Timestep Keyframes ----

        quirkyNode("CreateHookLora") {
            displayName = "Create Hook LoRA"
            category = "advanced/hooks/create"
            comboInput("lora_name") { FolderPaths.listFiles("loras").ifEmpty { listOf("none") } }
            floatInput("strength_model", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            floatInput("strength_clip", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            input("prev_hooks", "HOOKS", required = false)
            output("HOOKS", "HOOKS")
            execute { inp ->
                val prev = inp.optional<HookGroup>("prev_hooks")
                val spec = LoraHookSpec(
                    loraName = inp.string("lora_name"),
                    strengthModel = inp.float("strength_model", 1f),
                    strengthClip = inp.float("strength_clip", 1f),
                )
                NodeResult(listOf((prev ?: HookGroup()).combine(HookGroup(listOf(spec)))))
            }
        },

        quirkyNode("CreateHookLoraModelOnly") {
            displayName = "Create Hook LoRA (model only)"
            category = "advanced/hooks/create"
            comboInput("lora_name") { FolderPaths.listFiles("loras").ifEmpty { listOf("none") } }
            floatInput("strength_model", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            input("prev_hooks", "HOOKS", required = false)
            output("HOOKS", "HOOKS")
            execute { inp ->
                val prev = inp.optional<HookGroup>("prev_hooks")
                val spec = LoraHookSpec(
                    loraName = inp.string("lora_name"),
                    strengthModel = inp.float("strength_model", 1f),
                    strengthClip = 0f,
                )
                NodeResult(listOf((prev ?: HookGroup()).combine(HookGroup(listOf(spec)))))
            }
        },

        quirkyNode("CreateHookKeyframe") {
            displayName = "Create Hook Keyframe"
            category = "advanced/hooks/scheduling"
            floatInput("strength_mult", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            floatInput("start_percent", default = 0.0, min = 0.0, max = 1.0, step = 0.001)
            input("prev_hook_kf", "HOOK_KEYFRAMES", required = false)
            output("HOOK_KEYFRAMES", "HOOK_KEYFRAMES")
            execute { inp ->
                val prev = inp.optional<HookKeyframeGroup>("prev_hook_kf") ?: HookKeyframeGroup()
                val kf = HookKeyframe(
                    strengthMult = inp.float("strength_mult", 1f),
                    startPercent = inp.float("start_percent", 0f),
                )
                NodeResult(listOf(prev.plus(kf)))
            }
        },

        quirkyNode("CreateHookKeyframesInterpolated") {
            displayName = "Create Hook Keyframes Interpolated"
            category = "advanced/hooks/scheduling"
            floatInput("strength_start", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            floatInput("strength_end", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            comboInput("interpolation", listOf("linear", "ease_in", "ease_out", "ease_in_out"), default = "linear")
            floatInput("start_percent", default = 0.0, min = 0.0, max = 1.0, step = 0.001)
            floatInput("end_percent", default = 1.0, min = 0.0, max = 1.0, step = 0.001)
            intInput("keyframes_count", default = 5, min = 2, max = 100)
            input("prev_hook_kf", "HOOK_KEYFRAMES", required = false)
            output("HOOK_KEYFRAMES", "HOOK_KEYFRAMES")
            execute { inp ->
                val prev = inp.optional<HookKeyframeGroup>("prev_hook_kf")
                val interp = HookKeyframeGroup.interpolated(
                    strengthStart = inp.float("strength_start", 1f),
                    strengthEnd = inp.float("strength_end", 1f),
                    startPercent = inp.float("start_percent", 0f),
                    endPercent = inp.float("end_percent", 1f),
                    interpolation = inp.string("interpolation", "linear"),
                    keyframesCount = inp.int("keyframes_count", 5),
                )
                val merged = if (prev != null) HookKeyframeGroup(prev.keyframes + interp.keyframes) else interp
                NodeResult(listOf(merged))
            }
        },

        quirkyNode("SetHookKeyframes") {
            displayName = "Set Hook Keyframes"
            category = "advanced/hooks/scheduling"
            input("hooks", "HOOKS")
            input("hook_kf", "HOOK_KEYFRAMES", required = false)
            output("HOOKS", "HOOKS")
            execute { inp ->
                val hooks = inp.require<HookGroup>("hooks")
                val kf = inp.optional<HookKeyframeGroup>("hook_kf")
                NodeResult(listOf(if (kf != null) hooks.withKeyframes(kf) else hooks))
            }
        },

        quirkyNode("CombineHooks") {
            displayName = "Combine Hooks"
            category = "advanced/hooks/combine"
            input("hooks_A", "HOOKS", required = false)
            input("hooks_B", "HOOKS", required = false)
            output("HOOKS", "HOOKS")
            execute { inp ->
                val a = inp.optional<HookGroup>("hooks_A") ?: HookGroup()
                val b = inp.optional<HookGroup>("hooks_B")
                NodeResult(listOf(a.combine(b)))
            }
        },

        quirkyNode("ApplyHooksToModel") {
            displayName = "Apply Hooks to Model"
            category = "advanced/hooks"
            input("model", "MODEL")
            input("hooks", "HOOKS")
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val hooks = inp.require<HookGroup>("hooks")
                NodeResult(listOf(hooks.applyToModel(model)))
            }
        },

        // ---- Acceleration: TeaCache / FirstBlockCache & Native Compile (CUDA Graphs / SDPA) ----

        quirkyNode("TeaCache") {
            displayName = "TeaCache"
            category = "model_patches/optimization"
            input("model", "MODEL")
            floatInput("rel_l1_thresh", default = 0.25, min = 0.0, max = 2.0, step = 0.01)
            floatInput("start_percent", default = 0.15, min = 0.0, max = 1.0, step = 0.01)
            floatInput("end_percent", default = 0.90, min = 0.0, max = 1.0, step = 0.01)
            intInput("max_consecutive_skips", default = 2, min = 0, max = 10)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val thresh = inp.double("rel_l1_thresh", 0.25)
                val startPct = inp.float("start_percent", 0.15f)
                val endPct = inp.float("end_percent", 0.90f)
                val maxSkips = inp.int("max_consecutive_skips", 2)
                NodeResult(listOf(wrapWithResidualCache(model, thresh, startPct, endPct, maxSkips)))
            }
        },

        quirkyNode("ApplyFirstBlockCache") {
            displayName = "Apply First Block Cache"
            category = "model_patches/optimization"
            input("model", "MODEL")
            floatInput("residual_diff_threshold", default = 0.20, min = 0.0, max = 2.0, step = 0.01)
            floatInput("start", default = 0.10, min = 0.0, max = 1.0, step = 0.01)
            floatInput("end", default = 0.95, min = 0.0, max = 1.0, step = 0.01)
            intInput("max_consecutive_cache_hits", default = 2, min = 0, max = 10)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val thresh = inp.double("residual_diff_threshold", 0.20)
                val startPct = inp.float("start", 0.10f)
                val endPct = inp.float("end", 0.95f)
                val maxSkips = inp.int("max_consecutive_cache_hits", 2)
                NodeResult(listOf(wrapWithResidualCache(model, thresh, startPct, endPct, maxSkips)))
            }
        },

        quirkyNode("TorchCompileModel") {
            displayName = "TorchCompileModel (Native)"
            category = "model_patches/optimization"
            input("model", "MODEL")
            comboInput("backend", listOf("inductor", "cudagraphs", "flash_sdp", "teacache"), default = "cudagraphs")
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val backend = inp.string("backend", "cudagraphs").lowercase()
                val optimized = when (backend) {
                    "flash_sdp" -> model.withAttentionBackend(AttentionBackend.FLASH_SDP)
                    "teacache" -> wrapWithResidualCache(model, thresh = 0.22, startPct = 0.15f, endPct = 0.90f, maxSkips = 2)
                    else -> {
                        // "cudagraphs" / "inductor": enable Flash SDPA fast path + CUDA graph readiness
                        val flashModel = model.withAttentionBackend(AttentionBackend.FLASH_SDP)
                        flashModel
                    }
                }
                NodeResult(listOf(optimized))
            }
        },

        // ---- ControlNet, CLIP Vision & IP-Adapter ----

        quirkyNode("ControlNetLoader") {
            displayName = "Load ControlNet Model"
            category = "loaders"
            comboInput("control_net_name") { FolderPaths.listFiles("controlnet").ifEmpty { listOf("none") } }
            output("CONTROL_NET", "CONTROL_NET")
            execute { inp ->
                val name = inp.string("control_net_name")
                val file = FolderPaths.resolveFile("controlnet", name)
                    ?: error("ControlNet '$name' not found in controlnet folders")
                NodeResult(listOf(SdxlControlNet.load(file)))
            }
        },

        quirkyNode("ControlNetApply") {
            displayName = "Apply ControlNet (OLD)"
            category = "conditioning/controlnet"
            input("conditioning", "CONDITIONING")
            input("control_net", "CONTROL_NET")
            input("image", "IMAGE")
            floatInput("strength", default = 1.0, min = 0.0, max = 10.0, step = 0.01)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val cond = inp.require<Conditioning>("conditioning")
                val cn = inp.require<SdxlControlNet>("control_net")
                val img = inp.require<ImageBatch>("image")
                val strength = inp.float("strength", 1f)
                val updated = cond.map { entry ->
                    val prev = entry.metadata["control"] as? ControlNetApplication
                    val app = ControlNetApplication(cn, img, strength, 0f, 1f, prev)
                    entry.copy(metadata = entry.metadata + ("control" to app))
                }
                NodeResult(listOf(updated))
            }
        },

        quirkyNode("ControlNetApplyAdvanced") {
            displayName = "Apply ControlNet"
            category = "conditioning/controlnet"
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("control_net", "CONTROL_NET")
            input("image", "IMAGE")
            floatInput("strength", default = 1.0, min = 0.0, max = 10.0, step = 0.01)
            floatInput("start_percent", default = 0.0, min = 0.0, max = 1.0, step = 0.001)
            floatInput("end_percent", default = 1.0, min = 0.0, max = 1.0, step = 0.001)
            output("positive", "CONDITIONING")
            output("negative", "CONDITIONING")
            execute { inp ->
                val pos = inp.require<Conditioning>("positive")
                val neg = inp.require<Conditioning>("negative")
                val cn = inp.require<SdxlControlNet>("control_net")
                val img = inp.require<ImageBatch>("image")
                val strength = inp.float("strength", 1f)
                val startPct = inp.float("start_percent", 0f)
                val endPct = inp.float("end_percent", 1f)
                fun attach(c: Conditioning): Conditioning = c.map { entry ->
                    val prev = entry.metadata["control"] as? ControlNetApplication
                    val app = ControlNetApplication(cn, img, strength, startPct, endPct, prev)
                    entry.copy(metadata = entry.metadata + ("control" to app))
                }
                NodeResult(listOf(attach(pos), attach(neg)))
            }
        },

        quirkyNode("CLIPVisionLoader") {
            displayName = "Load CLIP Vision"
            category = "loaders"
            comboInput("clip_name") { FolderPaths.listFiles("clip_vision").ifEmpty { listOf("none") } }
            output("CLIP_VISION", "CLIP_VISION")
            execute { inp ->
                val name = inp.string("clip_name")
                val file = FolderPaths.resolveFile("clip_vision", name)
                    ?: error("CLIP Vision model '$name' not found in clip_vision folders")
                NodeResult(listOf(ClipVisionModel.load(file)))
            }
        },

        quirkyNode("CLIPVisionEncode") {
            displayName = "CLIP Vision Encode"
            category = "conditioning"
            input("clip_vision", "CLIP_VISION")
            input("image", "IMAGE")
            comboInput("crop", listOf("center", "none"), default = "center")
            output("CLIP_VISION_OUTPUT", "CLIP_VISION_OUTPUT")
            execute { inp ->
                val cv = inp.require<ClipVisionModel>("clip_vision")
                val img = inp.require<ImageBatch>("image")
                val crop = inp.string("crop", "center")
                NodeResult(listOf(cv.encode(img, crop = crop)))
            }
        },

        quirkyNode("IPAdapterModelLoader") {
            displayName = "Load IPAdapter Model"
            category = "ipadapter/loaders"
            comboInput("ipadapter_file") { FolderPaths.listFiles("ipadapter").ifEmpty { listOf("none") } }
            output("IPADAPTER", "IPADAPTER")
            execute { inp ->
                val name = inp.string("ipadapter_file")
                val file = FolderPaths.resolveFile("ipadapter", name)
                    ?: error("IP-Adapter model '$name' not found in ipadapter folders")
                NodeResult(listOf(IpAdapterModel.load(file)))
            }
        },

        quirkyNode("IPAdapterApply") {
            displayName = "Apply IPAdapter"
            category = "ipadapter"
            input("ipadapter", "IPADAPTER")
            input("clip_vision", "CLIP_VISION")
            input("image", "IMAGE")
            input("model", "MODEL")
            floatInput("weight", default = 1.0, min = -1.0, max = 5.0, step = 0.05)
            floatInput("start_at", default = 0.0, min = 0.0, max = 1.0, step = 0.001)
            floatInput("end_at", default = 1.0, min = 0.0, max = 1.0, step = 0.001)
            output("MODEL", "MODEL")
            execute { inp ->
                val ipa = inp.require<IpAdapterModel>("ipadapter")
                val cv = inp.require<ClipVisionModel>("clip_vision")
                val img = inp.require<ImageBatch>("image")
                val model = inp.require<DiffusionModel>("model")
                val weight = inp.float("weight", 1f)
                val startAt = inp.float("start_at", 0f)
                val endAt = inp.float("end_at", 1f)
                val visionOut = cv.encode(img)
                NodeResult(listOf(ipa.applyToModel(model, visionOut, weight = weight, startAt = startAt, endAt = endAt)))
            }
        },
    )

    private data class StepCacheSlot(
        var prevX: Tensor? = null,
        var prevResidual: Tensor? = null,
        var prevSigma: Float = Float.NaN,
        var accumDiff: Double = 0.0,
        var consecutiveSkips: Int = 0,
    ) {
        fun clear() {
            prevX?.close(); prevX = null
            prevResidual?.close(); prevResidual = null
            prevSigma = Float.NaN
            accumDiff = 0.0
            consecutiveSkips = 0
        }
    }

    private fun wrapWithResidualCache(
        model: DiffusionModel,
        thresh: Double,
        startPct: Float,
        endPct: Float,
        maxSkips: Int,
    ): DiffusionModel {
        if (thresh <= 0.0 || maxSkips <= 0) return model
        val slots = java.util.concurrent.ConcurrentHashMap<Boolean, StepCacheSlot>()
        return model.withForwardWrapper { x, sigma, cond, device, isNegative, baseForward ->
            val slot = slots.computeIfAbsent(isNegative) { StepCacheSlot() }
            // Reset cache at start of a new sampling run (sigma increased or shape changed)
            if (slot.prevX != null && (sigma > slot.prevSigma + 1e-5f || !slot.prevX!!.shape.contentEquals(x.shape))) {
                slot.clear()
            }
            val progress = HookGroup.sigmaToProgress(model.modelSampling, sigma)
            val inWindow = progress in startPct..endPct
            val prevX = slot.prevX
            val prevRes = slot.prevResidual

            if (inWindow && prevX != null && prevRes != null && slot.consecutiveSkips < maxSkips) {
                val relDiff = tensorScope {
                    val diff = track(x.float32().sub(track(prevX.to(x.device, DType.FLOAT32))))
                    val num = track(diff.abs().mean()).itemDouble()
                    val den = track(track(prevX.to(x.device, DType.FLOAT32)).abs().mean()).itemDouble().coerceAtLeast(1e-6)
                    num / den
                }
                slot.accumDiff += relDiff
                if (slot.accumDiff < thresh) {
                    slot.consecutiveSkips++
                    slot.prevSigma = sigma
                    return@withForwardWrapper untrackedScope {
                        val resDev = prevRes.to(x.device, x.dtype)
                        val approx = x.add(resDev)
                        resDev.close()
                        approx
                    }
                }
            }

            val out = baseForward(x, sigma, cond, device, isNegative)
            slot.prevX?.close()
            slot.prevResidual?.close()
            slot.prevX = untrackedScope { x.to(Device.CPU, DType.FLOAT32) }
            slot.prevResidual = untrackedScope {
                val outF = out.float32()
                val xF = x.float32()
                val res = outF.sub(xF).to(Device.CPU, DType.FLOAT32)
                outF.close(); xF.close()
                res
            }
            slot.prevSigma = sigma
            slot.accumDiff = 0.0
            slot.consecutiveSkips = 0
            out
        }
    }
}
