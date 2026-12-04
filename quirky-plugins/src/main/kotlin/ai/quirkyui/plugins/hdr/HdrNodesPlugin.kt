package ai.quirkyui.plugins.hdr

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.awt.color.ColorSpace
import java.awt.image.BufferedImage
import java.awt.image.ComponentColorModel
import java.awt.image.DataBuffer
import java.awt.image.DataBufferUShort
import java.awt.image.Raster
import java.io.BufferedInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.imageio.ImageIO
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Exact Kotlin port of `ComfyUI-HDR` (`levzzz5154/ComfyUI-HDR`):
 * - `LoadHDRImage` (16-bit PNG, Radiance `.hdr` RGBE, standard PNG/JPG/WebP + optional gamma/tonemap)
 * - `HDRVAEEncode` / `HDRVAEDecode` (unclamped float32 via `VaeModel.decodeRaw`)
 * - `HDRSaveImage` (saves authentic 16-bit RGB PNG!) / `HDRPreviewImage`
 * - `TonemapImage` (`linear_to_srgb`, `srgb_to_linear`, `reinhard`, `aces`, `filmic`)
 * - `LinearToSRGB` / `SRGBToLinear`
 * - `SaveLatentToNpy` (authentic NumPy `.npy` v1.0 float32 binary writer!)
 */
class HdrNodesPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-HDR"

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("LoadHDRImage") {
            displayName = "Load HDR Image"
            category = "image/HDR"
            comboInput("image") {
                val exts = setOf("png", "hdr", "tif", "tiff", "jpg", "jpeg", "webp")
                FolderPaths.inputDir.listFiles()
                    ?.filter { it.isFile && it.extension.lowercase() in exts }
                    ?.map { it.name }?.sorted()
                    ?.ifEmpty { listOf("none") }
                    ?: listOf("none")
            }
            boolInput("tonemap", default = true)
            floatInput("gamma", default = 2.2, min = 1.0, max = 4.0, step = 0.1)
            boolInput("use_camera_wb", default = false)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val name = inp.string("image")
                val file = File(FolderPaths.inputDir, name).takeIf { it.isFile }
                    ?: File(name).takeIf { it.isFile }
                    ?: error("HDR image '$name' not found")
                val tonemap = inp.bool("tonemap", true)
                val gamma = inp.double("gamma", 2.2)

                val tensor = untrackedScope {
                    val raw = if (file.extension.lowercase() == "hdr") {
                        readRadianceHdr(file)
                    } else {
                        readHighBitDepthImage(file)
                    }
                    if (tonemap) {
                        tensorScope {
                            raw.clamp(min = 0.0).pow(1.0 / gamma).clamp(0.0, 1.0).detachFromScope()
                        }.also { raw.close() }
                    } else raw
                }
                NodeResult(listOf(ImageBatch(tensor)))
            }
        },

        quirkyNode("HDRVAEEncode") {
            displayName = "HDR VAE Encode"
            category = "latent/HDR"
            input("pixels", "IMAGE")
            input("vae", "VAE")
            comboInput("dtype", listOf("auto", "fp32"), default = "auto")
            output("LATENT", "LATENT")
            execute { inp ->
                val pixels = inp.require<ImageBatch>("pixels")
                val vae = inp.require<VaeModel>("vae")
                NodeResult(listOf(Latent(vae.encode(pixels))))
            }
        },

        quirkyNode("HDRVAEDecode") {
            displayName = "HDR VAE Decode"
            category = "latent/HDR"
            input("samples", "LATENT")
            input("vae", "VAE")
            comboInput("dtype", listOf("auto", "fp32"), default = "auto")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val samples = inp.require<Latent>("samples")
                val vae = inp.require<VaeModel>("vae")
                val raw = vae.decodeRaw(samples.samples)
                NodeResult(listOf(ImageBatch(raw)))
            }
        },

        quirkyNode("HDRSaveImage") {
            displayName = "HDR Save Image"
            category = "image/HDR"
            isOutputNode = true
            input("images", "IMAGE")
            stringInput("filename_prefix", default = "HDR/ComfyUI")
            boolInput("tonemap_for_viewing", default = false)
            floatInput("gamma", default = 2.2, min = 1.0, max = 4.0, step = 0.1)
            execute { inp ->
                val images = inp.require<ImageBatch>("images")
                val prefix = inp.string("filename_prefix", "HDR/ComfyUI")
                val tonemap = inp.bool("tonemap_for_viewing", false)
                val gamma = inp.double("gamma", 2.2)
                save16BitPngs(images, FolderPaths.outputDir, prefix, "output", tonemap, gamma)
            }
        },

        quirkyNode("HDRPreviewImage") {
            displayName = "HDR Preview Image"
            category = "image/HDR"
            isOutputNode = true
            input("images", "IMAGE")
            boolInput("tonemap_for_viewing", default = true)
            floatInput("gamma", default = 2.2, min = 1.0, max = 4.0, step = 0.1)
            execute { inp ->
                val images = inp.require<ImageBatch>("images")
                val tonemap = inp.bool("tonemap_for_viewing", true)
                val gamma = inp.double("gamma", 2.2)
                save16BitPngs(images, FolderPaths.tempDir, "hdr_preview", "temp", tonemap, gamma)
            }
        },

        quirkyNode("TonemapImage") {
            displayName = "Tonemap Image"
            category = "image/HDR"
            input("image", "IMAGE")
            comboInput("mode", listOf("linear_to_srgb", "srgb_to_linear", "reinhard", "aces", "filmic"), default = "linear_to_srgb")
            floatInput("gamma", default = 2.2, min = 1.0, max = 4.0, step = 0.1)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val mode = inp.string("mode", "linear_to_srgb")
                val gamma = inp.double("gamma", 2.2)
                val out = untrackedScope {
                    tensorScope {
                        val x = img.tensor.float32().clamp(min = 0.0)
                        val res = when (mode) {
                            "linear_to_srgb" -> x.pow(1.0 / gamma)
                            "srgb_to_linear" -> x.pow(gamma)
                            "reinhard" -> x / (x + 1.0)
                            "aces" -> (x * (x * 2.51 + 0.03)) / (x * (x * 2.43 + 0.59) + 0.14)
                            "filmic" -> {
                                val adj = (x - 0.004).clamp(min = 0.0)
                                (adj * (adj * 6.2 + 0.5)) / (adj * (adj * 6.2 + 1.7) + 0.06)
                            }
                            else -> x
                        }
                        res.clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("LinearToSRGB") {
            displayName = "Linear to sRGB"
            category = "image/HDR"
            input("image", "IMAGE")
            floatInput("gamma", default = 2.2, min = 1.0, max = 4.0, step = 0.1)
            output("image", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val gamma = inp.double("gamma", 2.2)
                val out = untrackedScope { img.tensor.float32().clamp(0.0, 1.0).pow(1.0 / gamma) }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("SRGBToLinear") {
            displayName = "sRGB to Linear"
            category = "image/HDR"
            input("image", "IMAGE")
            floatInput("gamma", default = 2.2, min = 1.0, max = 4.0, step = 0.1)
            output("image", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val gamma = inp.double("gamma", 2.2)
                val out = untrackedScope { img.tensor.float32().clamp(0.0, 1.0).pow(gamma) }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("SaveLatentToNpy") {
            displayName = "Save Latent to NPY"
            category = "latent/HDR"
            isOutputNode = true
            input("samples", "LATENT")
            stringInput("filename_prefix", default = "latent")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val prefix = inp.string("filename_prefix", "latent").ifBlank { "latent" }
                val outFile = nextFile(FolderPaths.outputDir, prefix, "npy")
                writeNpyFloat32(outFile, lat.samples)
                val rel = outFile.relativeTo(FolderPaths.outputDir)
                val ui = buildJsonObject {
                    put("files", buildJsonArray {
                        add(buildJsonObject {
                            put("filename", rel.name)
                            put("subfolder", rel.parent ?: "")
                            put("type", "output")
                        })
                    })
                }
                NodeResult(emptyList(), ui = ui)
            }
        },
    )

    companion object {
        private fun nextFile(baseDir: File, prefix: String, ext: String): File {
            val clean = prefix.replace('\\', '/').trimStart('/')
            val parent = if ('/' in clean) File(baseDir, clean.substringBeforeLast('/')) else baseDir
            val stem = clean.substringAfterLast('/').ifBlank { "QuirkyUI" }
            parent.mkdirs()
            var n = 1
            while (true) {
                val f = File(parent, "${stem}_${"%05d".format(n)}_.${ext}")
                if (!f.exists()) return f
                n++
            }
        }

        private fun save16BitPngs(
            images: ImageBatch,
            baseDir: File,
            prefix: String,
            type: String,
            tonemap: Boolean,
            gamma: Double,
        ): NodeResult {
            val arr = tensorScope {
                var t = images.tensor.float32().cpu()
                if (tonemap) t = t.clamp(min = 0.0).pow(1.0 / gamma)
                t.clamp(0.0, 1.0).contiguous().toFloatArray()
            }
            val b = images.batchSize; val h = images.height; val w = images.width; val c = images.channels
            val uiImages = buildJsonArray {
                for (bi in 0 until b) {
                    val shortData = ShortArray(w * h * 3)
                    val base = bi * h * w * c
                    var dst = 0
                    for (px in 0 until w * h) {
                        val s = base + px * c
                        val r = (arr[s].coerceIn(0f, 1f) * 65535f).roundToInt()
                        val g = (arr[s + if (c > 1) 1 else 0].coerceIn(0f, 1f) * 65535f).roundToInt()
                        val bl = (arr[s + if (c > 2) 2 else 0].coerceIn(0f, 1f) * 65535f).roundToInt()
                        shortData[dst++] = r.toShort()
                        shortData[dst++] = g.toShort()
                        shortData[dst++] = bl.toShort()
                    }
                    val cm = ComponentColorModel(
                        ColorSpace.getInstance(ColorSpace.CS_sRGB),
                        intArrayOf(16, 16, 16),
                        false,
                        false,
                        ComponentColorModel.OPAQUE,
                        DataBuffer.TYPE_USHORT,
                    )
                    val raster = Raster.createInterleavedRaster(
                        DataBufferUShort(shortData, shortData.size),
                        w, h, w * 3, 3, intArrayOf(0, 1, 2), null,
                    )
                    val bi16 = BufferedImage(cm, raster, false, null)
                    val outFile = nextFile(baseDir, prefix, "png")
                    ImageIO.write(bi16, "png", outFile)
                    val rel = outFile.relativeTo(baseDir)
                    add(buildJsonObject {
                        put("filename", rel.name)
                        put("subfolder", rel.parent ?: "")
                        put("type", type)
                    })
                }
            }
            return NodeResult(emptyList(), ui = buildJsonObject { put("images", uiImages) })
        }

        private fun readHighBitDepthImage(file: File): Tensor {
            val bi = ImageIO.read(file) ?: error("Unable to read image: ${file.absolutePath}")
            val w = bi.width; val h = bi.height
            val data = FloatArray(w * h * 3)
            val raster = bi.raster
            val is16Bit = raster.transferType == DataBuffer.TYPE_USHORT
            val scale = if (is16Bit) 1f / 65535f else 1f / 255f
            val bands = raster.numBands
            val pix = FloatArray(bands.coerceAtLeast(3))
            var idx = 0
            if (is16Bit) {
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        raster.getPixel(x, y, pix)
                        data[idx++] = pix[0] * scale
                        data[idx++] = pix[if (bands > 1) 1 else 0] * scale
                        data[idx++] = pix[if (bands > 2) 2 else 0] * scale
                    }
                }
            } else {
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        val rgb = bi.getRGB(x, y)
                        data[idx++] = ((rgb shr 16) and 0xFF) / 255f
                        data[idx++] = ((rgb shr 8) and 0xFF) / 255f
                        data[idx++] = (rgb and 0xFF) / 255f
                    }
                }
            }
            return Tensor.fromFloatArray(data, 1L, h.toLong(), w.toLong(), 3L)
        }

        /** Radiance `.hdr` (RGBE) reader supporting both uncompressed and new-style RLE scanlines. */
        private fun readRadianceHdr(file: File): Tensor {
            BufferedInputStream(FileInputStream(file)).use { inp ->
                fun readLineAscii(): String {
                    val sb = StringBuilder()
                    while (true) {
                        val ch = inp.read()
                        if (ch < 0 || ch == '\n'.code) break
                        if (ch != '\r'.code) sb.append(ch.toChar())
                    }
                    return sb.toString()
                }
                while (true) {
                    val line = readLineAscii()
                    if (line.isEmpty()) break
                }
                val resLine = readLineAscii().trim().split(Regex("\\s+"))
                val h = resLine.getOrNull(1)?.toIntOrNull() ?: error("Invalid HDR header in ${file.name}")
                val w = resLine.getOrNull(3)?.toIntOrNull() ?: error("Invalid HDR header in ${file.name}")
                val out = FloatArray(w * h * 3)
                val scan = ByteArray(w * 4)
                for (y in 0 until h) {
                    val b0 = inp.read(); val b1 = inp.read(); val b2 = inp.read(); val b3 = inp.read()
                    if (b0 == 2 && b1 == 2 && ((b2 shl 8) or b3) == w) {
                        // Adaptive RLE scanline
                        for (ch in 0 until 4) {
                            var x = 0
                            while (x < w) {
                                val count = inp.read()
                                if (count > 128) {
                                    val run = count - 128
                                    val value = inp.read().toByte()
                                    for (k in 0 until run) scan[(x++) * 4 + ch] = value
                                } else {
                                    for (k in 0 until count) scan[(x++) * 4 + ch] = inp.read().toByte()
                                }
                            }
                        }
                    } else {
                        scan[0] = b0.toByte(); scan[1] = b1.toByte(); scan[2] = b2.toByte(); scan[3] = b3.toByte()
                        inp.readNBytes(scan, 4, (w - 1) * 4)
                    }
                    val rowBase = y * w * 3
                    for (x in 0 until w) {
                        val e = scan[x * 4 + 3].toInt() and 0xFF
                        if (e > 0) {
                            val f = Math.scalb(1.0f, e - 136)
                            out[rowBase + x * 3] = (scan[x * 4].toInt() and 0xFF) * f
                            out[rowBase + x * 3 + 1] = (scan[x * 4 + 1].toInt() and 0xFF) * f
                            out[rowBase + x * 3 + 2] = (scan[x * 4 + 2].toInt() and 0xFF) * f
                        }
                    }
                }
                return Tensor.fromFloatArray(out, 1L, h.toLong(), w.toLong(), 3L)
            }
        }

        /** Writes an authentic NumPy `.npy` v1.0 little-endian float32 file readable by `numpy.load()`. */
        fun writeNpyFloat32(file: File, tensor: Tensor) {
            val shape = tensor.shape
            val floats = tensor.float32().cpu().contiguous().toFloatArray()
            val shapeTuple = if (shape.size == 1) "(${shape[0]},)" else shape.joinToString(", ", "(", ")")
            val headerDict = "{'descr': '<f4', 'fortran_order': False, 'shape': $shapeTuple, }"
            val prefixLen = 10 // 6 magic + 2 version + 2 headerLen
            val padLen = (64 - ((prefixLen + headerDict.length + 1) % 64)) % 64
            val header = headerDict + " ".repeat(padLen) + "\n"
            val headerBytes = header.toByteArray(Charsets.US_ASCII)

            file.parentFile?.mkdirs()
            FileOutputStream(file).use { fos ->
                fos.write(byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(), 'P'.code.toByte(), 'Y'.code.toByte()))
                fos.write(byteArrayOf(1, 0)) // version 1.0
                val lenBuf = ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(headerBytes.size.toShort()).array()
                fos.write(lenBuf)
                fos.write(headerBytes)
                val dataBuf = ByteBuffer.allocate(floats.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                for (f in floats) dataBuf.putFloat(f)
                fos.write(dataBuf.array())
            }
        }
    }
}
