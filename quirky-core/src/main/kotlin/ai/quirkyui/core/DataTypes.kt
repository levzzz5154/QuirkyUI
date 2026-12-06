package ai.quirkyui.core

import ai.quirkyui.torch.Tensor
import ai.quirkyui.torch.tensorScope
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.Inflater
import javax.imageio.IIOImage
import javax.imageio.ImageIO
import javax.imageio.ImageWriteParam
import javax.imageio.metadata.IIOMetadataNode
import kotlin.math.roundToInt

/**
 * Implemented by native-backed resources (models, VAEs, text encoders, weight stores) stored in
 * [ExecutionEngine] node caches so evicted/closed resources automatically invalidate cached entries.
 */
interface CacheableResource {
    val isCacheValid: Boolean
}

/**
 * Runtime values flowing along graph wires between QuirkyUI nodes.
 */
data class Latent(
    val samples: Tensor,
    val noiseMask: Tensor? = null,
    val batchIndex: IntArray? = null,
)

/**
 * ComfyUI standard IMAGE tensor: shape `[B, H, W, C]` float32 in `[0.0, 1.0]`.
 */
data class ImageBatch(
    val tensor: Tensor,
) {
    val batchSize: Int get() = tensor.size(0).toInt()
    val height: Int get() = tensor.size(1).toInt()
    val width: Int get() = tensor.size(2).toInt()
    val channels: Int get() = tensor.size(3).toInt()
}

data class ConditioningEntry(
    val cond: Tensor,
    val metadata: Map<String, Any?> = emptyMap(),
) {
    /** Returns any attached [ControlNetHint] chain on this conditioning entry. */
    @Suppress("UNCHECKED_CAST")
    val controls: List<ControlNetHint>
        get() = when (val c = metadata["control"]) {
            is ControlNetHint -> listOf(c)
            is List<*> -> c.filterIsInstance<ControlNetHint>()
            else -> emptyList()
        }

    fun withControl(hint: ControlNetHint): ConditioningEntry =
        copy(metadata = metadata + ("control" to (controls + hint)))
}

typealias Conditioning = List<ConditioningEntry>

/**
 * ComfyUI standard AUDIO payload: `waveform` shape `[B, C, T]` float32 in `[-1, 1]` + `sampleRate` (Hz).
 */
data class AudioData(
    val waveform: Tensor,
    val sampleRate: Int = 44100,
) : CacheableResource {
    override val isCacheValid: Boolean get() = !waveform.isClosed
    val batchSize: Int get() = if (waveform.ndim >= 3) waveform.size(0).toInt() else 1
    val channels: Int get() = if (waveform.ndim >= 3) waveform.size(1).toInt() else if (waveform.ndim == 2) waveform.size(0).toInt() else 1
    val numSamples: Int get() = waveform.size(waveform.ndim - 1).toInt()
}

/**
 * ComfyUI standard VIDEO payload: `frames` `[F, H, W, C]` or `[B, F, H, W, C]` float32 in `[0, 1]`,
 * frame rate `fps`, and optional synchronized [AudioData].
 */
data class VideoData(
    val frames: Tensor,
    val fps: Double = 24.0,
    val audio: AudioData? = null,
) : CacheableResource {
    override val isCacheValid: Boolean get() = !frames.isClosed && (audio == null || audio.isCacheValid)
    val frameCount: Int get() = if (frames.ndim == 5) frames.size(1).toInt() else frames.size(0).toInt()
}

/**
 * ComfyUI standard 3D MESH payload: `vertices` `[V, 3]` float32, `faces` `[F, 3]` int32/int64,
 * plus optional vertex normals, UVs, and arbitrary metadata.
 */
data class MeshData(
    val vertices: Tensor,
    val faces: Tensor,
    val normals: Tensor? = null,
    val uvs: Tensor? = null,
    val metadata: Map<String, Any?> = emptyMap(),
) : CacheableResource {
    override val isCacheValid: Boolean
        get() = !vertices.isClosed && !faces.isClosed && normals?.isClosed != true && uvs?.isClosed != true
}

/**
 * ComfyUI-compatible ControlNet / adapter hint entry attached to `ConditioningEntry.metadata["control"]`.
 * Evaluated automatically during model forward passes via `BlockPatchContext` / `ControlNetHint.applyFn`.
 */
data class ControlNetHint(
    val name: String,
    val strength: Float = 1.0f,
    val startPercent: Float = 0.0f,
    val endPercent: Float = 1.0f,
    val hintTensor: Tensor? = null,
    val metadata: Map<String, Any?> = emptyMap(),
    val applyFn: ((hidden: Tensor, sigma: Float, blockType: String, blockIndex: Int) -> Tensor?)? = null,
) : CacheableResource {
    override val isCacheValid: Boolean get() = hintTensor?.isClosed != true
}

/** Generic core vision-encoder output payload (for custom `CLIP_VISION_OUTPUT` / SigLIP / Redux nodes). */
data class VisionEncoderOutput(
    val imageEmbeds: Tensor,
    val penultimateHiddenStates: Tensor? = null,
    val pooledOutput: Tensor? = null,
) : CacheableResource {
    override val isCacheValid: Boolean
        get() = !imageEmbeds.isClosed && penultimateHiddenStates?.isClosed != true && pooledOutput?.isClosed != true
}

/** Generic core vision-encoder interface for custom vision encoders (`CLIP_VISION` / SigLIP). */
interface VisionEncoderModel : CacheableResource {
    val name: String
    fun encodeImage(image: ImageBatch, crop: Boolean = true): VisionEncoderOutput
}

/** ComfyUI standard `STYLE_MODEL` interface (e.g. Redux / IP-Adapter style conditioning). */
interface StyleModel : CacheableResource {
    val name: String
    fun applyStyle(
        conditioning: Conditioning,
        visionOutput: VisionEncoderOutput,
        strength: Float = 1.0f,
        strengthType: String = "multiply",
    ): Conditioning
}

data class SavedImageRef(
    val filename: String,
    val subfolder: String = "",
    val type: String = "output",
)

object ImageCodec {
    /** Converts `[B, H, W, C]` float32 `[0, 1]` tensor to a list of RGB `BufferedImage`s. */
    fun tensorToBufferedImages(batch: ImageBatch): List<BufferedImage> {
        val data = tensorScope { batch.tensor.float32().cpu().contiguous().toFloatArray() }
        val b = batch.batchSize
        val h = batch.height
        val w = batch.width
        val c = batch.channels
        val result = ArrayList<BufferedImage>(b)
        val imgStride = h * w * c
        for (bi in 0 until b) {
            val img = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
            val base = bi * imgStride
            for (y in 0 until h) {
                val rowBase = base + y * w * c
                for (x in 0 until w) {
                    val idx = rowBase + x * c
                    val r = (data[idx].coerceIn(0f, 1f) * 255f).roundToInt()
                    val g = (data[idx + if (c > 1) 1 else 0].coerceIn(0f, 1f) * 255f).roundToInt()
                    val bl = (data[idx + if (c > 2) 2 else 0].coerceIn(0f, 1f) * 255f).roundToInt()
                    img.setRGB(x, y, (r shl 16) or (g shl 8) or bl)
                }
            }
            result.add(img)
        }
        return result
    }

    /** Converts a `BufferedImage` into ComfyUI `[1, H, W, 3]` float32 `[0, 1]` tensor on CPU. */
    fun bufferedImageToTensor(image: BufferedImage): ImageBatch {
        val w = image.width
        val h = image.height
        val data = FloatArray(h * w * 3)
        var i = 0
        for (y in 0 until h) {
            for (x in 0 until w) {
                val rgb = image.getRGB(x, y)
                data[i++] = ((rgb shr 16) and 0xFF) / 255f
                data[i++] = ((rgb shr 8) and 0xFF) / 255f
                data[i++] = (rgb and 0xFF) / 255f
            }
        }
        val tensor = Tensor.fromFloatArray(data, 1L, h.toLong(), w.toLong(), 3L)
        return ImageBatch(tensor)
    }

    /**
     * Extracts a `[1, H, W]` FLOAT32 mask tensor from [image].
     * Follows ComfyUI's exact convention for `"alpha"`: transparent (`alpha=0`) => masked (`1.0`),
     * opaque (`alpha=255`) => unmasked (`0.0`). If the image has no alpha channel, returns all zeros.
     */
    fun extractChannelMask(image: BufferedImage, channel: String = "alpha"): Tensor {
        val w = image.width
        val h = image.height
        val ch = channel.trim().lowercase()
        if (ch == "alpha" && !image.colorModel.hasAlpha()) {
            return Tensor.zeros(1L, h.toLong(), w.toLong(), dtype = ai.quirkyui.torch.DType.FLOAT32, device = ai.quirkyui.torch.Device.CPU)
        }
        val data = FloatArray(h * w)
        var i = 0
        for (y in 0 until h) {
            for (x in 0 until w) {
                val argb = image.getRGB(x, y)
                data[i++] = when (ch) {
                    "red" -> ((argb ushr 16) and 0xFF) / 255f
                    "green" -> ((argb ushr 8) and 0xFF) / 255f
                    "blue" -> (argb and 0xFF) / 255f
                    else -> 1f - (((argb ushr 24) and 0xFF) / 255f)
                }
            }
        }
        return Tensor.fromFloatArray(data, 1L, h.toLong(), w.toLong())
    }

    /** Saves a PNG with ComfyUI-compatible `prompt` and `workflow` tEXt metadata chunks. */
    fun savePngWithMetadata(
        image: BufferedImage,
        file: File,
        promptJson: String? = null,
        workflowJson: String? = null,
    ) {
        file.parentFile?.mkdirs()
        val writer = ImageIO.getImageWritersByFormatName("png").next()
        try {
            val writeParam = writer.defaultWriteParam
            val typeSpecifier = javax.imageio.ImageTypeSpecifier.createFromBufferedImageType(BufferedImage.TYPE_INT_RGB)
            val metadata = writer.getDefaultImageMetadata(typeSpecifier, writeParam)
            val root = IIOMetadataNode("javax_imageio_png_1.0")
            val textNode = IIOMetadataNode("tEXt")
            var hasMeta = false

            if (!promptJson.isNullOrBlank()) {
                val entry = IIOMetadataNode("tEXtEntry")
                entry.setAttribute("keyword", "prompt")
                entry.setAttribute("value", promptJson)
                textNode.appendChild(entry)
                hasMeta = true
            }
            if (!workflowJson.isNullOrBlank()) {
                val entry = IIOMetadataNode("tEXtEntry")
                entry.setAttribute("keyword", "workflow")
                entry.setAttribute("value", workflowJson)
                textNode.appendChild(entry)
                hasMeta = true
            }
            if (hasMeta) {
                root.appendChild(textNode)
                metadata.mergeTree("javax_imageio_png_1.0", root)
            }
            ImageIO.createImageOutputStream(file).use { ios ->
                writer.output = ios
                writer.write(metadata, IIOImage(image, null, metadata), writeParam)
            }
        } finally {
            writer.dispose()
        }
    }

    /** Extracts ComfyUI `workflow` and `prompt` tEXt chunks from a PNG file. */
    fun readPngMetadata(file: File): Map<String, String> {
        val result = mutableMapOf<String, String>()
        val readers = ImageIO.getImageReadersByFormatName("png")
        if (!readers.hasNext()) return result
        val reader = readers.next()
        try {
            ImageIO.createImageInputStream(file).use { iis ->
                reader.input = iis
                val metadata = reader.getImageMetadata(0)
                val tree = metadata.getAsTree("javax_imageio_png_1.0") as? IIOMetadataNode ?: return result
                val children = tree.childNodes
                for (i in 0 until children.length) {
                    val child = children.item(i)
                    if (child.nodeName == "tEXt") {
                        val entries = child.childNodes
                        for (j in 0 until entries.length) {
                            val entry = entries.item(j) as? IIOMetadataNode ?: continue
                            val kw = entry.getAttribute("keyword")
                            val value = entry.getAttribute("value")
                            if (kw.isNotEmpty()) result[kw] = value
                        }
                    } else if (child.nodeName == "iTXt") {
                        val entries = child.childNodes
                        for (j in 0 until entries.length) {
                            val entry = entries.item(j) as? IIOMetadataNode ?: continue
                            val kw = entry.getAttribute("keyword")
                            val value = entry.getAttribute("text")
                            if (kw.isNotEmpty()) result[kw] = value
                        }
                    } else if (child.nodeName == "zTXt") {
                        val entries = child.childNodes
                        for (j in 0 until entries.length) {
                            val entry = entries.item(j) as? IIOMetadataNode ?: continue
                            val kw = entry.getAttribute("keyword")
                            val compressed = entry.userObject as? ByteArray ?: continue
                            if (kw.isNotEmpty()) {
                                runCatching {
                                    val inf = Inflater()
                                    inf.setInput(compressed)
                                    val out = ByteArrayOutputStream()
                                    val buf = ByteArray(4096)
                                    while (!inf.finished()) {
                                        val n = inf.inflate(buf)
                                        if (n <= 0) break
                                        out.write(buf, 0, n)
                                    }
                                    inf.end()
                                    result[kw] = out.toString(Charsets.UTF_8)
                                }
                            }
                        }
                    }
                }
            }
        } finally {
            reader.dispose()
        }
        return result
    }

    /**
     * Extracts an embedded ComfyUI `workflow` JSON string from a PNG (tEXt/iTXt/zTXt) or WebP image file.
     * Returns `null` if the image does not contain a valid ComfyUI workflow.
     */
    fun extractComfyWorkflowJson(file: File): String? {
        if (!file.isFile) return null
        val ext = file.extension.lowercase()
        if (ext == "png") {
            val meta = runCatching { readPngMetadata(file) }.getOrDefault(emptyMap())
            val raw = meta["workflow"] ?: meta["Workflow"]
            if (!raw.isNullOrBlank() && looksLikeComfyWorkflow(raw)) return raw
        }
        // Fallback for WebP / PNG with non-standard chunks: scan raw bytes for `"workflow":{` or `workflow:` EXIF/XMP JSON
        if (ext == "webp" || ext == "png") {
            val bytes = runCatching { if (file.length() <= 64L * 1024 * 1024) file.readBytes() else null }.getOrNull()
            if (bytes != null) {
                val text = String(bytes, Charsets.ISO_8859_1)
                for (marker in listOf("workflow\u0000", "Workflow:", "\"workflow\":")) {
                    val idx = text.indexOf(marker)
                    if (idx >= 0) {
                        val brace = text.indexOf('{', idx + marker.length)
                        if (brace >= 0) {
                            val extracted = extractBalancedJsonObject(text, brace)
                            if (extracted != null && looksLikeComfyWorkflow(extracted)) return extracted
                        }
                    }
                }
            }
        }
        return null
    }

    private fun looksLikeComfyWorkflow(raw: String): Boolean {
        val obj = runCatching { Json.parseToJsonElement(raw) as? JsonObject }.getOrNull() ?: return false
        return "nodes" in obj
    }

    private fun extractBalancedJsonObject(s: String, start: Int): String? {
        var depth = 0
        var inString = false
        var escape = false
        for (i in start until s.length) {
            val c = s[i]
            if (inString) {
                if (escape) escape = false
                else if (c == '\\') escape = true
                else if (c == '"') inString = false
            } else {
                when (c) {
                    '"' -> inString = true
                    '{' -> depth++
                    '}' -> {
                        depth--
                        if (depth == 0) return s.substring(start, i + 1)
                    }
                }
            }
        }
        return null
    }

    fun encodeJpegPreview(image: BufferedImage, quality: Float = 0.85f, maxSize: Int = 512): ByteArray {
        val target = if (maxSize > 0 && (image.width > maxSize || image.height > maxSize)) {
            val scale = maxSize.toDouble() / maxOf(image.width, image.height).toDouble()
            val nw = (image.width * scale).toInt().coerceAtLeast(1)
            val nh = (image.height * scale).toInt().coerceAtLeast(1)
            BufferedImage(nw, nh, BufferedImage.TYPE_INT_RGB).apply {
                val g = createGraphics()
                g.setRenderingHint(
                    java.awt.RenderingHints.KEY_INTERPOLATION,
                    java.awt.RenderingHints.VALUE_INTERPOLATION_BILINEAR,
                )
                g.drawImage(image, 0, 0, nw, nh, null)
                g.dispose()
            }
        } else {
            image
        }
        val baos = ByteArrayOutputStream()
        val writer = ImageIO.getImageWritersByFormatName("jpeg").next()
        try {
            val param = writer.defaultWriteParam.apply {
                compressionMode = ImageWriteParam.MODE_EXPLICIT
                compressionQuality = quality.coerceIn(0.1f, 1.0f)
            }
            ImageIO.createImageOutputStream(baos).use { ios ->
                writer.output = ios
                writer.write(null, IIOImage(target, null, null), param)
            }
        } finally {
            writer.dispose()
        }
        return baos.toByteArray()
    }
}
