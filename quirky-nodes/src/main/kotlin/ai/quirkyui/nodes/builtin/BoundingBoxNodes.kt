package ai.quirkyui.nodes.builtin

import ai.quirkyui.core.*
import ai.quirkyui.torch.*
import kotlinx.serialization.json.*
import java.awt.*
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.*

/**
 * Pure Kotlin port of Silveroxides' `ComfyUI-UtilsCollection` Bounding Box Editor nodes:
 * - `UC_CreateBoundingBoxes` (and alias `CreateBoundingBoxesNodes1` / `CreateBoundingBoxes`)
 * - `UC_MOSSImageBBoxConvert`
 *
 * 100% JSON-compatible with Silveroxides' `box_data`, ComfyUI `nodes_bounding_boxes`,
 * Ideogram/FLUX.3 `elements`, and MOSS-Image `abs_centralized` `yxyx` layout prompts!
 */
object BoundingBoxNodes {

    val DEFAULT_COLORS = listOf(
        "#ff6b6b", "#4ecdc4", "#ffe66d", "#a29bfe",
        "#ff9f43", "#54a0ff", "#5f27cd", "#1dd1a1",
    )

    data class BoxRegion(
        val x: Double,
        val y: Double,
        val w: Double,
        val h: Double,
        val type: String = "obj",        // "obj" | "text"
        val label: String = "object",    // "object" | "character" | "text" (MOSS role)
        val desc: String = "",
        val text: String = "",
        val palette: List<String> = emptyList(),
        val outlineColor: String = "",
        val included: Boolean = true,
        val locked: Boolean = false,
    )

    data class ParsedBoxData(
        val boxes: List<BoxRegion>,
        val lastIncoming: List<BoxRegion>?,
        val summary: String = "",
    )

    private fun clampUnit(v: Double): Double = if (v.isFinite()) v.coerceIn(0.0, 1.0) else 0.0

    fun normalizeHexPalette(raw: List<String>, fallback: String = ""): List<String> {
        val out = mutableListOf<String>()
        for (item in raw) {
            val t = item.trim()
            val norm = when {
                t.matches(Regex("^#[0-9a-fA-F]{6}$")) -> t.lowercase()
                t.matches(Regex("^[0-9a-fA-F]{6}$")) -> "#${t.lowercase()}"
                else -> null
            }
            if (norm != null) {
                out.add(norm)
                if (out.size >= 5) break
            }
        }
        if (out.isEmpty() && fallback.isNotEmpty()) out.add(fallback)
        return out
    }

    private fun hexToColor(hex: String, fallback: Color = Color(140, 140, 140)): Color {
        val clean = hex.trim().removePrefix("#")
        if (clean.length != 6) return fallback
        return runCatching {
            Color(
                clean.substring(0, 2).toInt(16),
                clean.substring(2, 4).toInt(16),
                clean.substring(4, 6).toInt(16),
            )
        }.getOrDefault(fallback)
    }

    private fun readableColor(c: Color): Color {
        val lum = 0.299 * c.red + 0.587 * c.green + 0.114 * c.blue
        return if (lum < 110.0) {
            // Lighten dark outline colors for legibility on dark preview bg
            Color(
                (c.red + (255 - c.red) * 0.55).roundToInt().coerceIn(0, 255),
                (c.green + (255 - c.green) * 0.55).roundToInt().coerceIn(0, 255),
                (c.blue + (255 - c.blue) * 0.55).roundToInt().coerceIn(0, 255),
            )
        } else c
    }

    private fun JsonElement?.asDoubleOrNull(): Double? =
        (this as? JsonPrimitive)?.doubleOrNull ?: (this as? JsonPrimitive)?.contentOrNull?.toDoubleOrNull()

    private fun JsonElement?.asStringOrEmpty(): String =
        (this as? JsonPrimitive)?.contentOrNull ?: ""

    private fun JsonElement?.asBoolOrDefault(default: Boolean): Boolean =
        (this as? JsonPrimitive)?.booleanOrNull ?: default

    private fun extractStringList(el: JsonElement?): List<String> = when (el) {
        is JsonArray -> el.mapNotNull { (it as? JsonPrimitive)?.contentOrNull?.trim() }.filter { it.isNotEmpty() }
        is JsonPrimitive -> el.contentOrNull?.split(",")?.map { it.trim() }?.filter { it.isNotEmpty() } ?: emptyList()
        else -> emptyList()
    }

    private fun normalizeRegionObject(obj: JsonObject, width: Int, height: Int, index: Int): BoxRegion? {
        val wPx = max(1, width).toDouble()
        val hPx = max(1, height).toDouble()
        var x: Double
        var y: Double
        var w: Double
        var h: Double

        val meta = (obj["metadata"] as? JsonObject) ?: obj
        when {
            "x" in obj && "y" in obj && "w" in obj && "h" in obj -> {
                var rx = obj["x"].asDoubleOrNull() ?: 0.0
                var ry = obj["y"].asDoubleOrNull() ?: 0.0
                var rw = obj["w"].asDoubleOrNull() ?: 0.0
                var rh = obj["h"].asDoubleOrNull() ?: 0.0
                if (rw < 0.0) { rx += rw; rw = -rw }
                if (rh < 0.0) { ry += rh; rh = -rh }
                x = clampUnit(rx)
                y = clampUnit(ry)
                w = clampUnit(rw).coerceAtMost(1.0 - x)
                h = clampUnit(rh).coerceAtMost(1.0 - y)
            }
            "x" in obj && "y" in obj && "width" in obj && "height" in obj -> {
                var px = obj["x"].asDoubleOrNull() ?: 0.0
                var py = obj["y"].asDoubleOrNull() ?: 0.0
                var pw = obj["width"].asDoubleOrNull() ?: 0.0
                var ph = obj["height"].asDoubleOrNull() ?: 0.0
                if (pw < 0.0) { px += pw; pw = -pw }
                if (ph < 0.0) { py += ph; ph = -ph }
                x = clampUnit(px / wPx)
                y = clampUnit(py / hPx)
                w = clampUnit(pw / wPx).coerceAtMost(1.0 - x)
                h = clampUnit(ph / hPx).coerceAtMost(1.0 - y)
            }
            else -> return null
        }

        val rawPalette = extractStringList(meta["palette"] ?: meta["color_palette"] ?: meta["color"])
        val palette = normalizeHexPalette(rawPalette)
        val rawOutline = meta["outline_color"].asStringOrEmpty()
        val outlineColor = normalizeHexPalette(if (rawOutline.isNotBlank()) listOf(rawOutline) else emptyList())
            .firstOrNull()
            ?: palette.firstOrNull()
            ?: DEFAULT_COLORS[index % DEFAULT_COLORS.size]

        val rawType = (meta["type"] ?: obj["type"]).asStringOrEmpty().lowercase()
        val etype = if (rawType == "text") "text" else "obj"
        val rawLabel = (meta["label"] ?: obj["label"]).asStringOrEmpty().lowercase()
        val label = when {
            etype == "text" -> "text"
            rawLabel == "character" -> "character"
            else -> "object"
        }

        return BoxRegion(
            x = round(x * 1e6) / 1e6,
            y = round(y * 1e6) / 1e6,
            w = round(w * 1e6) / 1e6,
            h = round(h * 1e6) / 1e6,
            type = etype,
            label = label,
            desc = (meta["desc"] ?: meta["caption"]).asStringOrEmpty(),
            text = if (etype == "text") meta["text"].asStringOrEmpty() else "",
            palette = palette,
            outlineColor = outlineColor,
            included = (meta["included"] ?: obj["included"]).asBoolOrDefault(true),
            locked = (meta["locked"] ?: obj["locked"]).asBoolOrDefault(false),
        )
    }

    fun parseBoxEditorData(boxData: String?, width: Int, height: Int): ParsedBoxData {
        val trimmed = boxData?.trim().orEmpty()
        if (trimmed.isEmpty()) return ParsedBoxData(emptyList(), null, "")
        val parsed = runCatching { Json.parseToJsonElement(trimmed) }.getOrNull()
            ?: return ParsedBoxData(emptyList(), null, "")

        val rawBoxes: List<JsonElement>
        val rawLast: List<JsonElement>?
        var summary = ""

        when (parsed) {
            is JsonObject -> {
                rawBoxes = (parsed["boxes"] as? JsonArray) ?: emptyList()
                rawLast = parsed["last_incoming"] as? JsonArray
                summary = parsed["summary"].asStringOrEmpty()
            }
            is JsonArray -> {
                rawBoxes = parsed
                rawLast = null
            }
            else -> return ParsedBoxData(emptyList(), null, "")
        }

        val regions = rawBoxes.mapIndexedNotNull { idx, el ->
            (el as? JsonObject)?.let { normalizeRegionObject(it, width, height, idx) }
        }
        val lastIncoming = rawLast?.mapIndexedNotNull { idx, el ->
            (el as? JsonObject)?.let { normalizeRegionObject(it, width, height, idx) }
        }
        return ParsedBoxData(regions, lastIncoming, summary)
    }

    private fun extractIncomingSummaryAndLabels(data: Any?): Pair<String, List<String>> {
        val parsed = coerceToJsonElement(data) as? JsonObject ?: return "" to emptyList()
        val caption = when {
            parsed["summary"] is JsonObject -> parsed["summary"]!!.jsonObject["caption"].asStringOrEmpty().trim()
            parsed["high_level_description"] is JsonPrimitive -> parsed["high_level_description"].asStringOrEmpty().trim()
            else -> ""
        }
        val items = parsed["items"] as? JsonArray ?: return caption to emptyList()
        val labels = items.mapNotNull { item ->
            val o = item as? JsonObject ?: return@mapNotNull null
            val l = o["label"].asStringOrEmpty().lowercase()
            if (l in setOf("character", "object", "text")) l else "object"
        }
        return caption to labels
    }

    private fun coerceToJsonElement(data: Any?): JsonElement? = when (data) {
        null -> null
        is JsonElement -> data
        is String -> {
            val t = data.trim()
            if (t.isEmpty()) null else runCatching { Json.parseToJsonElement(t) }.getOrNull()
        }
        else -> null
    }

    fun regionsFromIncoming(
        data: Any?,
        width: Int,
        height: Int,
        inputCoordSpace: String = "gemini_0_to_1000",
    ): List<BoxRegion> {
        val el = coerceToJsonElement(data) ?: return emptyList()
        val w = max(1, width).toDouble()
        val h = max(1, height).toDouble()
        val mode = inputCoordSpace.lowercase()

        fun elementObjToRegion(obj: JsonObject, index: Int): BoxRegion? {
            val bboxArr = obj["bbox"] as? JsonArray ?: return null
            if (bboxArr.size != 4) return null
            val coords = bboxArr.map { it.asDoubleOrNull() ?: return null }
            val (y0, x0, y1, x1) = coords
            val hasNeg = coords.any { it < 0.0 }
            val useCentralized = mode in setOf("moss_centered_pixels", "abs_centralized") || hasNeg

            val (yminF, xminF, ymaxF, xmaxF) = if (useCentralized) {
                listOf(
                    clampUnit((y0 + (height / 2)) / h),
                    clampUnit((x0 + (width / 2)) / w),
                    clampUnit((y1 + (height / 2)) / h),
                    clampUnit((x1 + (width / 2)) / w),
                )
            } else {
                listOf(
                    clampUnit(y0 / 1000.0),
                    clampUnit(x0 / 1000.0),
                    clampUnit(y1 / 1000.0),
                    clampUnit(x1 / 1000.0),
                )
            }

            val rx = min(xminF, xmaxF)
            val ry = min(yminF, ymaxF)
            val rw = abs(xmaxF - xminF).coerceAtMost(1.0 - rx)
            val rh = abs(ymaxF - yminF).coerceAtMost(1.0 - ry)

            val rawLbl = (obj["label"] ?: obj["type"]).asStringOrEmpty().lowercase()
            val etype = if (rawLbl == "text") "text" else "obj"
            val label = when {
                etype == "text" -> "text"
                rawLbl == "character" -> "character"
                else -> "object"
            }
            val palette = normalizeHexPalette(extractStringList(obj["palette"] ?: obj["color_palette"]))
            val outline = palette.firstOrNull() ?: DEFAULT_COLORS[index % DEFAULT_COLORS.size]
            return BoxRegion(
                x = round(rx * 1e6) / 1e6,
                y = round(ry * 1e6) / 1e6,
                w = round(rw * 1e6) / 1e6,
                h = round(rh * 1e6) / 1e6,
                type = etype,
                label = label,
                desc = (obj["caption"] ?: obj["desc"]).asStringOrEmpty(),
                text = if (etype == "text") obj["text"].asStringOrEmpty() else "",
                palette = palette,
                outlineColor = outline,
                included = true,
                locked = false,
            )
        }

        val itemsArray: List<JsonElement> = when (el) {
            is JsonObject -> when {
                el["compositional_deconstruction"] is JsonObject && el["compositional_deconstruction"]!!.jsonObject["elements"] is JsonArray ->
                    el["compositional_deconstruction"]!!.jsonObject["elements"]!!.jsonArray
                el["elements"] is JsonArray -> el["elements"]!!.jsonArray
                el["items"] is JsonArray -> el["items"]!!.jsonArray
                "bbox" in el || ("x" in el && "y" in el) -> listOf(el)
                else -> emptyList()
            }
            is JsonArray -> {
                if (el.isEmpty()) emptyList()
                else if (el[0] is JsonArray) el[0].jsonArray
                else el
            }
            else -> emptyList()
        }

        return itemsArray.mapIndexedNotNull { idx, item ->
            val obj = item as? JsonObject ?: return@mapIndexedNotNull null
            if ("bbox" in obj) elementObjToRegion(obj, idx)
            else normalizeRegionObject(obj, width, height, idx)
        }
    }

    private fun normBbox1000(region: BoxRegion): List<Int> {
        fun grid(v: Double): Int = round(v * 1000.0).toInt().coerceIn(0, 1000)
        var ymin = grid(region.y)
        var xmin = grid(region.x)
        var ymax = grid(region.y + region.h)
        var xmax = grid(region.x + region.w)
        if (ymin > ymax) { val t = ymin; ymin = ymax; ymax = t }
        if (xmin > xmax) { val t = xmin; xmin = xmax; xmax = t }
        return listOf(ymin, xmin, ymax, xmax)
    }

    fun buildElementsJson(regions: List<BoxRegion>): JsonArray = buildJsonArray {
        for (region in regions) {
            add(buildJsonObject {
                put("type", if (region.type == "text") "text" else "obj")
                putJsonArray("bbox") {
                    for (c in normBbox1000(region)) add(c)
                }
                if (region.type == "text") {
                    put("text", region.text)
                }
                put("desc", region.desc)
                val pal = normalizeHexPalette(region.palette)
                if (pal.isNotEmpty()) {
                    putJsonArray("color_palette") { pal.take(5).forEach { add(it) } }
                }
            })
        }
    }

    fun buildPixelBboxesJson(regions: List<BoxRegion>, width: Int, height: Int): JsonArray {
        if (regions.isEmpty()) return buildJsonArray {}
        return buildJsonArray {
            add(buildJsonArray {
                for (r in regions) {
                    add(buildJsonObject {
                        put("x", round(r.x * width).toInt())
                        put("y", round(r.y * height).toInt())
                        put("width", round(r.w * width).toInt())
                        put("height", round(r.h * height).toInt())
                    })
                }
            })
        }
    }

    /**
     * Exact Kotlin port of Silveroxides' `build_moss_image_layout_prompt`!
     * Emits centered-pixel `yxyx` MOSS-Image layout JSON prompt ready for `CLIPTextEncode`.
     */
    fun buildMossImageLayoutPrompt(
        prompt: String = "",
        elements: JsonArray? = null,
        regions: List<BoxRegion>? = null,
        width: Int = 0,
        height: Int = 0,
        image: ImageBatch? = null,
        inputCoordSpace: String = "gemini_0_to_1000",
        characterBoxes: String = "",
        itemLabels: List<String>? = null,
    ): String {
        val bgW = image?.width ?: 1024
        val bgH = image?.height ?: 1024
        val wPx = max(16, if (width > 0) width else bgW)
        val hPx = max(16, if (height > 0) height else bgH)

        var (summaryCaption, parsedLabels) = extractIncomingSummaryAndLabels(prompt)
        val resolvedElements: List<JsonObject> = when {
            elements != null && elements.isNotEmpty() -> elements.mapNotNull { it as? JsonObject }
            regions != null && regions.isNotEmpty() -> buildElementsJson(regions).mapNotNull { it as? JsonObject }
            else -> {
                val coerced = regionsFromIncoming(prompt, wPx, hPx, inputCoordSpace)
                buildElementsJson(coerced).mapNotNull { it as? JsonObject }
            }
        }

        if (summaryCaption.isEmpty()) {
            val stripped = prompt.trim()
            if (!stripped.startsWith("{") && !stripped.startsWith("[")) {
                summaryCaption = stripped
            }
        }

        val labels = itemLabels ?: regions?.map { it.label } ?: parsedLabels
        val charSet = Regex("\\d+").findAll(characterBoxes).mapNotNull { it.value.toIntOrNull() }.toSet()

        val items = mutableListOf<JsonObject>()
        resolvedElements.forEachIndexed { idx, el ->
            val bboxArr = el["bbox"] as? JsonArray ?: return@forEachIndexed
            if (bboxArr.size != 4) return@forEachIndexed
            val y0 = bboxArr[0].asDoubleOrNull() ?: return@forEachIndexed
            val x0 = bboxArr[1].asDoubleOrNull() ?: return@forEachIndexed
            val y1 = bboxArr[2].asDoubleOrNull() ?: return@forEachIndexed
            val x1 = bboxArr[3].asDoubleOrNull() ?: return@forEachIndexed

            val label = when {
                el["type"].asStringOrEmpty() == "text" -> "text"
                (idx + 1) in charSet -> "character"
                idx < labels.size && labels[idx] in setOf("character", "object", "text") -> labels[idx]
                else -> "object"
            }

            fun round9(v: Double): Double = round(v * 1e9) / 1e9
            val cy0 = floor(round9(y0 * hPx / 1000.0)).toInt() - (hPx / 2)
            val cx0 = floor(round9(x0 * wPx / 1000.0)).toInt() - (wPx / 2)
            val cy1 = ceil(round9(y1 * hPx / 1000.0)).toInt() - (hPx / 2)
            val cx1 = ceil(round9(x1 * wPx / 1000.0)).toInt() - (wPx / 2)

            items.add(buildJsonObject {
                put("label", label)
                put("caption", el["desc"].asStringOrEmpty())
                if (label == "text") {
                    put("text", el["text"].asStringOrEmpty())
                }
                val pal = extractStringList(el["color_palette"] ?: el["palette"])
                if (pal.isNotEmpty()) {
                    putJsonArray("palette") { pal.forEach { add(it) } }
                }
                putJsonArray("bbox") {
                    add(cy0); add(cx0); add(cy1); add(cx1)
                }
            })
        }

        if (items.isEmpty()) {
            return summaryCaption.ifEmpty { prompt.trim() }
        }

        val layout = buildJsonObject {
            putJsonObject("summary") { put("caption", summaryCaption) }
            putJsonArray("items") { items.forEach { add(it) } }
            put("bbox_coord_space", "abs_centralized")
            put("bbox_format", "yxyx")
        }
        return Json.encodeToString(JsonObject.serializer(), layout)
    }

    /** Renders a dimmed canvas preview with colored boxes, swatch bars, numbered badges, and wrapped descriptions. */
    fun renderPreview(regions: List<BoxRegion>, width: Int, height: Int, background: ImageBatch? = null): ImageBatch {
        val longEdgeLimit = 1024.0
        val dimFactor = 0.25f

        val bgImg: BufferedImage? = background?.let { batch ->
            val bh = batch.height
            val bw = batch.width
            val raw = tensorScope { batch.tensor.select(0, 0).float32().cpu().toFloatArray() }
            BufferedImage(bw, bh, BufferedImage.TYPE_INT_RGB).apply {
                var p = 0
                for (yy in 0 until bh) {
                    for (xx in 0 until bw) {
                        val r = (raw[p++] * 255f).roundToInt().coerceIn(0, 255)
                        val g = (raw[p++] * 255f).roundToInt().coerceIn(0, 255)
                        val b = (raw[p++] * 255f).roundToInt().coerceIn(0, 255)
                        setRGB(xx, yy, (r shl 16) or (g shl 8) or b)
                    }
                }
            }
        }

        val srcW = bgImg?.width ?: max(64, width)
        val srcH = bgImg?.height ?: max(64, height)
        val scale = min(1.0, longEdgeLimit / max(1, max(srcW, srcH)).toDouble())
        val rw = max(1, (srcW * scale).roundToInt())
        val rh = max(1, (srcH * scale).roundToInt())

        val canvas = BufferedImage(rw, rh, BufferedImage.TYPE_INT_RGB)
        val g2 = canvas.createGraphics()
        try {
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
            g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON)

            if (bgImg != null) {
                g2.drawImage(bgImg, 0, 0, rw, rh, null)
                g2.color = Color(0, 0, 0, ((1f - dimFactor) * 255).roundToInt())
                g2.fillRect(0, 0, rw, rh)
            } else {
                val grey = (dimFactor * 128f).roundToInt()
                g2.color = Color(grey, grey, grey)
                g2.fillRect(0, 0, rw, rh)
            }

            val fs = max(11, (rh / 58.0).roundToInt())
            val bodyFont = Font(Font.SANS_SERIF, Font.PLAIN, fs)
            val tagFont = Font(Font.SANS_SERIF, Font.BOLD, max(10, fs - 1))

            regions.forEachIndexed { idx, region ->
                val palette = region.palette.ifEmpty {
                    listOf(region.outlineColor.ifEmpty { DEFAULT_COLORS[idx % DEFAULT_COLORS.size] })
                }
                val col = hexToColor(palette.first())
                val x1 = (region.x * rw).roundToInt().coerceIn(0, rw)
                val y1 = (region.y * rh).roundToInt().coerceIn(0, rh)
                val x2 = ((region.x + region.w) * rw).roundToInt().coerceIn(0, rw)
                val y2 = ((region.y + region.h) * rh).roundToInt().coerceIn(0, rh)
                val rx = min(x1, x2); val ry = min(y1, y2)
                val bw = abs(x2 - x1); val bh = abs(y2 - y1)

                g2.color = Color(col.red, col.green, col.blue, 34)
                g2.fillRect(rx, ry, bw, bh)
                g2.stroke = BasicStroke(2f)
                g2.color = col
                g2.drawRect(rx, ry, bw, bh)

                // Top color swatch bar (up to 5 colors)
                val swatches = palette.take(5)
                if (swatches.isNotEmpty() && bw > 2) {
                    val sh = max(5, fs / 2)
                    val seg = bw.toDouble() / swatches.size
                    swatches.forEachIndexed { p, hex ->
                        g2.color = hexToColor(hex)
                        val sx = rx + (p * seg).roundToInt()
                        val sx2 = rx + ((p + 1) * seg).roundToInt()
                        g2.fillRect(sx, ry, max(1, sx2 - sx), sh)
                    }
                }

                // Numbered tag badge
                val tag = buildString {
                    append((idx + 1).toString().padStart(2, '0'))
                    if (region.type == "text") append(" T")
                    else if (region.label == "character") append(" C")
                }
                g2.font = tagFont
                val tagFm = g2.fontMetrics
                val tagW = tagFm.stringWidth(tag) + 8
                val tagH = tagFm.height + 2
                g2.color = col
                g2.fillRect(rx, ry, min(tagW, bw), min(tagH, bh))
                val lum = 0.299 * col.red + 0.587 * col.green + 0.114 * col.blue
                g2.color = if (lum > 140.0) Color.BLACK else Color.WHITE
                g2.drawString(tag, rx + 4, ry + tagFm.ascent + 1)

                // Wrapped body text
                val body = if (region.type == "text" && region.text.isNotEmpty()) {
                    "\"${region.text}\"" + if (region.desc.isNotEmpty()) " — ${region.desc}" else ""
                } else region.desc

                if (body.isNotEmpty() && bw > 14 && bh > tagH + 8) {
                    g2.font = bodyFont
                    val fm = g2.fontMetrics
                    g2.color = readableColor(col)
                    val maxW = bw - 10
                    val lines = wrapText(body, fm, maxW)
                    var ty = ry + tagH + fm.ascent + 3
                    for (line in lines) {
                        if (ty > ry + bh - 2) break
                        g2.drawString(line, rx + 5, ty)
                        ty += fm.height
                    }
                }
            }
        } finally {
            g2.dispose()
        }

        // Convert BufferedImage -> [1, H, W, 3] float32 Tensor
        val floats = FloatArray(rw * rh * 3)
        var o = 0
        for (yy in 0 until rh) {
            for (xx in 0 until rw) {
                val rgb = canvas.getRGB(xx, yy)
                floats[o++] = ((rgb shr 16) and 0xFF) / 255f
                floats[o++] = ((rgb shr 8) and 0xFF) / 255f
                floats[o++] = (rgb and 0xFF) / 255f
            }
        }
        val t = untrackedScope { Tensor.fromFloatArray(floats, 1L, rh.toLong(), rw.toLong(), 3L) }
        return ImageBatch(t)
    }

    private fun wrapText(text: String, fm: FontMetrics, maxW: Int): List<String> {
        val out = mutableListOf<String>()
        for (para in text.split("\n")) {
            var line = ""
            for (word in para.split(Regex("\\s+")).filter { it.isNotEmpty() }) {
                val test = if (line.isEmpty()) word else "$line $word"
                if (line.isNotEmpty() && fm.stringWidth(test) > maxW) {
                    out.add(line)
                    line = word
                } else {
                    line = test
                }
            }
            if (line.isNotEmpty()) out.add(line)
        }
        return out
    }

    private fun saveTempImage(batch: ImageBatch, prefix: String): JsonObject {
        val dir = FolderPaths.tempDir.apply { mkdirs() }
        val filename = "${prefix}_${System.currentTimeMillis()}_${(Math.random() * 10000).toInt()}.png"
        val file = File(dir, filename)
        val h = batch.height
        val w = batch.width
        val raw = tensorScope { batch.tensor.select(0, 0).float32().cpu().toFloatArray() }
        val img = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
        var p = 0
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                val r = (raw[p++] * 255f).roundToInt().coerceIn(0, 255)
                val g = (raw[p++] * 255f).roundToInt().coerceIn(0, 255)
                val b = (raw[p++] * 255f).roundToInt().coerceIn(0, 255)
                img.setRGB(xx, yy, (r shl 16) or (g shl 8) or b)
            }
        }
        ImageIO.write(img, "png", file)
        return buildJsonObject {
            put("filename", filename)
            put("subfolder", "")
            put("type", "temp")
        }
    }

    private fun canonicalize(regions: List<BoxRegion>): List<JsonObject> = regions.map { r ->
        buildJsonObject {
            put("x", round(r.x * 1e6) / 1e6)
            put("y", round(r.y * 1e6) / 1e6)
            put("w", round(r.w * 1e6) / 1e6)
            put("h", round(r.h * 1e6) / 1e6)
            put("type", r.type)
            put("label", r.label)
            put("text", r.text)
            put("desc", r.desc)
            putJsonArray("palette") { r.palette.forEach { add(it) } }
        }
    }

    private fun buildCreateBoundingBoxesNode(classType: String, display: String): NodeDefinition =
        quirkyNode(classType) {
            displayName = display
            category = "utils/image"
            isOutputNode = true
            input("background", "IMAGE", required = false)
            input("bboxes", "*", required = false)
            intInput("width", default = 0, min = 0, max = 16384, step = 16)
            intInput("height", default = 0, min = 0, max = 16384, step = 16)
            comboInput("input_coord_space", listOf("gemini_0_to_1000", "moss_centered_pixels"), default = "gemini_0_to_1000")
            stringInput("box_data", default = """{"version":1,"boxes":[],"last_incoming":null}""", multiline = false)
            output("preview", "IMAGE")
            output("bboxes", "BBOX")
            output("elements", "ARRAY")
            output("moss_prompt", "STRING")
            execute { inp ->
                val bg = inp.optional<ImageBatch>("background")
                val incomingRaw = inp.optional<Any>("bboxes")
                val rawW = inp.int("width", 0)
                val rawH = inp.int("height", 0)
                val coordSpace = inp.string("input_coord_space", "gemini_0_to_1000")
                val boxData = inp.string("box_data", """{"version":1,"boxes":[],"last_incoming":null}""")

                val bgW = bg?.width ?: 1024
                val bgH = bg?.height ?: 1024
                val wPx = max(64, if (rawW > 0) rawW else bgW)
                val hPx = max(64, if (rawH > 0) rawH else bgH)

                val (incomingSummary, incomingLabels) = extractIncomingSummaryAndLabels(incomingRaw)
                val incomingRegions = regionsFromIncoming(incomingRaw, wPx, hPx, coordSpace)
                val canonicalIncoming = canonicalize(incomingRegions)

                val parsed = parseBoxEditorData(boxData, wPx, hPx)
                val canonicalLast = canonicalize(parsed.lastIncoming ?: emptyList())

                val upstreamChanged = canonicalIncoming.isNotEmpty() && canonicalIncoming != canonicalLast
                val activeRegions = if (upstreamChanged || (canonicalIncoming.isNotEmpty() && parsed.boxes.isEmpty())) {
                    incomingRegions
                } else {
                    parsed.boxes.filter { it.included }
                }

                val preview = renderPreview(activeRegions, wPx, hPx, bg)
                val pixelBboxes = buildPixelBboxesJson(activeRegions, wPx, hPx)
                val elements = buildElementsJson(activeRegions)
                val summary = incomingSummary.ifBlank { parsed.summary }
                val labelsToUse = if (incomingLabels.size == activeRegions.size && incomingLabels.isNotEmpty()) {
                    incomingLabels
                } else {
                    activeRegions.map { it.label }
                }
                val mossPrompt = buildMossImageLayoutPrompt(
                    prompt = summary,
                    elements = elements,
                    width = wPx,
                    height = hPx,
                    itemLabels = labelsToUse,
                )

                val bgDesc = bg?.let { saveTempImage(it, "uc_bboxes_bg") }
                val uiPayload = buildJsonObject {
                    put("version", 1)
                    putJsonArray("dims") { add(wPx); add(hPx) }
                    if (bgDesc != null) put("background", bgDesc)
                    if (canonicalIncoming.isNotEmpty()) {
                        putJsonArray("input_regions") { canonicalIncoming.forEach { add(it) } }
                        put("upstream_changed", upstreamChanged)
                    }
                }
                val ui = buildJsonObject {
                    putJsonArray("uc_bounding_boxes_editor") { add(uiPayload) }
                }
                NodeResult(listOf(preview, pixelBboxes, elements, mossPrompt), ui = ui)
            }
        }

    fun all(): List<NodeDefinition> = listOf(
        buildCreateBoundingBoxesNode("UC_CreateBoundingBoxes", "Create Bounding Boxes (Nodes 1.0)"),
        buildCreateBoundingBoxesNode("CreateBoundingBoxesNodes1", "Create Bounding Boxes (Nodes 1.0)"),
        buildCreateBoundingBoxesNode("CreateBoundingBoxes", "Create Bounding Boxes"),

        quirkyNode("UC_MOSSImageBBoxConvert") {
            displayName = "MOSS-Image BBox Coordinate Convert"
            category = "utils/image"
            stringInput("prompt", default = "", multiline = true, dynamicPrompts = false)
            input("image", "IMAGE", required = false)
            input("elements", "ARRAY", required = false)
            intInput("width", default = 0, min = 0, max = 16384, step = 16)
            intInput("height", default = 0, min = 0, max = 16384, step = 16)
            comboInput("input_coord_space", listOf("gemini_0_to_1000", "moss_centered_pixels"), default = "gemini_0_to_1000")
            stringInput("character_boxes", default = "", required = false)
            output("moss_prompt", "STRING")
            execute { inp ->
                val prompt = inp.string("prompt", "")
                val image = inp.optional<ImageBatch>("image")
                val elements = inp.optional<JsonArray>("elements")
                val width = inp.int("width", 0)
                val height = inp.int("height", 0)
                val coordSpace = inp.string("input_coord_space", "gemini_0_to_1000")
                val charBoxes = inp.string("character_boxes", "")
                val out = buildMossImageLayoutPrompt(
                    prompt = prompt,
                    elements = elements,
                    width = width,
                    height = height,
                    image = image,
                    inputCoordSpace = coordSpace,
                    characterBoxes = charBoxes,
                )
                NodeResult(listOf(out))
            }
        },
    )
}
