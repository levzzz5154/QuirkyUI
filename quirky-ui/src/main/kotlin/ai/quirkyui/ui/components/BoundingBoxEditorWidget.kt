package ai.quirkyui.ui.components

import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.UiNode
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.*
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.*
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.*
import kotlinx.serialization.json.*
import kotlin.math.*

val BBOX_NODE_TYPES = setOf(
    "UC_CreateBoundingBoxes",
    "CreateBoundingBoxesNodes1",
    "CreateBoundingBoxes",
)

val BBOX_DEFAULT_COLORS = listOf(
    "#ff6b6b", "#4ecdc4", "#ffe66d", "#a29bfe",
    "#ff9f43", "#54a0ff", "#5f27cd", "#1dd1a1",
)

private val COLOR_PICKER_SWATCHES = listOf(
    "#ff6b6b", "#ff9f43", "#ffe66d", "#1dd1a1",
    "#4ecdc4", "#54a0ff", "#a29bfe", "#5f27cd",
    "#ff6bcb", "#ffffff", "#888888", "#222222",
)

data class UiBoxRegion(
    val x: Float,
    val y: Float,
    val w: Float,
    val h: Float,
    val type: String = "obj",     // "obj" | "text"
    val label: String = "object", // "object" | "character" | "text"
    val desc: String = "",
    val text: String = "",
    val palette: List<String> = emptyList(),
    val outlineColor: String = BBOX_DEFAULT_COLORS[0],
    val included: Boolean = true,
    val locked: Boolean = false,
)

data class UiBboxEditorData(
    val boxes: List<UiBoxRegion> = emptyList(),
    val lastIncoming: JsonArray? = null,
    val summary: String = "",
)

object BboxDataCodec {
    private fun round6(v: Float): Double = round(v.toDouble() * 1e6) / 1e6

    fun normalize(box: UiBoxRegion, index: Int): UiBoxRegion {
        var rx = if (box.x.isFinite()) box.x else 0.25f
        var ry = if (box.y.isFinite()) box.y else 0.25f
        var rw = if (box.w.isFinite()) box.w else 0.35f
        var rh = if (box.h.isFinite()) box.h else 0.35f
        if (rw < 0f) { rx += rw; rw = -rw }
        if (rh < 0f) { ry += rh; rh = -rh }
        val x = rx.coerceIn(0f, 0.99f)
        val y = ry.coerceIn(0f, 0.99f)
        val w = rw.coerceIn(0.01f, (1f - x).coerceAtLeast(0.01f))
        val h = rh.coerceIn(0.01f, (1f - y).coerceAtLeast(0.01f))
        val type = if (box.type.lowercase() == "text") "text" else "obj"
        val label = when {
            type == "text" -> "text"
            box.label.lowercase() == "character" -> "character"
            else -> "object"
        }
        val pal = box.palette.mapNotNull { normalizeHex(it) }.take(5)
        val outline = normalizeHex(box.outlineColor)
            ?: pal.firstOrNull()
            ?: BBOX_DEFAULT_COLORS[index % BBOX_DEFAULT_COLORS.size]
        return box.copy(
            x = round6(x).toFloat(),
            y = round6(y).toFloat(),
            w = round6(w).toFloat(),
            h = round6(h).toFloat(),
            type = type,
            label = label,
            text = if (type == "text") box.text else "",
            palette = pal,
            outlineColor = outline,
        )
    }

    fun normalizeHex(raw: String?): String? {
        val t = raw?.trim().orEmpty()
        return when {
            t.matches(Regex("^#[0-9a-fA-F]{6}$")) -> t.lowercase()
            t.matches(Regex("^[0-9a-fA-F]{6}$")) -> "#${t.lowercase()}"
            else -> null
        }
    }

    fun nextOutlineColor(boxes: List<UiBoxRegion>): String {
        val used = boxes.mapNotNull { (it.palette.firstOrNull() ?: it.outlineColor).lowercase().ifBlank { null } }.toSet()
        for (c in BBOX_DEFAULT_COLORS) {
            if (c.lowercase() !in used) return c
        }
        return BBOX_DEFAULT_COLORS[boxes.size % BBOX_DEFAULT_COLORS.size]
    }

    fun parse(raw: String?, canvasWidth: Int = 1024, canvasHeight: Int = 1024): UiBboxEditorData {
        val text = raw?.trim().orEmpty()
        if (text.isEmpty()) return UiBboxEditorData()
        val root = runCatching { Json.parseToJsonElement(text) }.getOrNull() ?: return UiBboxEditorData()
        val boxesArr: JsonArray?
        val lastInc: JsonArray?
        var summary = ""
        when (root) {
            is JsonObject -> {
                boxesArr = root["boxes"] as? JsonArray
                lastInc = root["last_incoming"] as? JsonArray
                summary = (root["summary"] as? JsonPrimitive)?.contentOrNull ?: ""
            }
            is JsonArray -> {
                boxesArr = root
                lastInc = null
            }
            else -> return UiBboxEditorData()
        }
        val cw = canvasWidth.coerceAtLeast(1).toFloat()
        val ch = canvasHeight.coerceAtLeast(1).toFloat()
        val boxes = (boxesArr ?: emptyList()).mapIndexedNotNull { idx, el ->
            val o = el as? JsonObject ?: return@mapIndexedNotNull null
            val meta = o["metadata"] as? JsonObject
            val rawX = (o["x"] as? JsonPrimitive)?.floatOrNull ?: 0.2f
            val rawY = (o["y"] as? JsonPrimitive)?.floatOrNull ?: 0.2f
            val hasPixelDims = o["w"] == null && o["width"] != null
            val rawW = (o["w"] as? JsonPrimitive)?.floatOrNull
                ?: (o["width"] as? JsonPrimitive)?.floatOrNull
                ?: 0.35f
            val rawH = (o["h"] as? JsonPrimitive)?.floatOrNull
                ?: (o["height"] as? JsonPrimitive)?.floatOrNull
                ?: 0.35f
            val isPixelCoords = hasPixelDims || rawX > 1f || rawY > 1f || rawW > 1f || rawH > 1f
            val x = if (isPixelCoords) rawX / cw else rawX
            val y = if (isPixelCoords) rawY / ch else rawY
            val w = if (isPixelCoords) rawW / cw else rawW
            val h = if (isPixelCoords) rawH / ch else rawH
            val type = (o["type"] as? JsonPrimitive)?.contentOrNull
                ?: (meta?.get("type") as? JsonPrimitive)?.contentOrNull
                ?: "obj"
            val label = (o["label"] as? JsonPrimitive)?.contentOrNull
                ?: (meta?.get("label") as? JsonPrimitive)?.contentOrNull
                ?: if (type == "text") "text" else "object"
            val desc = (o["desc"] as? JsonPrimitive)?.contentOrNull
                ?: (meta?.get("desc") as? JsonPrimitive)?.contentOrNull
                ?: ""
            val txt = (o["text"] as? JsonPrimitive)?.contentOrNull
                ?: (meta?.get("text") as? JsonPrimitive)?.contentOrNull
                ?: ""
            val pal = (o["palette"] as? JsonArray
                ?: o["color_palette"] as? JsonArray
                ?: meta?.get("palette") as? JsonArray
                ?: meta?.get("color_palette") as? JsonArray)
                ?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
                ?: emptyList()
            val outline = (o["outline_color"] as? JsonPrimitive)?.contentOrNull
                ?: (meta?.get("outline_color") as? JsonPrimitive)?.contentOrNull
                ?: ""
            val included = (o["included"] as? JsonPrimitive)?.booleanOrNull ?: true
            val locked = (o["locked"] as? JsonPrimitive)?.booleanOrNull ?: false
            normalize(
                UiBoxRegion(x, y, w, h, type, label, desc, txt, pal, outline, included, locked),
                idx,
            )
        }
        return UiBboxEditorData(boxes = boxes, lastIncoming = lastInc, summary = summary)
    }

    fun serialize(data: UiBboxEditorData): String {
        val obj = buildJsonObject {
            put("version", 1)
            putJsonArray("boxes") {
                data.boxes.forEachIndexed { idx, raw ->
                    val b = normalize(raw, idx)
                    add(buildJsonObject {
                        put("x", round6(b.x))
                        put("y", round6(b.y))
                        put("w", round6(b.w))
                        put("h", round6(b.h))
                        put("type", b.type)
                        if (b.label != "object" && b.type != "text") {
                            put("label", b.label)
                        }
                        put("desc", b.desc)
                        put("text", b.text)
                        putJsonArray("palette") { b.palette.forEach { add(it) } }
                        put("outline_color", b.outlineColor)
                        put("included", b.included)
                        put("locked", b.locked)
                    })
                }
            }
            if (data.lastIncoming != null) put("last_incoming", data.lastIncoming)
            else put("last_incoming", JsonNull)
            if (data.summary.isNotBlank()) put("summary", data.summary)
        }
        return Json.encodeToString(JsonObject.serializer(), obj)
    }

    fun moveBox(box: UiBoxRegion, dx: Float, dy: Float): UiBoxRegion {
        val nx = (box.x + dx).coerceIn(0f, (1f - box.w).coerceAtLeast(0f))
        val ny = (box.y + dy).coerceIn(0f, (1f - box.h).coerceAtLeast(0f))
        return box.copy(x = round6(nx).toFloat(), y = round6(ny).toFloat())
    }

    fun resizeBox(box: UiBoxRegion, handle: String, dx: Float, dy: Float, minSize: Float = 0.02f): UiBoxRegion {
        var left = box.x
        var top = box.y
        var right = box.x + box.w
        var bottom = box.y + box.h
        if ('w' in handle) left = (left + dx).coerceIn(0f, (right - minSize).coerceAtLeast(0f))
        if ('e' in handle) right = (right + dx).coerceIn((left + minSize).coerceAtMost(1f), 1f)
        if ('n' in handle) top = (top + dy).coerceIn(0f, (bottom - minSize).coerceAtLeast(0f))
        if ('s' in handle) bottom = (bottom + dy).coerceIn((top + minSize).coerceAtMost(1f), 1f)
        return box.copy(
            x = round6(left).toFloat(),
            y = round6(top).toFloat(),
            w = round6(right - left).toFloat(),
            h = round6(bottom - top).toFloat(),
        )
    }

    fun drawBox(startX: Float, startY: Float, endX: Float, endY: Float, index: Int, outlineColor: String): UiBoxRegion {
        val x1 = min(startX, endX).coerceIn(0f, 1f)
        val y1 = min(startY, endY).coerceIn(0f, 1f)
        val x2 = max(startX, endX).coerceIn(0f, 1f)
        val y2 = max(startY, endY).coerceIn(0f, 1f)
        val w = max(0.02f, min(1f - x1, x2 - x1))
        val h = max(0.02f, min(1f - y1, y2 - y1))
        return normalize(UiBoxRegion(x = x1, y = y1, w = w, h = h, outlineColor = outlineColor), index)
    }
}

private data class StageView(val x: Float, val y: Float, val w: Float, val h: Float)

private enum class GestureAction { DRAW, MOVE, RESIZE }

private data class ActiveBboxGesture(
    val action: GestureAction,
    val index: Int,
    val handle: String = "",
    val startNorm: Offset,
    val startBox: UiBoxRegion,
)

/**
 * Computes the dynamic world height needed for the embedded Bounding Box Editor
 * (stage + toolbar + summary + caption + visible box rows).
 */
fun computeBboxEditorWorldHeight(nodeWidth: Float, boxCount: Int): Float {
    val stageH = ((nodeWidth - 20f).coerceAtLeast(280f) * 0.62f).coerceIn(220f, 320f)
    val visibleRows = boxCount.coerceIn(1, 5)
    val listH = if (boxCount == 0) 40f else (visibleRows * 31f + 10f)
    // stage + toolbar(28) + summary(24) + caption(16) + list + gaps/padding(42)
    return stageH + 28f + 24f + 16f + listH + 42f
}

/**
 * Follows an input slot upstream through passthrough (`Reroute` / bypassed) nodes to its producing `(node, outputSlot)`.
 */
internal fun resolveUpstreamLinkOrigin(
    node: UiNode,
    inputName: String,
    state: GraphEditorState,
): Pair<UiNode, Int>? {
    var curLinkId = node.inputs.firstOrNull { it.name == inputName }?.linkId ?: return null
    val visited = mutableSetOf<Int>()
    while (visited.add(curLinkId)) {
        val link = state.links.firstOrNull { it.id == curLinkId } ?: return null
        val origin = state.nodes.firstOrNull { it.id == link.originId } ?: return null
        if (origin.mode == 2) return null // Muted
        if (origin.type == "Reroute" || origin.mode == 4) {
            val outType = origin.outputs.getOrNull(link.originSlot)?.type
            val passIn = origin.inputs.firstOrNull { inp ->
                inp.linkId != null && (outType == null || outType == "*" || inp.type == outType)
            } ?: origin.inputs.firstOrNull { it.linkId != null }
            curLinkId = passIn?.linkId ?: return null
            continue
        }
        return origin to link.originSlot
    }
    return null
}

/**
 * Resolves an upstream `ImageBitmap` connected to [inputName] (following `Reroute` / bypassed nodes).
 */
internal fun resolveUpstreamImageBitmap(
    node: UiNode,
    inputName: String,
    state: GraphEditorState,
): ImageBitmap? {
    val (origin, _) = resolveUpstreamLinkOrigin(node, inputName, state) ?: return null
    return origin.livePreview ?: origin.previewImages.lastOrNull()
}

/**
 * Best-effort static/live resolution of a linked integer input (`width` / `height`) before backend execution.
 * Supports `GetImageSize`, `GetImageSizeAndCount`, `Image or Latent Size (rgthree)`, and primitive int nodes.
 */
internal fun resolveLinkedIntInput(
    node: UiNode,
    inputName: String,
    state: GraphEditorState,
): Int? {
    val (origin, outSlot) = resolveUpstreamLinkOrigin(node, inputName, state) ?: return null
    val outName = origin.outputs.getOrNull(outSlot)?.name?.lowercase()
    return when (origin.type) {
        "GetImageSize", "GetImageSizeAndCount", "Image or Latent Size (rgthree)" -> {
            val imgInputName = when {
                origin.inputs.any { it.name == "image" } -> "image"
                origin.inputs.any { it.name == "input" } -> "input"
                else -> origin.inputs.firstOrNull()?.name ?: return null
            }
            val bmp = resolveUpstreamImageBitmap(origin, imgInputName, state) ?: return null
            when {
                outName == "width" || (origin.type == "GetImageSize" && outSlot == 0) ||
                    (origin.type == "GetImageSizeAndCount" && outSlot == 1) -> bmp.width
                outName == "height" || (origin.type == "GetImageSize" && outSlot == 1) ||
                    (origin.type == "GetImageSizeAndCount" && outSlot == 2) -> bmp.height
                else -> null
            }
        }
        "PrimitiveInt", "INTConstant", "PrimitiveNode", "Int", "INT" -> {
            origin.widgets.firstOrNull { it.name == "value" }?.value?.toIntOrNull()
                ?: origin.widgets.firstOrNull { it.type == "INT" }?.value?.toIntOrNull()
        }
        else -> null
    }
}

/**
 * Resolves the effective `(width, height)` canvas dimensions for a Bounding Box Editor node.
 *
 * When `width` or `height` is linked as an input slot, the stale hidden widget value is ignored in favor of:
 * 1. Live upstream linked int resolution (e.g., `GetImageSize` -> `LoadImage`, `PrimitiveInt`),
 * 2. Last backend-executed `node.bboxDims`,
 * 3. Connected/server `bgBitmap` dimensions,
 * 4. Default `1024`.
 *
 * When unlinked, an explicit positive widget value takes priority (matching backend `if (rawW > 0) rawW else bgW`).
 */
internal fun resolveBboxCanvasDims(
    node: UiNode,
    state: GraphEditorState,
    bgBitmap: ImageBitmap? = resolveUpstreamImageBitmap(node, "background", state) ?: node.bboxBackgroundBitmap,
): Pair<Int, Int> {
    val widthWidget = node.widgets.firstOrNull { it.name == "width" }
    val heightWidget = node.widgets.firstOrNull { it.name == "height" }
    val widthLinked = node.inputs.firstOrNull { it.name == "width" }?.linkId != null
    val heightLinked = node.inputs.firstOrNull { it.name == "height" }?.linkId != null

    val dimsW = if (widthLinked) {
        val linkedW = resolveLinkedIntInput(node, "width", state)?.takeIf { it > 0 }
        linkedW
            ?: node.bboxDims?.first?.takeIf { it > 0 }
            ?: bgBitmap?.width?.takeIf { it > 0 }
            ?: 1024
    } else {
        val wWidgetVal = widthWidget?.value?.toIntOrNull() ?: 0
        when {
            wWidgetVal > 0 -> wWidgetVal
            bgBitmap != null && bgBitmap.width > 0 -> bgBitmap.width
            node.bboxDims != null && node.bboxDims!!.first > 0 -> node.bboxDims!!.first
            else -> 1024
        }
    }.coerceAtLeast(64)

    val dimsH = if (heightLinked) {
        val linkedH = resolveLinkedIntInput(node, "height", state)?.takeIf { it > 0 }
        linkedH
            ?: node.bboxDims?.second?.takeIf { it > 0 }
            ?: bgBitmap?.height?.takeIf { it > 0 }
            ?: 1024
    } else {
        val hWidgetVal = heightWidget?.value?.toIntOrNull() ?: 0
        when {
            hWidgetVal > 0 -> hWidgetVal
            bgBitmap != null && bgBitmap.height > 0 -> bgBitmap.height
            node.bboxDims != null && node.bboxDims!!.second > 0 -> node.bboxDims!!.second
            else -> 1024
        }
    }.coerceAtLeast(64)

    return dimsW to dimsH
}

/**
 * Interactive Compose/Skia port of Silveroxides' `ComfyUI-UtilsCollection` Nodes 1.0 Bounding Box Editor.
 * Embedded directly inside `UC_CreateBoundingBoxes` / `CreateBoundingBoxesNodes1` / `CreateBoundingBoxes` nodes!
 */
@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun BoundingBoxEditorWidget(
    node: UiNode,
    state: GraphEditorState,
    density: Density,
    modifier: Modifier = Modifier,
) {
    fun Float.wDp(): Dp = with(density) { this@wDp.toDp() }
    fun Float.wSp(): TextUnit = with(density) { this@wSp.toSp() }

    val boxDataWidget = node.widgets.firstOrNull { it.name == "box_data" } ?: return

    // Resolve background image from upstream connected node OR server-provided background
    val bgBitmap: ImageBitmap? = resolveUpstreamImageBitmap(node, "background", state) ?: node.bboxBackgroundBitmap
    val (dimsW, dimsH) = resolveBboxCanvasDims(node, state, bgBitmap)

    // Parse & sync with widget value (supports external updates from loaded workflow / upstream bboxes!)
    var editorData by remember(node.id) { mutableStateOf(BboxDataCodec.parse(boxDataWidget.value, dimsW, dimsH)) }
    var lastSyncedJson by remember(node.id) { mutableStateOf(boxDataWidget.value) }
    if (boxDataWidget.value != lastSyncedJson) {
        lastSyncedJson = boxDataWidget.value
        editorData = BboxDataCodec.parse(boxDataWidget.value, dimsW, dimsH)
    }

    var selectedIndex by remember(node.id) { mutableStateOf(if (editorData.boxes.isNotEmpty()) 0 else -1) }
    var colorPickerBoxIndex by remember(node.id) { mutableStateOf(-1) }
    var hexDraft by remember(node.id) { mutableStateOf("") }
    var shiftHeld by remember(node.id) { mutableStateOf(false) }

    val textMeasurer = rememberTextMeasurer()

    fun commit(next: UiBboxEditorData) {
        editorData = next
        val serialized = BboxDataCodec.serialize(next)
        lastSyncedJson = serialized
        boxDataWidget.value = serialized
        if (selectedIndex >= next.boxes.size) {
            selectedIndex = next.boxes.lastIndex
        }
        if (colorPickerBoxIndex >= next.boxes.size) {
            colorPickerBoxIndex = -1
        }
        node.height = max(node.height, state.computeNodeMinHeight(node))
    }

    val latestData by rememberUpdatedState(editorData)
    val latestSelected by rememberUpdatedState(selectedIndex)
    val latestShift by rememberUpdatedState(shiftHeld)

    fun computeView(stageW: Float, stageH: Float): StageView {
        val pad = 8f
        val availW = max(1f, stageW - pad * 2f)
        val availH = max(1f, stageH - pad * 2f)
        val scale = min(availW / dimsW.toFloat(), availH / dimsH.toFloat())
        val vw = dimsW * scale
        val vh = dimsH * scale
        return StageView((stageW - vw) * 0.5f, (stageH - vh) * 0.5f, vw, vh)
    }

    fun handlesFor(box: UiBoxRegion, view: StageView): Map<String, Offset> {
        val rx = view.x + box.x * view.w
        val ry = view.y + box.y * view.h
        val rw = box.w * view.w
        val rh = box.h * view.h
        val cx = rx + rw * 0.5f
        val cy = ry + rh * 0.5f
        return linkedMapOf(
            "nw" to Offset(rx, ry),
            "n" to Offset(cx, ry),
            "ne" to Offset(rx + rw, ry),
            "e" to Offset(rx + rw, cy),
            "se" to Offset(rx + rw, ry + rh),
            "s" to Offset(cx, ry + rh),
            "sw" to Offset(rx, ry + rh),
            "w" to Offset(rx, cy),
        )
    }

    Column(
        verticalArrangement = Arrangement.spacedBy(5f.wDp()),
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 6f.wDp(), vertical = 4f.wDp()),
    ) {
        // ---- 1. Interactive Skia Bounding Box Canvas Stage ----
        val stageHeightWorld = ((node.width - 20f).coerceAtLeast(280f) *
            (dimsH.toFloat() / dimsW.toFloat()).coerceIn(0.45f, 0.72f)).coerceIn(220f, 320f)
        val clampedStageH = stageHeightWorld

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(clampedStageH.wDp())
                .clip(RoundedCornerShape(5f.wDp()))
                .background(Color(0xFF17191D))
                .border(1f.wDp(), Color(0x33FFFFFF), RoundedCornerShape(5f.wDp()))
                .onPointerEvent(PointerEventType.Press) { e ->
                    shiftHeld = e.keyboardModifiers.isShiftPressed
                    e.changes.forEach { it.consume() }
                }
                .onPointerEvent(PointerEventType.Move) { e ->
                    shiftHeld = e.keyboardModifiers.isShiftPressed
                }
                .pointerInput(node.id, dimsW, dimsH) {
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        down.consume()
                        val view = computeView(size.width.toFloat(), size.height.toFloat())
                        val cPt = down.position
                        val nPt = Offset(
                            (cPt.x - view.x) / max(1f, view.w),
                            (cPt.y - view.y) / max(1f, view.h),
                        )

                        val curData = latestData
                        val curSel = latestSelected
                        var gesture: ActiveBboxGesture? = null

                        // 1) Check 8 resize handles of selected unlocked box
                        if (!latestShift && curSel in curData.boxes.indices) {
                            val b = curData.boxes[curSel]
                            if (b.included && !b.locked) {
                                for ((hName, hPt) in handlesFor(b, view)) {
                                    if ((cPt - hPt).getDistance() <= 11f) {
                                        gesture = ActiveBboxGesture(GestureAction.RESIZE, curSel, hName, nPt, b)
                                        break
                                    }
                                }
                            }
                        }

                        // 2) Hit-test topmost unlocked included box for move
                        if (gesture == null && !latestShift) {
                            val hitIdx = curData.boxes.indices.reversed().firstOrNull { idx ->
                                val b = curData.boxes[idx]
                                b.included && !b.locked &&
                                    nPt.x >= b.x && nPt.x <= b.x + b.w &&
                                    nPt.y >= b.y && nPt.y <= b.y + b.h
                            } ?: -1
                            if (hitIdx >= 0) {
                                selectedIndex = hitIdx
                                gesture = ActiveBboxGesture(GestureAction.MOVE, hitIdx, "", nPt, curData.boxes[hitIdx])
                            }
                        }

                        // 3) Draw a new box if click started inside canvas bounds
                        if (gesture == null && nPt.x in 0f..1f && nPt.y in 0f..1f) {
                            val newIdx = curData.boxes.size
                            val color = BboxDataCodec.nextOutlineColor(curData.boxes)
                            val newBox = BboxDataCodec.drawBox(nPt.x, nPt.y, nPt.x, nPt.y, newIdx, color)
                            val updated = curData.copy(boxes = curData.boxes + newBox)
                            selectedIndex = newIdx
                            commit(updated)
                            gesture = ActiveBboxGesture(GestureAction.DRAW, newIdx, "", nPt, newBox)
                        }

                        if (gesture == null) return@awaitEachGesture

                        // Track drag until pointer release
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) {
                                change.consume()
                                break
                            }
                            change.consume()
                            val curPt = change.position
                            val curNorm = Offset(
                                (curPt.x - view.x) / max(1f, view.w),
                                (curPt.y - view.y) / max(1f, view.h),
                            )
                            val dx = curNorm.x - gesture.startNorm.x
                            val dy = curNorm.y - gesture.startNorm.y
                            val dataNow = latestData
                            if (gesture.index !in dataNow.boxes.indices) break

                            val nextBox = when (gesture.action) {
                                GestureAction.MOVE -> BboxDataCodec.moveBox(gesture.startBox, dx, dy)
                                GestureAction.RESIZE -> BboxDataCodec.resizeBox(gesture.startBox, gesture.handle, dx, dy)
                                GestureAction.DRAW -> {
                                    val drawn = BboxDataCodec.drawBox(
                                        gesture.startNorm.x, gesture.startNorm.y,
                                        curNorm.x, curNorm.y,
                                        gesture.index,
                                        gesture.startBox.outlineColor,
                                    )
                                    gesture.startBox.copy(x = drawn.x, y = drawn.y, w = drawn.w, h = drawn.h)
                                }
                            }
                            val nextList = dataNow.boxes.toMutableList()
                            nextList[gesture.index] = nextBox
                            commit(dataNow.copy(boxes = nextList))
                        }
                    }
                },
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val view = computeView(size.width, size.height)

                // Background image or dark grid canvas
                if (bgBitmap != null) {
                    drawImage(
                        image = bgBitmap,
                        dstOffset = IntOffset(view.x.roundToInt(), view.y.roundToInt()),
                        dstSize = IntSize(max(1, view.w.roundToInt()), max(1, view.h.roundToInt())),
                    )
                    drawRect(Color(0x59000000), Offset(view.x, view.y), Size(view.w, view.h))
                } else {
                    drawRect(Color(0xFF22262E), Offset(view.x, view.y), Size(view.w, view.h))
                    for (i in 1..3) {
                        val gx = view.x + view.w * (i / 4f)
                        val gy = view.y + view.h * (i / 4f)
                        drawLine(Color(0x12FFFFFF), Offset(gx, view.y), Offset(gx, view.y + view.h), 1f)
                        drawLine(Color(0x12FFFFFF), Offset(view.x, gy), Offset(view.x + view.w, gy), 1f)
                    }
                }

                // Canvas border
                drawRect(
                    color = Color(0x8CFFFFFF),
                    topLeft = Offset(view.x, view.y),
                    size = Size(view.w, view.h),
                    style = Stroke(1.5f),
                )

                // Draw boxes back -> front
                editorData.boxes.forEachIndexed { idx, box ->
                    if (!box.included) return@forEachIndexed
                    val rx = view.x + box.x * view.w
                    val ry = view.y + box.y * view.h
                    val rw = box.w * view.w
                    val rh = box.h * view.h
                    val selected = idx == selectedIndex
                    val hex = box.palette.firstOrNull() ?: box.outlineColor
                    val col = LiteGraphTheme.parseHexColor(hex, Color(0xFFFF6B6B))

                    drawRect(col.copy(alpha = if (selected) 0.22f else 0.11f), Offset(rx, ry), Size(rw, rh))
                    drawRect(col, Offset(rx, ry), Size(rw, rh), style = Stroke(if (selected) 2.5f else 1.75f))

                    // Top color swatch indicator if custom palette color is active
                    if (box.palette.isNotEmpty() && rw > 4f) {
                        val sh = 4f
                        val seg = rw / box.palette.size
                        box.palette.forEachIndexed { p, pHex ->
                            val pc = LiteGraphTheme.parseHexColor(pHex, col)
                            drawRect(pc, Offset(rx + p * seg, ry), Size(seg, sh))
                        }
                    }

                    // Tag badge + wrapped label text via Compose TextMeasurer (crisp across all platforms!)
                    val tag = buildString {
                        append((idx + 1).toString().padStart(2, '0'))
                        if (box.type == "text") append(" T")
                        else if (box.label == "character") append(" C")
                    }
                    val lum = 0.299f * col.red + 0.587f * col.green + 0.114f * col.blue
                    val tagTextCol = if (lum > 0.55f) Color(0xFF111111) else Color.White
                    val tagLayout = textMeasurer.measure(
                        text = tag,
                        style = TextStyle(color = tagTextCol, fontSize = 10f.wSp(), fontWeight = FontWeight.Bold),
                        maxLines = 1,
                    )
                    val tagW = min(rw, tagLayout.size.width.toFloat() + 8f)
                    val tagH = min(rh, tagLayout.size.height.toFloat() + 4f)
                    val swatchOffset = if (box.palette.isNotEmpty() && rw > 4f) 4f else 0f
                    drawRect(col, Offset(rx, ry + swatchOffset), Size(tagW, tagH))

                    clipRect(rx, ry, rx + rw, ry + rh) {
                        if (rw > 12f && rh > 12f) {
                            drawText(
                                textLayoutResult = tagLayout,
                                topLeft = Offset(rx + 4f, ry + swatchOffset + 2f),
                            )
                        }
                        val labelStr = if (box.type == "text" && box.text.isNotEmpty()) {
                            "\"${box.text}\"" + if (box.desc.isNotEmpty()) " — ${box.desc}" else ""
                        } else box.desc
                        val availW = (rw - 10f).roundToInt()
                        val availH = (rh - tagH - swatchOffset - 6f).roundToInt()
                        if (labelStr.isNotEmpty() && availW > 18 && availH > 12) {
                            val labelLayout = textMeasurer.measure(
                                text = labelStr,
                                style = TextStyle(
                                    color = Color.White,
                                    fontSize = 10.5f.wSp(),
                                    lineHeight = 13f.wSp(),
                                    shadow = Shadow(color = Color(0xE0000000), offset = Offset(1f, 1f), blurRadius = 2.5f),
                                ),
                                overflow = TextOverflow.Ellipsis,
                                constraints = Constraints(maxWidth = availW, maxHeight = availH),
                            )
                            drawText(
                                textLayoutResult = labelLayout,
                                topLeft = Offset(rx + 5f, ry + swatchOffset + tagH + 3f),
                            )
                        }
                    }
                }

                // Draw 8 resize handles on selected unlocked included box
                if (selectedIndex in editorData.boxes.indices) {
                    val selBox = editorData.boxes[selectedIndex]
                    if (selBox.included && !selBox.locked) {
                        for (pt in handlesFor(selBox, view).values) {
                            drawRect(Color(0xFF111111), Offset(pt.x - 4.5f, pt.y - 4.5f), Size(9f, 9f))
                            drawRect(Color.White, Offset(pt.x - 3f, pt.y - 3f), Size(6f, 6f))
                        }
                    }
                }
            }

            // Status overlay bar (bottom-left)
            val activeCount = editorData.boxes.count { it.included }
            Text(
                text = "$activeCount box${if (activeCount == 1) "" else "es"} (${dimsW}×${dimsH}) • drag to draw • Shift+drag over boxes",
                color = Color(0xEEFFFFFF),
                fontSize = 9.5f.wSp(),
                lineHeight = 11f.wSp(),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(5f.wDp())
                    .clip(RoundedCornerShape(3f.wDp()))
                    .background(Color(0xAA000000))
                    .padding(horizontal = 5f.wDp(), vertical = 2f.wDp()),
            )
        }

        // ---- 2. Toolbar (+ Obj / + Char / + Text / Dup / Del / Clear) ----
        Row(
            horizontalArrangement = Arrangement.spacedBy(4f.wDp()),
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(4f.wDp()))
                .background(Color(0x2E000000))
                .border(1f.wDp(), Color(0x29FFFFFF), RoundedCornerShape(4f.wDp()))
                .padding(horizontal = 5f.wDp(), vertical = 3f.wDp()),
        ) {
            fun addNewBox(type: String, label: String) {
                val idx = editorData.boxes.size
                val off = (idx % 5) * 0.04f
                val nb = BboxDataCodec.normalize(
                    UiBoxRegion(
                        x = min(0.65f, 0.2f + off),
                        y = min(0.65f, 0.2f + off),
                        w = 0.35f,
                        h = 0.35f,
                        type = type,
                        label = label,
                        outlineColor = BboxDataCodec.nextOutlineColor(editorData.boxes),
                    ),
                    idx,
                )
                selectedIndex = idx
                commit(editorData.copy(boxes = editorData.boxes + nb))
            }

            BboxToolButton("+ Object", density) { addNewBox("obj", "object") }
            BboxToolButton("+ Char", density) { addNewBox("obj", "character") }
            BboxToolButton("+ Text", density) { addNewBox("text", "text") }

            val hasSel = selectedIndex in editorData.boxes.indices
            BboxToolButton("Dup", density, enabled = hasSel) {
                val src = editorData.boxes[selectedIndex]
                val copy = BboxDataCodec.normalize(
                    src.copy(
                        x = min(1f - src.w, src.x + 0.04f),
                        y = min(1f - src.h, src.y + 0.04f),
                        outlineColor = if (src.palette.isNotEmpty()) src.outlineColor else BboxDataCodec.nextOutlineColor(editorData.boxes),
                        locked = false,
                    ),
                    editorData.boxes.size,
                )
                val next = editorData.boxes.toMutableList()
                next.add(selectedIndex + 1, copy)
                selectedIndex += 1
                commit(editorData.copy(boxes = next))
            }
            BboxToolButton("Del", density, enabled = hasSel) {
                val next = editorData.boxes.toMutableList()
                next.removeAt(selectedIndex)
                selectedIndex = min(selectedIndex, next.lastIndex)
                commit(editorData.copy(boxes = next))
            }
            BboxToolButton("Clear", density, enabled = editorData.boxes.isNotEmpty()) {
                selectedIndex = -1
                colorPickerBoxIndex = -1
                commit(editorData.copy(boxes = emptyList()))
            }
        }

        // ---- 3. Scene Summary Row (MOSS summary.caption) ----
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5f.wDp()),
            modifier = Modifier
                .fillMaxWidth()
                .height(24f.wDp())
                .clip(RoundedCornerShape(4f.wDp()))
                .background(Color(0x40000000))
                .border(1f.wDp(), Color(0x26FFFFFF), RoundedCornerShape(4f.wDp()))
                .padding(horizontal = 6f.wDp()),
        ) {
            Text(
                text = "Summary",
                color = LiteGraphTheme.TextSecondary,
                fontSize = 10f.wSp(),
                fontWeight = FontWeight.Medium,
            )
            Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                if (editorData.summary.isEmpty()) {
                    Text(
                        text = "Optional scene summary for MOSS layout JSON...",
                        color = Color(0x66FFFFFF),
                        fontSize = 10f.wSp(),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                BasicTextField(
                    value = editorData.summary,
                    onValueChange = { commit(editorData.copy(summary = it)) },
                    singleLine = true,
                    textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 10.5f.wSp()),
                    cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                    modifier = Modifier
                        .fillMaxWidth()
                        .onFocusChanged { state.isTextInputFocused = it.isFocused },
                )
            }
        }

        // ---- 4. Inline Color Picker Strip (when user clicks a row's swatch) ----
        if (colorPickerBoxIndex in editorData.boxes.indices) {
            val cIdx = colorPickerBoxIndex
            val targetBox = editorData.boxes[cIdx]
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4f.wDp()),
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(4f.wDp()))
                    .background(Color(0xFF1A1D24))
                    .border(1f.wDp(), Color(0x6665C9FF), RoundedCornerShape(4f.wDp()))
                    .padding(horizontal = 6f.wDp(), vertical = 4f.wDp()),
            ) {
                Text(
                    "Color #${cIdx + 1}",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 9.5f.wSp(),
                    fontWeight = FontWeight.SemiBold,
                )
                for (hex in COLOR_PICKER_SWATCHES) {
                    val c = LiteGraphTheme.parseHexColor(hex, Color.White)
                    val active = targetBox.palette.firstOrNull()?.equals(hex, ignoreCase = true) == true
                    Box(
                        modifier = Modifier
                            .size(15f.wDp())
                            .clip(RoundedCornerShape(3f.wDp()))
                            .background(c)
                            .border(
                                width = if (active) 1.5f.wDp() else 0.7f.wDp(),
                                color = if (active) Color.White else Color(0x55FFFFFF),
                                shape = RoundedCornerShape(3f.wDp()),
                            )
                            .clickable {
                                val next = editorData.boxes.toMutableList()
                                val rest = targetBox.palette.drop(1)
                                next[cIdx] = targetBox.copy(palette = listOf(hex) + rest, outlineColor = hex)
                                hexDraft = hex
                                commit(editorData.copy(boxes = next))
                            },
                    )
                }
                BasicTextField(
                    value = hexDraft,
                    onValueChange = { v ->
                        hexDraft = v
                        BboxDataCodec.normalizeHex(v)?.let { valid ->
                            val next = editorData.boxes.toMutableList()
                            val rest = targetBox.palette.drop(1)
                            next[cIdx] = targetBox.copy(palette = listOf(valid) + rest, outlineColor = valid)
                            commit(editorData.copy(boxes = next))
                        }
                    },
                    singleLine = true,
                    textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 10f.wSp(), fontFamily = FontFamily.Monospace),
                    cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                    modifier = Modifier
                        .width(56f.wDp())
                        .clip(RoundedCornerShape(3f.wDp()))
                        .background(Color(0xFF101216))
                        .border(1f.wDp(), Color(0x33FFFFFF), RoundedCornerShape(3f.wDp()))
                        .padding(horizontal = 4f.wDp(), vertical = 2f.wDp())
                        .onFocusChanged { state.isTextInputFocused = it.isFocused },
                )
                BboxToolButton("Clear", density) {
                    val next = editorData.boxes.toMutableList()
                    next[cIdx] = targetBox.copy(palette = emptyList())
                    commit(editorData.copy(boxes = next))
                    colorPickerBoxIndex = -1
                }
                BboxToolButton("✕", density) { colorPickerBoxIndex = -1 }
            }
        }

        // ---- 5. Box Layer List (back -> front) ----
        Text(
            text = "Boxes (back → front • <obj_1>, <obj_2>, … • outputs MOSS layout JSON)",
            color = LiteGraphTheme.TextSecondary,
            fontSize = 9.5f.wSp(),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )

        val listScroll = rememberScrollState()
        Column(
            verticalArrangement = Arrangement.spacedBy(3f.wDp()),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 38f.wDp(), max = 165f.wDp())
                .clip(RoundedCornerShape(4f.wDp()))
                .background(Color(0x2E000000))
                .border(1f.wDp(), Color(0x29FFFFFF), RoundedCornerShape(4f.wDp()))
                .verticalScroll(listScroll)
                .padding(3f.wDp()),
        ) {
            if (editorData.boxes.isEmpty()) {
                Text(
                    text = "No bounding boxes yet — drag on the canvas above or click + Object / + Char / + Text.",
                    color = Color(0xAAFFFFFF),
                    fontSize = 10f.wSp(),
                    modifier = Modifier.fillMaxWidth().padding(6f.wDp()),
                )
            } else {
                editorData.boxes.forEachIndexed { idx, box ->
                    val selected = idx == selectedIndex
                    val hasPalette = box.palette.isNotEmpty()
                    val displayHex = box.palette.firstOrNull() ?: box.outlineColor
                    val displayCol = LiteGraphTheme.parseHexColor(displayHex, Color(0xFFFF6B6B))
                    val lum = 0.299f * displayCol.red + 0.587f * displayCol.green + 0.114f * displayCol.blue
                    val badgeTextCol = if (lum > 0.55f) Color(0xFF111111) else Color.White

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(3f.wDp()),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(28f.wDp())
                            .alpha(if (box.included) 1f else 0.48f)
                            .clip(RoundedCornerShape(4f.wDp()))
                            .background(if (selected) Color(0x2940B4FF) else Color(0x0BFFFFFF))
                            .border(
                                1f.wDp(),
                                if (selected) Color(0xFF65C9FF) else Color(0x24FFFFFF),
                                RoundedCornerShape(4f.wDp()),
                            )
                            .clickable { selectedIndex = idx }
                            .padding(horizontal = 3f.wDp()),
                    ) {
                        // Reorder ▲ / ▼
                        BboxMiniBtn("▲", density, enabled = idx > 0) {
                            val next = editorData.boxes.toMutableList()
                            val moved = next.removeAt(idx)
                            next.add(idx - 1, moved)
                            selectedIndex = idx - 1
                            commit(editorData.copy(boxes = next))
                        }
                        BboxMiniBtn("▼", density, enabled = idx < editorData.boxes.lastIndex) {
                            val next = editorData.boxes.toMutableList()
                            val moved = next.removeAt(idx)
                            next.add(idx + 1, moved)
                            selectedIndex = idx + 1
                            commit(editorData.copy(boxes = next))
                        }

                        // <obj_N> colored tag badge
                        Text(
                            text = "<obj_${idx + 1}>",
                            color = badgeTextCol,
                            fontSize = 9.5f.wSp(),
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier
                                .clip(RoundedCornerShape(3f.wDp()))
                                .background(displayCol)
                                .padding(horizontal = 4f.wDp(), vertical = 1.5f.wDp()),
                        )

                        // Cycle Obj -> Char -> Text
                        val roleLabel = when {
                            box.type == "text" -> "Text"
                            box.label == "character" -> "Char"
                            else -> "Obj"
                        }
                        BboxMiniBtn(roleLabel, density, widthWorld = 30f) {
                            val next = editorData.boxes.toMutableList()
                            next[idx] = when {
                                box.type == "obj" && box.label != "character" -> box.copy(label = "character")
                                box.type == "obj" -> box.copy(type = "text", label = "text")
                                else -> box.copy(type = "obj", label = "object", text = "")
                            }
                            commit(editorData.copy(boxes = next))
                        }

                        // Color swatch trigger (click = picker, Shift+click / right-click = clear)
                        Box(
                            modifier = Modifier
                                .size(22f.wDp(), 20f.wDp())
                                .clip(RoundedCornerShape(3f.wDp()))
                                .background(Color(0x44000000))
                                .border(
                                    1f.wDp(),
                                    if (hasPalette) Color(0x99FFFFFF) else Color(0x55FFFFFF),
                                    RoundedCornerShape(3f.wDp()),
                                )
                                .onPointerEvent(PointerEventType.Press) { e ->
                                    if (e.buttons.isSecondaryPressed || e.keyboardModifiers.isShiftPressed) {
                                        e.changes.forEach { it.consume() }
                                        val next = editorData.boxes.toMutableList()
                                        next[idx] = box.copy(palette = emptyList())
                                        commit(editorData.copy(boxes = next))
                                        if (colorPickerBoxIndex == idx) colorPickerBoxIndex = -1
                                    }
                                }
                                .clickable {
                                    selectedIndex = idx
                                    if (colorPickerBoxIndex == idx) {
                                        colorPickerBoxIndex = -1
                                    } else {
                                        colorPickerBoxIndex = idx
                                        hexDraft = displayHex
                                    }
                                }
                                .padding(2.5f.wDp()),
                        ) {
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .clip(RoundedCornerShape(2f.wDp()))
                                    .background(displayCol.copy(alpha = if (hasPalette) 1f else 0.38f)),
                            )
                        }

                        // Description field
                        Box(
                            contentAlignment = Alignment.CenterStart,
                            modifier = Modifier
                                .weight(1f)
                                .height(21f.wDp())
                                .clip(RoundedCornerShape(3f.wDp()))
                                .background(Color(0x47000000))
                                .border(1f.wDp(), Color(0x33FFFFFF), RoundedCornerShape(3f.wDp()))
                                .padding(horizontal = 4f.wDp()),
                        ) {
                            if (box.desc.isEmpty()) {
                                Text(
                                    "Description...",
                                    color = Color(0x66FFFFFF),
                                    fontSize = 9.5f.wSp(),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            BasicTextField(
                                value = box.desc,
                                onValueChange = { v ->
                                    selectedIndex = idx
                                    val next = editorData.boxes.toMutableList()
                                    next[idx] = box.copy(desc = v)
                                    commit(editorData.copy(boxes = next))
                                },
                                singleLine = true,
                                textStyle = TextStyle(color = LiteGraphTheme.TextPrimary, fontSize = 10f.wSp()),
                                cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .onFocusChanged { state.isTextInputFocused = it.isFocused },
                            )
                        }

                        // Rendered text field when type == "text"
                        if (box.type == "text") {
                            Box(
                                contentAlignment = Alignment.CenterStart,
                                modifier = Modifier
                                    .width(84f.wDp())
                                    .height(21f.wDp())
                                    .clip(RoundedCornerShape(3f.wDp()))
                                    .background(Color(0x47000000))
                                    .border(1f.wDp(), Color(0x7765C9FF), RoundedCornerShape(3f.wDp()))
                                    .padding(horizontal = 4f.wDp()),
                            ) {
                                if (box.text.isEmpty()) {
                                    Text(
                                        "Text...",
                                        color = Color(0x8865C9FF),
                                        fontSize = 9.5f.wSp(),
                                        maxLines = 1,
                                    )
                                }
                                BasicTextField(
                                    value = box.text,
                                    onValueChange = { v ->
                                        selectedIndex = idx
                                        val next = editorData.boxes.toMutableList()
                                        next[idx] = box.copy(text = v)
                                        commit(editorData.copy(boxes = next))
                                    },
                                    singleLine = true,
                                    textStyle = TextStyle(color = Color(0xFFD6F0FF), fontSize = 10f.wSp()),
                                    cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .onFocusChanged { state.isTextInputFocused = it.isFocused },
                                )
                            }
                        }

                        // Lock / Include / Remove
                        BboxMiniBtn(if (box.locked) "Unlk" else "Lock", density, widthWorld = 30f) {
                            val next = editorData.boxes.toMutableList()
                            next[idx] = box.copy(locked = !box.locked)
                            commit(editorData.copy(boxes = next))
                        }
                        BboxMiniBtn(if (box.included) "Excl" else "Incl", density, widthWorld = 28f) {
                            val next = editorData.boxes.toMutableList()
                            next[idx] = box.copy(included = !box.included)
                            commit(editorData.copy(boxes = next))
                        }
                        BboxMiniBtn("✕", density, widthWorld = 20f) {
                            val next = editorData.boxes.toMutableList()
                            next.removeAt(idx)
                            if (selectedIndex >= next.size) selectedIndex = next.lastIndex
                            commit(editorData.copy(boxes = next))
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun BboxToolButton(
    label: String,
    density: Density,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    fun Float.wDp(): Dp = with(density) { this@wDp.toDp() }
    fun Float.wSp(): TextUnit = with(density) { this@wSp.toSp() }
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .height(22f.wDp())
            .alpha(if (enabled) 1f else 0.4f)
            .clip(RoundedCornerShape(3f.wDp()))
            .background(Color(0xFF2B2F38))
            .border(1f.wDp(), Color(0x33FFFFFF), RoundedCornerShape(3f.wDp()))
            .then(if (enabled) Modifier.clickable(onClick = onClick) else Modifier)
            .padding(horizontal = 6f.wDp()),
    ) {
        Text(
            text = label,
            color = LiteGraphTheme.TextPrimary,
            fontSize = 10f.wSp(),
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}

@Composable
private fun BboxMiniBtn(
    label: String,
    density: Density,
    widthWorld: Float = 19f,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    fun Float.wDp(): Dp = with(density) { this@wDp.toDp() }
    fun Float.wSp(): TextUnit = with(density) { this@wSp.toSp() }
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .size(widthWorld.wDp(), 20f.wDp())
            .alpha(if (enabled) 1f else 0.35f)
            .clip(RoundedCornerShape(3f.wDp()))
            .background(Color(0x40000000))
            .border(1f.wDp(), Color(0x30FFFFFF), RoundedCornerShape(3f.wDp()))
            .then(if (enabled) Modifier.clickable(onClick = onClick) else Modifier),
    ) {
        Text(
            text = label,
            color = LiteGraphTheme.TextPrimary,
            fontSize = 9f.wSp(),
            maxLines = 1,
        )
    }
}
