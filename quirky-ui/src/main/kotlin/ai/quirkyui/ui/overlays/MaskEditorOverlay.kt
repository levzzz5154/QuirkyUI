package ai.quirkyui.ui.overlays

import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.MaskEditorSession
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Brush
import androidx.compose.material.icons.rounded.FormatColorFill
import androidx.compose.material.icons.rounded.PanTool
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.*
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.key.*
import androidx.compose.ui.input.pointer.*
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.jetbrains.skia.Bitmap as SkiaBitmap
import org.jetbrains.skia.ColorAlphaType
import org.jetbrains.skia.ColorType
import org.jetbrains.skia.ImageInfo
import java.awt.Cursor
import java.awt.image.BufferedImage
import kotlin.math.*

internal enum class MaskTool(val label: String, val glyph: String, val shortcut: String) {
    BRUSH("Brush", "BR", "B"),
    ERASER("Eraser", "ER", "E"),
    RECT("Rect", "RC", "R"),
    LASSO("Lasso", "LS", "L"),
    FILL("Fill", "FL", "G"),
    PAN("Pan", "PN", "H"),
}

internal enum class MaskBrushShape(val label: String) {
    CIRCLE("Circle"),
    SQUARE("Square"),
}

internal enum class MaskOverlayStyle(val label: String, val r: Int, val g: Int, val b: Int) {
    RED("Red Tint", 239, 68, 68),
    BLACK("Black (Comfy)", 12, 12, 14),
    CYAN("Cyan Tint", 56, 189, 248),
    CUTOUT("Cutout", 0, 0, 0),
}

/**
 * Full-resolution pixel mask engine backed by a `FloatArray(w * h)` (`0f` unmasked .. `1f` masked)
 * with fast dirty-region Skia bitmap updates, undo/redo history, brush/eraser/rect/lasso/fill,
 * and morphological grow/shrink/feather operations.
 */
internal class MaskEditorEngine(val source: BufferedImage) {
    val width: Int = source.width
    val height: Int = source.height
    private val pixelCount: Int = width * height

    val origRgb: IntArray = IntArray(pixelCount)
    val mask: FloatArray = FloatArray(pixelCount)

    private val undoStack = ArrayDeque<FloatArray>()
    private val redoStack = ArrayDeque<FloatArray>()
    private val maxUndo = 30

    private val overlayPixels = ByteArray(pixelCount * 4)
    private val skiaInfo = ImageInfo(width, height, ColorType.BGRA_8888, ColorAlphaType.UNPREMUL)

    val baseBitmap: ImageBitmap
    var overlayBitmap: ImageBitmap
        private set

    var overlayStyle: MaskOverlayStyle = MaskOverlayStyle.RED
    var overlayOpacity: Float = 0.65f

    val canUndo: Boolean get() = undoStack.isNotEmpty()
    val canRedo: Boolean get() = redoStack.isNotEmpty()
    val undoDepth: Int get() = undoStack.size

    init {
        val baseBytes = ByteArray(pixelCount * 4)
        val hasAlpha = source.colorModel.hasAlpha()
        var idx = 0
        var bOff = 0
        for (y in 0 until height) {
            for (x in 0 until width) {
                val argb = source.getRGB(x, y)
                origRgb[idx] = argb and 0x00FFFFFF
                val r = (argb ushr 16) and 0xFF
                val g = (argb ushr 8) and 0xFF
                val b = argb and 0xFF
                baseBytes[bOff++] = b.toByte()
                baseBytes[bOff++] = g.toByte()
                baseBytes[bOff++] = r.toByte()
                baseBytes[bOff++] = 0xFF.toByte()
                mask[idx] = if (hasAlpha) {
                    1f - (((argb ushr 24) and 0xFF) / 255f)
                } else {
                    0f
                }
                idx++
            }
        }
        val baseSkia = SkiaBitmap().apply {
            allocPixels(skiaInfo)
            installPixels(skiaInfo, baseBytes, width * 4)
            setImmutable()
        }
        baseBitmap = baseSkia.asComposeImageBitmap()
        overlayBitmap = buildOverlayBitmapFull()
    }

    fun pushUndoSnapshot() {
        undoStack.addLast(mask.copyOf())
        while (undoStack.size > maxUndo) undoStack.removeFirst()
        redoStack.clear()
    }

    fun undo(): Boolean {
        if (undoStack.isEmpty()) return false
        redoStack.addLast(mask.copyOf())
        val prev = undoStack.removeLast()
        prev.copyInto(mask)
        rebuildOverlayFull()
        return true
    }

    fun redo(): Boolean {
        if (redoStack.isEmpty()) return false
        undoStack.addLast(mask.copyOf())
        val next = redoStack.removeLast()
        next.copyInto(mask)
        rebuildOverlayFull()
        return true
    }

    fun maskedPercent(): Float {
        var sum = 0.0
        for (v in mask) sum += v
        return ((sum / pixelCount.coerceAtLeast(1)) * 100.0).toFloat()
    }

    fun rebuildOverlayFull() {
        overlayBitmap = buildOverlayBitmapFull()
    }

    private fun writeOverlayPixel(idx: Int) {
        val m = mask[idx].coerceIn(0f, 1f)
        val o = idx * 4
        if (overlayStyle == MaskOverlayStyle.CUTOUT) {
            val rgb = origRgb[idx]
            val a = ((1f - m) * 255f).roundToInt().coerceIn(0, 255)
            overlayPixels[o] = (rgb and 0xFF).toByte()
            overlayPixels[o + 1] = ((rgb ushr 8) and 0xFF).toByte()
            overlayPixels[o + 2] = ((rgb ushr 16) and 0xFF).toByte()
            overlayPixels[o + 3] = a.toByte()
        } else {
            val a = (m * overlayOpacity * 255f).roundToInt().coerceIn(0, 255)
            overlayPixels[o] = overlayStyle.b.toByte()
            overlayPixels[o + 1] = overlayStyle.g.toByte()
            overlayPixels[o + 2] = overlayStyle.r.toByte()
            overlayPixels[o + 3] = a.toByte()
        }
    }

    private fun buildOverlayBitmapFull(): ImageBitmap {
        for (i in 0 until pixelCount) {
            writeOverlayPixel(i)
        }
        return commitOverlayBitmap()
    }

    private fun commitOverlayBitmap(): ImageBitmap {
        val skia = SkiaBitmap().apply {
            allocPixels(skiaInfo)
            installPixels(skiaInfo, overlayPixels, width * 4)
        }
        return skia.asComposeImageBitmap()
    }

    fun paintDab(
        cx: Float,
        cy: Float,
        radius: Float,
        hardness: Float,
        opacity: Float,
        shape: MaskBrushShape,
        erase: Boolean,
    ) {
        val r = radius.coerceAtLeast(0.75f)
        val minX = floor(cx - r).toInt().coerceIn(0, width - 1)
        val maxX = ceil(cx + r).toInt().coerceIn(0, width - 1)
        val minY = floor(cy - r).toInt().coerceIn(0, height - 1)
        val maxY = ceil(cy + r).toInt().coerceIn(0, height - 1)
        val hard = hardness.coerceIn(0f, 1f)
        val op = opacity.coerceIn(0.02f, 1f)
        val innerR = r * hard

        for (y in minY..maxY) {
            val dy = (y + 0.5f) - cy
            val rowOff = y * width
            for (x in minX..maxX) {
                val dx = (x + 0.5f) - cx
                val dist = if (shape == MaskBrushShape.SQUARE) {
                    max(abs(dx), abs(dy))
                } else {
                    hypot(dx, dy)
                }
                if (dist > r) continue
                val falloff = if (dist <= innerR || r - innerR < 0.001f) {
                    1f
                } else {
                    val t = ((r - dist) / (r - innerR)).coerceIn(0f, 1f)
                    t * t * (3f - 2f * t) // smoothstep feather
                }
                val strength = falloff * op
                val idx = rowOff + x
                val cur = mask[idx]
                val next = if (erase) {
                    (cur * (1f - strength)).coerceAtLeast(0f)
                } else {
                    max(cur, min(1f, cur + strength * (1f - cur * 0.35f)))
                }
                if (next != cur) {
                    mask[idx] = next
                    writeOverlayPixel(idx)
                }
            }
        }
    }

    fun paintStrokeSegment(
        p0: Offset,
        p1: Offset,
        radius: Float,
        hardness: Float,
        opacity: Float,
        shape: MaskBrushShape,
        erase: Boolean,
    ) {
        val dist = hypot(p1.x - p0.x, p1.y - p0.y)
        val spacing = max(1f, radius * 0.22f)
        val steps = max(1, ceil(dist / spacing).toInt())
        for (i in 0..steps) {
            val t = i.toFloat() / steps.toFloat()
            val x = p0.x + (p1.x - p0.x) * t
            val y = p0.y + (p1.y - p0.y) * t
            paintDab(x, y, radius, hardness, opacity, shape, erase)
        }
        overlayBitmap = commitOverlayBitmap()
    }

    fun fillRect(a: Offset, b: Offset, opacity: Float, erase: Boolean) {
        pushUndoSnapshot()
        val x0 = floor(min(a.x, b.x)).toInt().coerceIn(0, width - 1)
        val x1 = ceil(max(a.x, b.x)).toInt().coerceIn(0, width - 1)
        val y0 = floor(min(a.y, b.y)).toInt().coerceIn(0, height - 1)
        val y1 = ceil(max(a.y, b.y)).toInt().coerceIn(0, height - 1)
        val target = if (erase) 0f else opacity.coerceIn(0.05f, 1f)
        for (y in y0..y1) {
            val rowOff = y * width
            for (x in x0..x1) {
                val idx = rowOff + x
                mask[idx] = if (erase) (mask[idx] * (1f - opacity)).coerceAtLeast(0f) else max(mask[idx], target)
                writeOverlayPixel(idx)
            }
        }
        overlayBitmap = commitOverlayBitmap()
    }

    fun fillLasso(points: List<Offset>, opacity: Float, erase: Boolean) {
        if (points.size < 3) return
        pushUndoSnapshot()
        var minY = height - 1
        var maxY = 0
        for (p in points) {
            val py = p.y.roundToInt()
            if (py < minY) minY = py
            if (py > maxY) maxY = py
        }
        minY = minY.coerceIn(0, height - 1)
        maxY = maxY.coerceIn(0, height - 1)

        val intersections = FloatArray(points.size)
        val target = if (erase) 0f else opacity.coerceIn(0.05f, 1f)
        val n = points.size

        for (y in minY..maxY) {
            val fy = y + 0.5f
            var count = 0
            var j = n - 1
            for (i in 0 until n) {
                val pi = points[i]
                val pj = points[j]
                if ((pi.y > fy) != (pj.y > fy)) {
                    val ix = pi.x + (fy - pi.y) * (pj.x - pi.x) / (pj.y - pi.y)
                    intersections[count++] = ix
                }
                j = i
            }
            if (count < 2) continue
            intersections.sort(0, count)
            val rowOff = y * width
            var k = 0
            while (k + 1 < count) {
                val x0 = ceil(intersections[k]).toInt().coerceIn(0, width - 1)
                val x1 = floor(intersections[k + 1]).toInt().coerceIn(0, width - 1)
                for (x in x0..x1) {
                    val idx = rowOff + x
                    mask[idx] = if (erase) (mask[idx] * (1f - opacity)).coerceAtLeast(0f) else max(mask[idx], target)
                    writeOverlayPixel(idx)
                }
                k += 2
            }
        }
        overlayBitmap = commitOverlayBitmap()
    }

    fun floodFill(startX: Int, startY: Int, erase: Boolean) {
        if (startX !in 0 until width || startY !in 0 until height) return
        pushUndoSnapshot()
        val seedMasked = mask[startY * width + startX] >= 0.5f
        val targetVal = if (erase) 0f else 1f
        if ((seedMasked && !erase) || (!seedMasked && erase)) {
            // Clicking an already-masked region with fill paints unmasked? Better: invert connected region if same!
            // Actually follow standard bucket semantics: if already at target, no-op.
            return
        }
        val visited = BooleanArray(pixelCount)
        val queue = IntArray(pixelCount)
        var head = 0
        var tail = 0
        val startIdx = startY * width + startX
        visited[startIdx] = true
        queue[tail++] = startIdx

        while (head < tail) {
            val cur = queue[head++]
            mask[cur] = targetVal
            writeOverlayPixel(cur)
            val cx = cur % width
            val cy = cur / width
            fun tryPush(nx: Int, ny: Int) {
                val nIdx = ny * width + nx
                if (!visited[nIdx] && (mask[nIdx] >= 0.5f) == seedMasked) {
                    visited[nIdx] = true
                    queue[tail++] = nIdx
                }
            }
            if (cx > 0) tryPush(cx - 1, cy)
            if (cx + 1 < width) tryPush(cx + 1, cy)
            if (cy > 0) tryPush(cx, cy - 1)
            if (cy + 1 < height) tryPush(cx, cy + 1)
        }
        overlayBitmap = commitOverlayBitmap()
    }

    fun clearAll() {
        pushUndoSnapshot()
        mask.fill(0f)
        rebuildOverlayFull()
    }

    fun fillAll() {
        pushUndoSnapshot()
        mask.fill(1f)
        rebuildOverlayFull()
    }

    fun invertAll() {
        pushUndoSnapshot()
        for (i in 0 until pixelCount) {
            mask[i] = (1f - mask[i]).coerceIn(0f, 1f)
        }
        rebuildOverlayFull()
    }

    /** Fast O(W*H) separable monotonic-deque morphological grow (`radius > 0`) or shrink (`radius < 0`). */
    fun morph(radius: Int) {
        val r = abs(radius)
        if (r == 0) return
        val dilate = radius > 0
        pushUndoSnapshot()
        val tmp = FloatArray(pixelCount)
        val deque = IntArray(max(width, height))

        // Horizontal O(W) sliding-window pass
        for (y in 0 until height) {
            val rowOff = y * width
            var head = 0
            var tail = 0
            // Prime right half [0 .. min(r, w-1)]
            val initEnd = min(r, width - 1)
            for (x in 0..initEnd) {
                val v = mask[rowOff + x]
                while (tail > head) {
                    val back = mask[rowOff + deque[tail - 1]]
                    if (if (dilate) back <= v else back >= v) tail-- else break
                }
                deque[tail++] = x
            }
            for (x in 0 until width) {
                val addX = x + r
                if (addX > initEnd && addX < width) {
                    val v = mask[rowOff + addX]
                    while (tail > head) {
                        val back = mask[rowOff + deque[tail - 1]]
                        if (if (dilate) back <= v else back >= v) tail-- else break
                    }
                    deque[tail++] = addX
                }
                val minValid = x - r
                while (head < tail && deque[head] < minValid) head++
                tmp[rowOff + x] = mask[rowOff + deque[head]]
            }
        }

        // Vertical O(H) sliding-window pass
        for (x in 0 until width) {
            var head = 0
            var tail = 0
            val initEnd = min(r, height - 1)
            for (y in 0..initEnd) {
                val v = tmp[y * width + x]
                while (tail > head) {
                    val back = tmp[deque[tail - 1] * width + x]
                    if (if (dilate) back <= v else back >= v) tail-- else break
                }
                deque[tail++] = y
            }
            for (y in 0 until height) {
                val addY = y + r
                if (addY > initEnd && addY < height) {
                    val v = tmp[addY * width + x]
                    while (tail > head) {
                        val back = tmp[deque[tail - 1] * width + x]
                        if (if (dilate) back <= v else back >= v) tail-- else break
                    }
                    deque[tail++] = addY
                }
                val minValid = y - r
                while (head < tail && deque[head] < minValid) head++
                mask[y * width + x] = tmp[deque[head] * width + x]
            }
        }
        rebuildOverlayFull()
    }

    /** Fast 2-pass separable box blur for smooth mask feathering. */
    fun feather(radius: Int = 4) {
        if (radius <= 0) return
        pushUndoSnapshot()
        val tmp = FloatArray(pixelCount)
        repeat(2) {
            // Horizontal prefix-sum box blur
            for (y in 0 until height) {
                val rowOff = y * width
                var sum = 0f
                var count = 0
                for (x in 0..min(radius, width - 1)) {
                    sum += mask[rowOff + x]; count++
                }
                for (x in 0 until width) {
                    tmp[rowOff + x] = sum / count.coerceAtLeast(1)
                    val addX = x + radius + 1
                    val remX = x - radius
                    if (addX < width) { sum += mask[rowOff + addX]; count++ }
                    if (remX >= 0) { sum -= mask[rowOff + remX]; count-- }
                }
            }
            // Vertical prefix-sum box blur
            for (x in 0 until width) {
                var sum = 0f
                var count = 0
                for (y in 0..min(radius, height - 1)) {
                    sum += tmp[y * width + x]; count++
                }
                for (y in 0 until height) {
                    mask[y * width + x] = (sum / count.coerceAtLeast(1)).coerceIn(0f, 1f)
                    val addY = y + radius + 1
                    val remY = y - radius
                    if (addY < height) { sum += tmp[addY * width + x]; count++ }
                    if (remY >= 0) { sum -= tmp[remY * width + x]; count-- }
                }
            }
        }
        rebuildOverlayFull()
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun MaskEditorOverlay(state: GraphEditorState) {
    val session = state.maskEditorSession ?: return
    MaskEditorDialogContent(
        session = session,
        onSave = { maskCopy -> state.saveMaskFromEditor(session, maskCopy) },
        onClose = {
            state.maskEditorSession = null
            state.requestCanvasFocus()
        },
    )
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
private fun MaskEditorDialogContent(
    session: MaskEditorSession,
    onSave: (FloatArray) -> Unit,
    onClose: () -> Unit,
) {
    val engine = remember(session) { MaskEditorEngine(session.sourceImage) }
    var maskRevision by remember(session) { mutableStateOf(0) }
    var activeTool by remember { mutableStateOf(MaskTool.BRUSH) }
    var brushRadius by remember { mutableStateOf(36f) }
    var brushHardness by remember { mutableStateOf(0.85f) }
    var brushOpacity by remember { mutableStateOf(1.0f) }
    var brushShape by remember { mutableStateOf(MaskBrushShape.CIRCLE) }
    var overlayStyle by remember { mutableStateOf(MaskOverlayStyle.RED) }
    var overlayOpacity by remember { mutableStateOf(0.65f) }
    var morphRadius by remember { mutableStateOf(8f) }
    var featherRadius by remember { mutableStateOf(8f) }

    // Canvas camera: screen = image * zoom + pan
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }
    var zoom by remember(session) { mutableStateOf(1f) }
    var pan by remember(session) { mutableStateOf(Offset.Zero) }
    var hasFitted by remember(session) { mutableStateOf(false) }

    // Active pointer interaction
    var pointerScreenPos by remember { mutableStateOf<Offset?>(null) }
    var isPainting by remember { mutableStateOf(false) }
    var isEraseDrag by remember { mutableStateOf(false) }
    var isPanning by remember { mutableStateOf(false) }
    var spaceHeld by remember { mutableStateOf(false) }
    var lastImgPos by remember { mutableStateOf<Offset?>(null) }
    var lastPanScreenPos by remember { mutableStateOf<Offset?>(null) }
    var rectStartImg by remember { mutableStateOf<Offset?>(null) }
    var rectEndImg by remember { mutableStateOf<Offset?>(null) }
    val lassoPoints = remember { mutableStateListOf<Offset>() }

    val focusRequester = remember { FocusRequester() }
    LaunchedEffect(session) {
        runCatching { focusRequester.requestFocus() }
    }

    fun fitToView(sz: IntSize = canvasSize) {
        if (sz.width <= 40 || sz.height <= 40) return
        val pad = 48f
        val zx = (sz.width - pad) / engine.width.toFloat()
        val zy = (sz.height - pad) / engine.height.toFloat()
        val z = min(zx, zy).coerceIn(0.15f, 4f)
        zoom = z
        pan = Offset(
            x = (sz.width - engine.width * z) * 0.5f,
            y = (sz.height - engine.height * z) * 0.5f,
        )
    }

    fun screenToImage(screen: Offset): Offset =
        Offset((screen.x - pan.x) / zoom, (screen.y - pan.y) / zoom)

    fun imageToScreen(img: Offset): Offset =
        Offset(img.x * zoom + pan.x, img.y * zoom + pan.y)

    fun zoomAt(screenAnchor: Offset, factor: Float) {
        val before = screenToImage(screenAnchor)
        val nextZ = (zoom * factor).coerceIn(0.15f, 12f)
        zoom = nextZ
        pan = Offset(
            x = screenAnchor.x - before.x * nextZ,
            y = screenAnchor.y - before.y * nextZ,
        )
    }

    LaunchedEffect(canvasSize) {
        if (!hasFitted && canvasSize.width > 100 && canvasSize.height > 100) {
            fitToView(canvasSize)
            hasFitted = true
        }
    }

    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xC80C0D10))
            .focusRequester(focusRequester)
            .focusable()
            .onPreviewKeyEvent { ev ->
                if (ev.key == Key.Spacebar) {
                    spaceHeld = (ev.type == KeyEventType.KeyDown)
                    return@onPreviewKeyEvent true
                }
                if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                when {
                    ev.key == Key.Escape -> { onClose(); true }
                    ev.isCtrlPressed && ev.key == Key.S -> { onSave(engine.mask.copyOf()); true }
                    ev.isCtrlPressed && ev.isShiftPressed && ev.key == Key.Z -> {
                        if (engine.redo()) maskRevision++; true
                    }
                    ev.isCtrlPressed && ev.key == Key.Z -> {
                        if (engine.undo()) maskRevision++; true
                    }
                    ev.isCtrlPressed && ev.key == Key.Y -> {
                        if (engine.redo()) maskRevision++; true
                    }
                    ev.key == Key.B -> { activeTool = MaskTool.BRUSH; true }
                    ev.key == Key.E -> { activeTool = MaskTool.ERASER; true }
                    ev.key == Key.R -> { activeTool = MaskTool.RECT; true }
                    ev.key == Key.L -> { activeTool = MaskTool.LASSO; true }
                    ev.key == Key.G -> { activeTool = MaskTool.FILL; true }
                    ev.key == Key.H -> { activeTool = MaskTool.PAN; true }
                    ev.key == Key.I -> { engine.invertAll(); maskRevision++; true }
                    ev.key == Key.C -> { engine.clearAll(); maskRevision++; true }
                    ev.key == Key.F -> { fitToView(); true }
                    ev.key == Key.LeftBracket -> {
                        brushRadius = (brushRadius * 0.82f).coerceIn(2f, 300f); true
                    }
                    ev.key == Key.RightBracket -> {
                        brushRadius = (brushRadius * 1.22f).coerceIn(2f, 300f); true
                    }
                    else -> false
                }
            }
            .padding(22.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .shadow(24.dp, RoundedCornerShape(10.dp))
                .clip(RoundedCornerShape(10.dp))
                .background(Color(0xFF1A1B1F))
                .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(10.dp)),
        ) {
            // ---- Top Toolbar ----
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(44.dp)
                    .background(Color(0xFF141519))
                    .padding(horizontal = 12.dp),
            ) {
                Text(
                    text = "Mask Editor",
                    color = LiteGraphTheme.TextPrimary,
                    fontSize = 13.5.sp,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = "${session.displayTitle}  •  ${engine.width} × ${engine.height}",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )

                Spacer(Modifier.weight(1f))

                // Undo / Redo
                MaskHeaderBtn(
                    label = if (engine.undoDepth > 0) "↶ Undo (${engine.undoDepth})" else "↶ Undo",
                    enabled = maskRevision >= 0 && engine.canUndo,
                ) {
                    if (engine.undo()) maskRevision++
                }
                MaskHeaderBtn(
                    label = "↷ Redo",
                    enabled = maskRevision >= 0 && engine.canRedo,
                ) {
                    if (engine.redo()) maskRevision++
                }

                Box(Modifier.width(1.dp).height(18.dp).background(LiteGraphTheme.PanelBorder))

                // Zoom controls
                Text(
                    text = "${(zoom * 100f).roundToInt()}%",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier.width(42.dp),
                )
                MaskHeaderBtn("Fit") { fitToView() }
                MaskHeaderBtn("1:1") {
                    zoom = 1f
                    pan = Offset(
                        (canvasSize.width - engine.width) * 0.5f,
                        (canvasSize.height - engine.height) * 0.5f,
                    )
                }

                Box(Modifier.width(1.dp).height(18.dp).background(LiteGraphTheme.PanelBorder))

                MaskHeaderBtn("Cancel", onClick = onClose)
                MaskHeaderBtn(
                    label = if (session.isLoaderNode) "Save to Node" else "Save as LoadImage",
                    accent = true,
                    onClick = { onSave(engine.mask.copyOf()) },
                )
            }

            HorizontalDivider(color = LiteGraphTheme.PanelBorder)

            // ---- Main 3-Pane Body: Left Tools | Center Canvas | Right Inspector ----
            Row(modifier = Modifier.weight(1f).fillMaxWidth()) {
                // Left Tool Rail with crisp vector icons
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier
                        .width(62.dp)
                        .fillMaxHeight()
                        .background(Color(0xFF16171B))
                        .padding(vertical = 10.dp, horizontal = 6.dp),
                ) {
                    for (tool in MaskTool.entries) {
                        val selected = activeTool == tool
                        val tint = if (selected) LiteGraphTheme.AccentBlue else LiteGraphTheme.TextPrimary
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(7.dp))
                                .background(
                                    if (selected) LiteGraphTheme.AccentBlue.copy(alpha = 0.24f)
                                    else Color(0xFF202229)
                                )
                                .border(
                                    1.dp,
                                    if (selected) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder,
                                    RoundedCornerShape(7.dp),
                                )
                                .clickable { activeTool = tool }
                                .padding(vertical = 7.dp, horizontal = 3.dp),
                        ) {
                            Text(
                                text = tool.shortcut,
                                color = LiteGraphTheme.TextSecondary.copy(alpha = 0.65f),
                                fontSize = 8.sp,
                                lineHeight = 9.sp,
                                fontFamily = FontFamily.Monospace,
                                modifier = Modifier.align(Alignment.TopEnd).padding(end = 2.dp),
                            )
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.spacedBy(3.dp),
                                modifier = Modifier.align(Alignment.Center).padding(top = 2.dp),
                            ) {
                                MaskToolIcon(tool = tool, tint = tint)
                                Text(
                                    text = tool.label,
                                    color = if (selected) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                                    fontSize = 9.sp,
                                    lineHeight = 10.sp,
                                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                                )
                            }
                        }
                    }
                }

                Box(Modifier.width(1.dp).fillMaxHeight().background(LiteGraphTheme.PanelBorder))

                // Center Interactive Skia Canvas
                val cursorIcon = when {
                    isPanning || spaceHeld || activeTool == MaskTool.PAN -> PointerIcon(Cursor(Cursor.MOVE_CURSOR))
                    else -> PointerIcon(Cursor(Cursor.CROSSHAIR_CURSOR))
                }

                BoxWithConstraints(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .background(Color(0xFF111216))
                        .clip(RoundedCornerShape(0.dp))
                        .pointerHoverIcon(cursorIcon)
                        .onSizeChanged {
                            canvasSize = it
                            if (!hasFitted && it.width > 100 && it.height > 100) {
                                fitToView(it)
                                hasFitted = true
                            }
                        }
                        .onPointerEvent(PointerEventType.Scroll) { ev ->
                            val ch = ev.changes.firstOrNull() ?: return@onPointerEvent
                            val dy = ch.scrollDelta.y
                            if (dy != 0f) {
                                if (ev.keyboardModifiers.isShiftPressed) {
                                    val mult = if (dy < 0f) 1.15f else 1f / 1.15f
                                    brushRadius = (brushRadius * mult).coerceIn(2f, 300f)
                                } else {
                                    val factor = if (dy < 0f) 1.15f else 1f / 1.15f
                                    zoomAt(ch.position, factor)
                                }
                            }
                        }
                        .onPointerEvent(PointerEventType.Move) { ev ->
                            val pos = ev.changes.firstOrNull()?.position ?: return@onPointerEvent
                            pointerScreenPos = pos
                            val imgPos = screenToImage(pos)
                            when {
                                isPanning -> {
                                    val prev = lastPanScreenPos
                                    if (prev != null) {
                                        pan = Offset(pan.x + (pos.x - prev.x), pan.y + (pos.y - prev.y))
                                    }
                                    lastPanScreenPos = pos
                                }
                                isPainting && (activeTool == MaskTool.BRUSH || activeTool == MaskTool.ERASER) -> {
                                    val prev = lastImgPos ?: imgPos
                                    engine.paintStrokeSegment(
                                        p0 = prev,
                                        p1 = imgPos,
                                        radius = brushRadius,
                                        hardness = brushHardness,
                                        opacity = brushOpacity,
                                        shape = brushShape,
                                        erase = isEraseDrag,
                                    )
                                    lastImgPos = imgPos
                                    maskRevision++
                                }
                                isPainting && activeTool == MaskTool.RECT -> {
                                    rectEndImg = imgPos
                                }
                                isPainting && activeTool == MaskTool.LASSO -> {
                                    val last = lassoPoints.lastOrNull()
                                    if (last == null || hypot(imgPos.x - last.x, imgPos.y - last.y) >= 2f / zoom.coerceAtLeast(0.5f)) {
                                        lassoPoints.add(imgPos)
                                    }
                                }
                            }
                        }
                        .onPointerEvent(PointerEventType.Exit) {
                            pointerScreenPos = null
                        }
                        .onPointerEvent(PointerEventType.Press) { ev ->
                            val ch = ev.changes.firstOrNull() ?: return@onPointerEvent
                            val pos = ch.position
                            pointerScreenPos = pos
                            val imgPos = screenToImage(pos)

                            if (ev.buttons.isTertiaryPressed || spaceHeld || activeTool == MaskTool.PAN) {
                                isPanning = true
                                lastPanScreenPos = pos
                                return@onPointerEvent
                            }

                            val rightPressed = ev.buttons.isSecondaryPressed
                            val leftPressed = ev.buttons.isPrimaryPressed
                            if (!leftPressed && !rightPressed) return@onPointerEvent

                            val erase = rightPressed || activeTool == MaskTool.ERASER || ev.keyboardModifiers.isAltPressed
                            isEraseDrag = erase

                            when (activeTool) {
                                MaskTool.BRUSH, MaskTool.ERASER -> {
                                    engine.pushUndoSnapshot()
                                    isPainting = true
                                    lastImgPos = imgPos
                                    engine.paintStrokeSegment(
                                        p0 = imgPos,
                                        p1 = imgPos,
                                        radius = brushRadius,
                                        hardness = brushHardness,
                                        opacity = brushOpacity,
                                        shape = brushShape,
                                        erase = erase,
                                    )
                                    maskRevision++
                                }
                                MaskTool.RECT -> {
                                    isPainting = true
                                    rectStartImg = imgPos
                                    rectEndImg = imgPos
                                }
                                MaskTool.LASSO -> {
                                    isPainting = true
                                    lassoPoints.clear()
                                    lassoPoints.add(imgPos)
                                }
                                MaskTool.FILL -> {
                                    engine.floodFill(imgPos.x.toInt(), imgPos.y.toInt(), erase = erase)
                                    maskRevision++
                                }
                                MaskTool.PAN -> Unit
                            }
                        }
                        .onPointerEvent(PointerEventType.Release) {
                            if (isPanning) {
                                isPanning = false
                                lastPanScreenPos = null
                                return@onPointerEvent
                            }
                            if (isPainting) {
                                when (activeTool) {
                                    MaskTool.RECT -> {
                                        val a = rectStartImg
                                        val b = rectEndImg
                                        if (a != null && b != null) {
                                            engine.fillRect(a, b, opacity = brushOpacity, erase = isEraseDrag)
                                            maskRevision++
                                        }
                                        rectStartImg = null
                                        rectEndImg = null
                                    }
                                    MaskTool.LASSO -> {
                                        if (lassoPoints.size >= 3) {
                                            engine.fillLasso(lassoPoints.toList(), opacity = brushOpacity, erase = isEraseDrag)
                                            maskRevision++
                                        }
                                        lassoPoints.clear()
                                    }
                                    else -> Unit
                                }
                                isPainting = false
                                lastImgPos = null
                            }
                        },
                ) {
                    val density = androidx.compose.ui.platform.LocalDensity.current
                    if (!hasFitted && constraints.maxWidth > 100 && constraints.maxHeight > 100) {
                        val sz = IntSize(constraints.maxWidth, constraints.maxHeight)
                        canvasSize = sz
                        fitToView(sz)
                        hasFitted = true
                    }
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        // Read maskRevision to trigger recomposition on every stroke/op
                        @Suppress("UNUSED_VARIABLE")
                        val rev = maskRevision

                        val imgLeft = pan.x
                        val imgTop = pan.y
                        val imgW = engine.width * zoom
                        val imgH = engine.height * zoom
                        val dstOffset = IntOffset(imgLeft.roundToInt(), imgTop.roundToInt())
                        val dstSize = IntSize(imgW.roundToInt().coerceAtLeast(1), imgH.roundToInt().coerceAtLeast(1))

                        // 1. Subtle checkerboard behind image bounds
                        drawCheckerboardRect(imgLeft, imgTop, imgW, imgH, cellPx = 12f)

                        // 2. Source image + mask overlay
                        if (overlayStyle == MaskOverlayStyle.CUTOUT) {
                            drawImage(
                                image = engine.overlayBitmap,
                                dstOffset = dstOffset,
                                dstSize = dstSize,
                                filterQuality = if (zoom >= 2.5f) FilterQuality.None else FilterQuality.Medium,
                            )
                        } else {
                            drawImage(
                                image = engine.baseBitmap,
                                dstOffset = dstOffset,
                                dstSize = dstSize,
                                filterQuality = if (zoom >= 2.5f) FilterQuality.None else FilterQuality.Medium,
                            )
                            drawImage(
                                image = engine.overlayBitmap,
                                dstOffset = dstOffset,
                                dstSize = dstSize,
                                filterQuality = FilterQuality.None,
                            )
                        }

                        // 3. Crisp image boundary frame
                        drawRect(
                            color = Color(0x8894A3B8),
                            topLeft = Offset(imgLeft, imgTop),
                            size = Size(imgW, imgH),
                            style = Stroke(width = 1f),
                        )

                        // 4. Live Rectangle selection preview
                        val rs = rectStartImg
                        val re = rectEndImg
                        if (isPainting && activeTool == MaskTool.RECT && rs != null && re != null) {
                            val s0 = imageToScreen(rs)
                            val s1 = imageToScreen(re)
                            val l = min(s0.x, s1.x); val t = min(s0.y, s1.y)
                            val w = abs(s1.x - s0.x); val h = abs(s1.y - s0.y)
                            val col = if (isEraseDrag) Color(0xFFF59E0B) else Color(0xFF38BDF8)
                            drawRect(col.copy(alpha = 0.22f), Offset(l, t), Size(w, h))
                            drawRect(col, Offset(l, t), Size(w, h), style = Stroke(width = 1.6f))
                        }

                        // 5. Live Lasso path preview
                        if (isPainting && activeTool == MaskTool.LASSO && lassoPoints.size >= 2) {
                            val path = Path().apply {
                                val first = imageToScreen(lassoPoints.first())
                                moveTo(first.x, first.y)
                                for (i in 1 until lassoPoints.size) {
                                    val pt = imageToScreen(lassoPoints[i])
                                    lineTo(pt.x, pt.y)
                                }
                                close()
                            }
                            val col = if (isEraseDrag) Color(0xFFF59E0B) else Color(0xFF38BDF8)
                            drawPath(path, col.copy(alpha = 0.22f))
                            drawPath(path, col, style = Stroke(width = 1.6f))
                        }

                        // 6. Live Zoomed Brush Cursor Ring
                        val ptr = pointerScreenPos
                        if (ptr != null && !isPanning && !spaceHeld && (activeTool == MaskTool.BRUSH || activeTool == MaskTool.ERASER)) {
                            val screenR = (brushRadius * zoom).coerceAtLeast(2f)
                            val ringColor = if (activeTool == MaskTool.ERASER || isEraseDrag) Color(0xFFF59E0B) else Color.White
                            if (brushShape == MaskBrushShape.SQUARE) {
                                val tl = Offset(ptr.x - screenR, ptr.y - screenR)
                                val sz = Size(screenR * 2f, screenR * 2f)
                                drawRect(Color(0xAA000000), tl, sz, style = Stroke(2.6f))
                                drawRect(ringColor, tl, sz, style = Stroke(1.3f))
                            } else {
                                drawCircle(Color(0xAA000000), radius = screenR, center = ptr, style = Stroke(2.6f))
                                drawCircle(ringColor, radius = screenR, center = ptr, style = Stroke(1.3f))
                                if (brushHardness < 0.96f && screenR > 8f) {
                                    drawCircle(
                                        color = ringColor.copy(alpha = 0.45f),
                                        radius = (screenR * brushHardness).coerceAtLeast(1.5f),
                                        center = ptr,
                                        style = Stroke(1f),
                                    )
                                }
                            }
                        }
                    }
                }

                Box(Modifier.width(1.dp).fillMaxHeight().background(LiteGraphTheme.PanelBorder))

                // ---- Right Inspector Sidebar ----
                val scrollState = rememberScrollState()
                Box(
                    modifier = Modifier
                        .width(262.dp)
                        .fillMaxHeight()
                        .background(LiteGraphTheme.PanelBg),
                ) {
                    Column(
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                        modifier = Modifier
                            .fillMaxSize()
                            .verticalScroll(scrollState)
                            .padding(start = 12.dp, top = 12.dp, bottom = 12.dp, end = 16.dp),
                    ) {
                    // Brush Settings
                    SettingsSectionTitle("BRUSH SETTINGS")

                    MaskSliderControl(
                        label = "Size",
                        valueText = "${brushRadius.roundToInt()} px",
                        value = brushRadius,
                        valueRange = 2f..300f,
                        onValueChange = { brushRadius = it },
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.fillMaxWidth()) {
                        for (preset in listOf(10f, 25f, 60f, 120f, 220f)) {
                            val active = abs(brushRadius - preset) < 3f
                            MaskPillChip("${preset.toInt()}", active, Modifier.weight(1f)) {
                                brushRadius = preset
                            }
                        }
                    }

                    MaskSliderControl(
                        label = "Hardness",
                        valueText = "${(brushHardness * 100f).roundToInt()}%",
                        value = brushHardness,
                        valueRange = 0f..1f,
                        onValueChange = { brushHardness = it },
                    )

                    MaskSliderControl(
                        label = "Opacity",
                        valueText = "${(brushOpacity * 100f).roundToInt()}%",
                        value = brushOpacity,
                        valueRange = 0.1f..1f,
                        onValueChange = { brushOpacity = it },
                    )

                    Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
                        for (sh in MaskBrushShape.entries) {
                            MaskPillChip(sh.label, brushShape == sh, Modifier.weight(1f)) {
                                brushShape = sh
                            }
                        }
                    }

                    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

                    // Mask Overlay Display
                    SettingsSectionTitle("MASK OVERLAY")
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        val rows = MaskOverlayStyle.entries.chunked(2)
                        for (pair in rows) {
                            Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
                                for (st in pair) {
                                    MaskPillChip(st.label, overlayStyle == st, Modifier.weight(1f)) {
                                        overlayStyle = st
                                        engine.overlayStyle = st
                                        engine.rebuildOverlayFull()
                                        maskRevision++
                                    }
                                }
                            }
                        }
                    }

                    if (overlayStyle != MaskOverlayStyle.CUTOUT) {
                        MaskSliderControl(
                            label = "Overlay Alpha",
                            valueText = "${(overlayOpacity * 100f).roundToInt()}%",
                            value = overlayOpacity,
                            valueRange = 0.2f..1f,
                            onValueChange = {
                                overlayOpacity = it
                                engine.overlayOpacity = it
                                engine.rebuildOverlayFull()
                                maskRevision++
                            },
                        )
                    }

                    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

                    // Mask Operations
                    SettingsSectionTitle("MASK OPERATIONS")
                    Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
                        SidebarActionChip("Invert", modifier = Modifier.weight(1f)) {
                            engine.invertAll(); maskRevision++
                        }
                        SidebarActionChip("Clear", modifier = Modifier.weight(1f)) {
                            engine.clearAll(); maskRevision++
                        }
                        SidebarActionChip("Fill All", modifier = Modifier.weight(1f)) {
                            engine.fillAll(); maskRevision++
                        }
                    }

                    val morphPx = morphRadius.roundToInt().coerceIn(1, 64)
                    MaskSliderControl(
                        label = "Grow / Shrink Radius",
                        valueText = "$morphPx px",
                        value = morphRadius,
                        valueRange = 1f..64f,
                        onValueChange = { morphRadius = it },
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
                        SidebarActionChip("Grow +${morphPx}px", modifier = Modifier.weight(1f)) {
                            engine.morph(+morphPx); maskRevision++
                        }
                        SidebarActionChip("Shrink -${morphPx}px", modifier = Modifier.weight(1f)) {
                            engine.morph(-morphPx); maskRevision++
                        }
                    }

                    val featherPx = featherRadius.roundToInt().coerceIn(1, 64)
                    MaskSliderControl(
                        label = "Feather Radius",
                        valueText = "$featherPx px",
                        value = featherRadius,
                        valueRange = 1f..64f,
                        onValueChange = { featherRadius = it },
                    )
                    SidebarActionChip("Apply Feather (${featherPx}px)", modifier = Modifier.fillMaxWidth()) {
                        engine.feather(featherPx); maskRevision++
                    }

                    HorizontalDivider(color = LiteGraphTheme.PanelBorder)

                    // Coverage & Shortcuts
                    val pct = remember(maskRevision) { engine.maskedPercent() }
                    Row(modifier = Modifier.fillMaxWidth()) {
                        Text("Masked area", color = LiteGraphTheme.TextSecondary, fontSize = 10.5.sp, modifier = Modifier.weight(1f))
                        Text(
                            "%.1f%%".format(pct),
                            color = if (pct > 0.05f) LiteGraphTheme.AccentGreen else LiteGraphTheme.TextSecondary,
                            fontSize = 10.5.sp,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                        )
                    }

                    Column(
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(5.dp))
                            .background(Color(0xFF1A1C22))
                            .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                            .padding(8.dp),
                    ) {
                        Text("SHORTCUTS", color = LiteGraphTheme.TextSecondary, fontSize = 9.sp, fontWeight = FontWeight.Bold)
                        Text(
                            "LMB: Paint  •  RMB: Erase\nMMB / Space+Drag: Pan\nWheel: Zoom  •  Shift+Wheel: Size\n[ / ]: Brush Size  •  B/E/R/L/G/H\nI: Invert  •  C: Clear  •  F: Fit\nCtrl+Z/Y: Undo/Redo  •  Ctrl+S: Save",
                            color = LiteGraphTheme.TextSecondary.copy(alpha = 0.85f),
                            fontSize = 9.5.sp,
                            lineHeight = 13.5.sp,
                        )
                    }
                    }
                    VerticalScrollbar(
                        adapter = rememberScrollbarAdapter(scrollState),
                        modifier = Modifier.align(Alignment.CenterEnd).fillMaxHeight().padding(end = 3.dp, top = 6.dp, bottom = 6.dp),
                        style = LiteGraphTheme.ScrollbarStyleDark,
                    )
                }
            }
        }
    }
}

@Composable
private fun MaskToolIcon(tool: MaskTool, tint: Color) {
    when (tool) {
        MaskTool.BRUSH -> Icon(
            imageVector = Icons.Rounded.Brush,
            contentDescription = tool.label,
            tint = tint,
            modifier = Modifier.size(18.dp),
        )
        MaskTool.FILL -> Icon(
            imageVector = Icons.Rounded.FormatColorFill,
            contentDescription = tool.label,
            tint = tint,
            modifier = Modifier.size(18.dp),
        )
        MaskTool.PAN -> Icon(
            imageVector = Icons.Rounded.PanTool,
            contentDescription = tool.label,
            tint = tint,
            modifier = Modifier.size(18.dp),
        )
        MaskTool.ERASER -> Canvas(modifier = Modifier.size(18.dp)) {
            val w = size.width
            val h = size.height
            // Classic angled block eraser vector
            val body = Path().apply {
                moveTo(w * 0.56f, h * 0.14f)
                lineTo(w * 0.88f, h * 0.46f)
                lineTo(w * 0.44f, h * 0.86f)
                lineTo(w * 0.24f, h * 0.86f)
                lineTo(w * 0.12f, h * 0.74f)
                lineTo(w * 0.12f, h * 0.58f)
                close()
            }
            val tip = Path().apply {
                moveTo(w * 0.34f, h * 0.36f)
                lineTo(w * 0.66f, h * 0.66f)
                lineTo(w * 0.44f, h * 0.86f)
                lineTo(w * 0.24f, h * 0.86f)
                lineTo(w * 0.12f, h * 0.74f)
                lineTo(w * 0.12f, h * 0.58f)
                close()
            }
            drawPath(tip, tint.copy(alpha = 0.88f))
            drawPath(body, tint, style = Stroke(width = 1.6f, join = StrokeJoin.Round))
            // Ground erase line
            drawLine(
                color = tint,
                start = Offset(w * 0.44f, h * 0.86f),
                end = Offset(w * 0.88f, h * 0.86f),
                strokeWidth = 1.6f,
                cap = StrokeCap.Round,
            )
        }
        MaskTool.RECT -> Canvas(modifier = Modifier.size(18.dp)) {
            val pad = size.width * 0.14f
            val w = size.width - pad * 2f
            val h = size.height - pad * 2f
            drawRect(
                color = tint.copy(alpha = 0.18f),
                topLeft = Offset(pad, pad),
                size = Size(w, h),
            )
            drawRect(
                color = tint,
                topLeft = Offset(pad, pad),
                size = Size(w, h),
                style = Stroke(
                    width = 1.6f,
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(4.2f, 2.6f), 0f),
                ),
            )
            // Corner handles
            val r = 1.8f
            drawCircle(tint, r, Offset(pad, pad))
            drawCircle(tint, r, Offset(pad + w, pad))
            drawCircle(tint, r, Offset(pad, pad + h))
            drawCircle(tint, r, Offset(pad + w, pad + h))
        }
        MaskTool.LASSO -> Canvas(modifier = Modifier.size(18.dp)) {
            val w = size.width
            val h = size.height
            // Classic lasso loop + knot + trailing rope
            val loop = Path().apply {
                moveTo(w * 0.20f, h * 0.48f)
                cubicTo(w * 0.14f, h * 0.18f, w * 0.84f, h * 0.12f, w * 0.86f, h * 0.44f)
                cubicTo(w * 0.88f, h * 0.72f, w * 0.34f, h * 0.76f, w * 0.20f, h * 0.48f)
                close()
            }
            drawPath(loop, tint.copy(alpha = 0.14f))
            drawPath(loop, tint, style = Stroke(width = 1.6f, cap = StrokeCap.Round, join = StrokeJoin.Round))
            // Knot + rope tail
            drawCircle(tint, 2.2f, Offset(w * 0.42f, h * 0.67f))
            val tail = Path().apply {
                moveTo(w * 0.42f, h * 0.69f)
                cubicTo(w * 0.36f, h * 0.82f, w * 0.56f, h * 0.90f, w * 0.68f, h * 0.84f)
            }
            drawPath(tail, tint, style = Stroke(width = 1.6f, cap = StrokeCap.Round))
        }
    }
}

private fun DrawScope.drawCheckerboardRect(left: Float, top: Float, width: Float, height: Float, cellPx: Float) {
    val light = Color(0xFF2B2E36)
    val dark = Color(0xFF1F2128)
    drawRect(dark, Offset(left, top), Size(width, height))
    val cols = ceil(width / cellPx).toInt().coerceAtMost(240)
    val rows = ceil(height / cellPx).toInt().coerceAtMost(240)
    val stepX = width / cols.coerceAtLeast(1)
    val stepY = height / rows.coerceAtLeast(1)
    for (r in 0 until rows) {
        for (c in 0 until cols) {
            if ((r + c) and 1 == 0) {
                drawRect(
                    color = light,
                    topLeft = Offset(left + c * stepX, top + r * stepY),
                    size = Size(stepX + 0.5f, stepY + 0.5f),
                )
            }
        }
    }
}

@Composable
private fun MaskHeaderBtn(
    label: String,
    accent: Boolean = false,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .height(27.dp)
            .clip(RoundedCornerShape(5.dp))
            .background(
                when {
                    !enabled -> Color(0xFF1E2025)
                    accent -> LiteGraphTheme.AccentBlue
                    else -> LiteGraphTheme.WidgetBg
                }
            )
            .border(
                1.dp,
                when {
                    !enabled -> LiteGraphTheme.WidgetBorder.copy(alpha = 0.4f)
                    accent -> LiteGraphTheme.AccentBlue
                    else -> LiteGraphTheme.WidgetBorder
                },
                RoundedCornerShape(5.dp),
            )
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = 9.dp),
    ) {
        Text(
            text = label,
            color = when {
                !enabled -> LiteGraphTheme.TextSecondary.copy(alpha = 0.45f)
                accent -> Color.White
                else -> LiteGraphTheme.TextPrimary
            },
            fontSize = 11.sp,
            fontWeight = if (accent) FontWeight.SemiBold else FontWeight.Medium,
        )
    }
}

@Composable
private fun MaskPillChip(
    label: String,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .clip(RoundedCornerShape(4.dp))
            .background(if (selected) LiteGraphTheme.AccentBlue.copy(alpha = 0.24f) else LiteGraphTheme.WidgetBg)
            .border(1.dp, if (selected) LiteGraphTheme.AccentBlue else LiteGraphTheme.WidgetBorder, RoundedCornerShape(4.dp))
            .clickable(onClick = onClick)
            .padding(vertical = 4.dp, horizontal = 4.dp),
    ) {
        Text(
            text = label,
            color = if (selected) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
            fontSize = 10.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
            maxLines = 1,
        )
    }
}

@Composable
private fun MaskSliderControl(
    label: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit,
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(modifier = Modifier.fillMaxWidth()) {
            Text(label, color = LiteGraphTheme.TextPrimary, fontSize = 10.5.sp, modifier = Modifier.weight(1f))
            Text(valueText, color = LiteGraphTheme.AccentBlue, fontSize = 10.5.sp, fontFamily = FontFamily.Monospace)
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = valueRange,
            colors = SliderDefaults.colors(
                thumbColor = LiteGraphTheme.AccentBlue,
                activeTrackColor = LiteGraphTheme.AccentBlue,
                inactiveTrackColor = LiteGraphTheme.WidgetBg,
            ),
            modifier = Modifier.fillMaxWidth().height(24.dp),
        )
    }
}
