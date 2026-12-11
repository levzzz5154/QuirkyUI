package ai.quirkyui.ui.ext

import ai.quirkyui.core.FolderPaths
import ai.quirkyui.ui.client.ImageRef
import ai.quirkyui.ui.components.BBOX_NODE_TYPES
import ai.quirkyui.ui.components.BboxDataCodec
import ai.quirkyui.ui.components.BoundingBoxEditorWidget
import ai.quirkyui.ui.components.computeBboxEditorWorldHeight
import ai.quirkyui.ui.components.resolveBboxCanvasDims
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.UiNode
import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.VerticalScrollbar
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.rememberScrollbarAdapter
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.onPointerEvent
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import kotlinx.serialization.json.*
import java.io.File
import java.net.URI

/**
 * Built-in core frontend extensions registered automatically via the public [QuirkyUiExtension] API:
 * - [CoreFrontendNodesExtension]: `Reroute` (with live type propagation), `Note`, and `MarkdownNote`
 * - [BoundingBoxUiExtension]: interactive Skia Bounding Box Editor for `UC_CreateBoundingBoxes`
 */
object BuiltinFrontendExtensions {
    fun all(): List<QuirkyUiExtension> = listOf(
        CoreFrontendNodesExtension(),
        BoundingBoxUiExtension(),
    )
}

/**
 * Core LiteGraph virtual nodes (`Reroute`, `Note`, `MarkdownNote`) implemented purely on top of [QuirkyUiExtension].
 */
class CoreFrontendNodesExtension : QuirkyUiExtension {
    override val id: String = "quirky.core.frontend_nodes"
    override val name: String = "Core Frontend Nodes"

    override fun frontendNodes(): List<FrontendNodeSpec> = listOf(
        frontendNode("Reroute") {
            displayName = "Reroute"
            category = "utils"
            description = "Passes any wire cleanly through a routing waypoint with automatic slot type inference."
            input("", "*")
            output("", "*")
            defaultWidth = 90f
            minWidth = 70f
            addToCanvasContextMenu = true
            contextMenuLabel = "Add Reroute"
            compileBehavior = VirtualNodeCompileBehavior.PASSTHROUGH
        },
        frontendNode("Note") {
            displayName = "Note"
            category = "utils"
            description = "Sticky note annotation on the workflow canvas (ignored during execution)."
            stringWidget("text", default = "Note...", multiline = true)
            defaultWidth = 340f
            minWidth = 180f
            defaultColor = "#433820"
            defaultBgColor = "#2B2518"
            addToCanvasContextMenu = true
            contextMenuLabel = "Add Note"
            compileBehavior = VirtualNodeCompileBehavior.OMIT
        },
        frontendNode("MarkdownNote") {
            displayName = "Markdown Note"
            category = "utils"
            description = "Formatted workflow documentation note (ignored during execution)."
            stringWidget("text", default = "# Workflow Notes\nDescribe steps or tips here...", multiline = true)
            defaultWidth = 360f
            minWidth = 200f
            defaultColor = "#25364A"
            defaultBgColor = "#1B2430"
            compileBehavior = VirtualNodeCompileBehavior.OMIT
        },
    )

    override fun nodeRenderers(): List<NodeUiRenderer> = listOf(
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = setOf("Reroute")
            override fun defaultWidth(classType: String): Float = 90f
            override fun minWidth(node: UiNode): Float = 70f

            override fun onLinksChanged(node: UiNode, state: GraphEditorState) {
                // Propagate concrete wire type from incoming (or outgoing) link onto Reroute's slots
                val inSlot = node.inputs.firstOrNull() ?: return
                val outSlot = node.outputs.firstOrNull() ?: return
                val incomingType = inSlot.linkId?.let { lid ->
                    state.links.firstOrNull { it.id == lid }?.type
                }?.takeIf { it != "*" && !it.equals("ANY", ignoreCase = true) }
                val outgoingType = state.links.firstOrNull { it.originId == node.id && it.originSlot == 0 }?.type
                    ?.takeIf { it != "*" && !it.equals("ANY", ignoreCase = true) }
                val resolved = incomingType ?: outgoingType ?: "*"
                inSlot.type = resolved
                outSlot.type = resolved
            }
        },
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = setOf("MarkdownNote")
            override fun defaultWidth(classType: String): Float = 380f
            override fun minWidth(node: UiNode): Float = 200f
            override fun hiddenWidgetNames(node: UiNode): Set<String> = setOf("text")
            override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float = 140f

            @OptIn(ExperimentalComposeUiApi::class)
            @Composable
            override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
                val widget = ctx.node.widgets.firstOrNull { it.name == "text" } ?: return
                var isEditing by remember(ctx.node.id) { mutableStateOf(false) }
                var textBeforeSnap by remember(ctx.node.id) { mutableStateOf<GraphEditorState.GraphHistorySnapshot?>(null) }
                val scroll = rememberScrollState()
                val showScrollbar = scroll.maxValue > 0
                val bodyHeightDp = with(ctx.density) { (ctx.node.height - 34f).coerceAtLeast(110f).toDp() }

                Box(
                    modifier = modifier
                        .height(bodyHeightDp)
                        .padding(horizontal = 6.dp, vertical = 4.dp)
                        .clip(RoundedCornerShape(5.dp))
                        .background(Color(0xFF14181F))
                        .border(1.dp, Color(0xFF2B3544), RoundedCornerShape(5.dp))
                        .onPointerEvent(PointerEventType.Scroll) { e ->
                            if (scroll.maxValue > 0) e.changes.forEach { it.consume() }
                        }
                ) {
                    if (isEditing) {
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .verticalScroll(scroll)
                                .padding(start = 8.dp, top = 24.dp, bottom = 8.dp, end = if (showScrollbar) 14.dp else 8.dp)
                        ) {
                            BasicTextField(
                                value = widget.value,
                                onValueChange = { widget.value = it },
                                textStyle = TextStyle(
                                    color = LiteGraphTheme.TextPrimary,
                                    fontSize = 11.sp,
                                    lineHeight = 15.sp,
                                    fontFamily = FontFamily.Monospace,
                                ),
                                cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(min = (bodyHeightDp - 36.dp).coerceAtLeast(60.dp))
                                    .onFocusChanged { fs ->
                                        ctx.state.isTextInputFocused = fs.isFocused
                                        if (fs.isFocused) {
                                            if (textBeforeSnap == null) textBeforeSnap = ctx.state.captureHistorySnapshot()
                                        } else {
                                            ctx.state.commitCapturedSnapshotIfChanged(textBeforeSnap, "Edit MarkdownNote")
                                            textBeforeSnap = null
                                        }
                                    },
                            )
                        }
                    } else {
                        Column(
                            verticalArrangement = Arrangement.spacedBy(5.dp),
                            modifier = Modifier
                                .fillMaxSize()
                                .verticalScroll(scroll)
                                .padding(start = 10.dp, top = 8.dp, bottom = 8.dp, end = if (showScrollbar) 14.dp else 10.dp)
                        ) {
                            MarkdownDocumentView(markdown = widget.value)
                        }
                    }

                    if (showScrollbar) {
                        VerticalScrollbar(
                            adapter = rememberScrollbarAdapter(scroll),
                            modifier = Modifier
                                .align(Alignment.CenterEnd)
                                .fillMaxHeight()
                                .padding(vertical = 2.dp, horizontal = 2.dp),
                            style = LiteGraphTheme.ScrollbarStyleDark,
                        )
                    }

                    // Subtle top-right Edit / Done toggle button
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(top = 4.dp, end = if (showScrollbar) 12.dp else 5.dp)
                            .clip(RoundedCornerShape(4.dp))
                            .background(if (isEditing) LiteGraphTheme.AccentBlue else Color(0xCC242C38))
                            .border(1.dp, Color(0x44FFFFFF), RoundedCornerShape(4.dp))
                            .clickable {
                                if (isEditing) {
                                    ctx.state.commitCapturedSnapshotIfChanged(textBeforeSnap, "Edit MarkdownNote")
                                    textBeforeSnap = null
                                    ctx.state.isTextInputFocused = false
                                }
                                isEditing = !isEditing
                            }
                            .padding(horizontal = 6.dp, vertical = 2.dp)
                    ) {
                        Text(
                            text = if (isEditing) "Done" else "Edit",
                            color = Color.White,
                            fontSize = 9.5.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }
            }
        },
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = setOf("PreviewAny", "ShowText|pysssss")
            override fun defaultWidth(classType: String): Float = 280f
            override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float = 76f

            override fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {
                val arr = uiPayload["text"] as? JsonArray ?: return
                val joined = arr.mapNotNull { (it as? JsonPrimitive)?.contentOrNull }.joinToString("\n")
                node.extState["previewAny.text"] = joined
                node.height = maxOf(node.height, state.computeNodeMinHeight(node))
            }

            @Composable
            override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
                val text = (ctx.node.extState["previewAny.text"] as? String)
                    ?: "(run workflow to preview output)"
                Box(
                    modifier = modifier
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                        .heightIn(min = 64.dp, max = 160.dp)
                        .clip(RoundedCornerShape(5.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                        .padding(7.dp),
                ) {
                    Text(
                        text = text,
                        color = if (ctx.node.extState["previewAny.text"] != null) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                        fontSize = 11.sp,
                        lineHeight = 14.sp,
                    )
                }
            }
        },
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = setOf(
                "SaveAudio", "SaveAudioMP3", "SaveAudioOpus", "SaveAudioAdvanced", "PreviewAudio",
            )
            override fun defaultWidth(classType: String): Float = 320f
            override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float = 56f

            override fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {
                val arr = uiPayload["audio"] as? JsonArray ?: return
                val first = arr.lastOrNull() as? JsonObject ?: return
                val filename = first["filename"]?.jsonPrimitive?.contentOrNull ?: return
                val subfolder = first["subfolder"]?.jsonPrimitive?.contentOrNull.orEmpty()
                val type = first["type"]?.jsonPrimitive?.contentOrNull ?: "output"
                val baseDir = when (type) {
                    "temp" -> FolderPaths.tempDir
                    "input" -> FolderPaths.inputDir
                    else -> FolderPaths.outputDir
                }
                val file = if (subfolder.isNotBlank()) File(File(baseDir, subfolder), filename) else File(baseDir, filename)
                node.extState["audio.filename"] = if (subfolder.isNotBlank()) "$subfolder/$filename" else filename
                node.extState["audio.path"] = file.absolutePath
                node.height = maxOf(node.height, state.computeNodeMinHeight(node))
            }

            @Composable
            override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
                val label = ctx.node.extState["audio.filename"] as? String
                val path = ctx.node.extState["audio.path"] as? String
                var activeProc by remember(ctx.node.id) { mutableStateOf<Process?>(null) }
                val isPlaying = activeProc?.isAlive == true

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = modifier
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                        .height(42.dp)
                        .clip(RoundedCornerShape(5.dp))
                        .background(LiteGraphTheme.WidgetBg)
                        .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(5.dp))
                        .padding(horizontal = 8.dp),
                ) {
                    if (path != null && File(path).isFile) {
                        Box(
                            contentAlignment = Alignment.Center,
                            modifier = Modifier
                                .clip(RoundedCornerShape(4.dp))
                                .background(if (isPlaying) LiteGraphTheme.AccentRed else Color(0xFF2B6B65))
                                .clickable {
                                    if (activeProc?.isAlive == true) {
                                        runCatching { activeProc?.destroyForcibly() }
                                        activeProc = null
                                    } else {
                                        activeProc = runCatching {
                                            ProcessBuilder("ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path)
                                                .redirectErrorStream(true)
                                                .start()
                                        }.getOrElse {
                                            runCatching { java.awt.Desktop.getDesktop().open(File(path)) }
                                            null
                                        }
                                    }
                                }
                                .padding(horizontal = 8.dp, vertical = 4.dp),
                        ) {
                            Text(
                                text = if (isPlaying) "Stop" else "Play",
                                color = Color.White,
                                fontSize = 10.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }
                    Text(
                        text = label ?: "(run workflow to generate audio)",
                        color = if (label != null) LiteGraphTheme.TextPrimary else LiteGraphTheme.TextSecondary,
                        fontSize = 10.5.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        },
    )
}

/**
 * Pure Compose Markdown renderer for `MarkdownNote` nodes supporting headings (`#`/`##`/`###`),
 * fenced code blocks, bullet lists, dividers, bold, italic, inline code, and clickable links.
 */
@Composable
private fun MarkdownDocumentView(markdown: String) {
    val lines = remember(markdown) { markdown.lines() }
    var i = 0
    while (i < lines.size) {
        val raw = lines[i]
        val trimmed = raw.trim()
        when {
            trimmed.startsWith("```") -> {
                val codeLines = mutableListOf<String>()
                i++
                while (i < lines.size && !lines[i].trim().startsWith("```")) {
                    codeLines.add(lines[i])
                    i++
                }
                i++ // consume closing fence
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(4.dp))
                        .background(Color(0xFF0D1015))
                        .border(1.dp, Color(0xFF252D3A), RoundedCornerShape(4.dp))
                        .padding(horizontal = 8.dp, vertical = 6.dp)
                ) {
                    Text(
                        text = codeLines.joinToString("\n"),
                        color = Color(0xFFD0DAE8),
                        fontSize = 10.sp,
                        lineHeight = 14.sp,
                        fontFamily = FontFamily.Monospace,
                    )
                }
            }
            trimmed.isEmpty() -> {
                Spacer(Modifier.height(2.dp))
                i++
            }
            trimmed == "---" || trimmed == "***" -> {
                Box(Modifier.fillMaxWidth().height(1.dp).background(Color(0xFF2F3A4B)))
                i++
            }
            trimmed.startsWith("### ") -> {
                MarkdownInlineLine(trimmed.removePrefix("### "), fontSize = 11.5f, bold = true, color = Color(0xFF93C5FD))
                i++
            }
            trimmed.startsWith("## ") -> {
                MarkdownInlineLine(trimmed.removePrefix("## "), fontSize = 12.5f, bold = true, color = Color(0xFFBAE6FD))
                i++
            }
            trimmed.startsWith("# ") -> {
                MarkdownInlineLine(trimmed.removePrefix("# "), fontSize = 13.5f, bold = true, color = Color(0xFFF1F5F9))
                i++
            }
            trimmed.startsWith("- ") || trimmed.startsWith("* ") -> {
                val body = trimmed.substring(2)
                Row(horizontalArrangement = Arrangement.spacedBy(5.dp), modifier = Modifier.fillMaxWidth()) {
                    Text("•", color = Color(0xFF60A5FA), fontSize = 11.sp, lineHeight = 15.sp)
                    Box(Modifier.weight(1f)) {
                        MarkdownInlineLine(body, fontSize = 11f, bold = false, color = Color(0xFFD8DEE9))
                    }
                }
                i++
            }
            else -> {
                MarkdownInlineLine(raw, fontSize = 11f, bold = false, color = Color(0xFFD8DEE9))
                i++
            }
        }
    }
}

@Composable
private fun MarkdownInlineLine(text: String, fontSize: Float, bold: Boolean, color: Color) {
    val (annotated, firstUrl) = remember(text, bold, color) { parseInlineMarkdown(text) }
    val baseMod = if (firstUrl != null) {
        Modifier.clickable {
            runCatching { java.awt.Desktop.getDesktop().browse(URI(firstUrl)) }
        }
    } else Modifier
    Text(
        text = annotated,
        color = color,
        fontSize = fontSize.sp,
        lineHeight = (fontSize * 1.38f).sp,
        fontWeight = if (bold) FontWeight.SemiBold else FontWeight.Normal,
        modifier = baseMod,
    )
}

private val INLINE_MD_RE = Regex(
    """\[([^\]]+)]\((https?://[^)]+)\)|\*\*([^*]+)\*\*|`([^`]+)`|\*([^*]+)\*"""
)

private fun parseInlineMarkdown(src: String): Pair<AnnotatedString, String?> {
    var firstUrl: String? = null
    val out = buildAnnotatedString {
        var cursor = 0
        for (m in INLINE_MD_RE.findAll(src)) {
            if (m.range.first > cursor) {
                append(src.substring(cursor, m.range.first))
            }
            val linkText = m.groups[1]?.value
            val linkUrl = m.groups[2]?.value
            val boldText = m.groups[3]?.value
            val codeText = m.groups[4]?.value
            val italicText = m.groups[5]?.value
            when {
                linkText != null && linkUrl != null -> {
                    if (firstUrl == null) firstUrl = linkUrl
                    pushStyle(SpanStyle(color = Color(0xFF60A5FA), textDecoration = TextDecoration.Underline))
                    append(linkText)
                    pop()
                }
                boldText != null -> {
                    pushStyle(SpanStyle(fontWeight = FontWeight.Bold, color = Color(0xFFF8FAFC)))
                    append(boldText)
                    pop()
                }
                codeText != null -> {
                    pushStyle(
                        SpanStyle(
                            fontFamily = FontFamily.Monospace,
                            background = Color(0xFF252D3B),
                            color = Color(0xFF7DD3FC),
                        )
                    )
                    append(" $codeText ")
                    pop()
                }
                italicText != null -> {
                    pushStyle(SpanStyle(fontStyle = FontStyle.Italic))
                    append(italicText)
                    pop()
                }
            }
            cursor = m.range.last + 1
        }
        if (cursor < src.length) {
            append(src.substring(cursor))
        }
    }
    return out to firstUrl
}

/**
 * Frontend UI extension for Silveroxides' `UC_CreateBoundingBoxes` / `CreateBoundingBoxesNodes1` / `CreateBoundingBoxes`.
 * Demonstrates custom Compose body rendering, hidden JSON widget, search popup preview, backend `ui` payload sync,
 * and drag-and-drop OS image handling through the public [QuirkyUiExtension] API.
 */
class BoundingBoxUiExtension : QuirkyUiExtension {
    override val id: String = "quirky.builtin.bbox_editor"
    override val name: String = "Bounding Box Editor UI"

    override fun nodeRenderers(): List<NodeUiRenderer> = listOf(
        object : NodeUiRenderer {
            override val nodeTypes: Set<String> = BBOX_NODE_TYPES
            override val hiddenFromSearchTypes: Set<String> = setOf("CreateBoundingBoxesNodes1")
            override val hasSearchPreview: Boolean = true

            override fun defaultWidth(classType: String): Float = 560f
            override fun minWidth(node: UiNode): Float = 360f
            override fun minLoadedWidth(classType: String): Float = 560f

            override fun hiddenWidgetNames(node: UiNode): Set<String> = setOf("box_data")

            override fun suppressesDefaultPreview(node: UiNode): Boolean = true

            override fun extraBodyHeight(node: UiNode, state: GraphEditorState): Float {
                val (cw, ch) = resolveBboxCanvasDims(node, state)
                val boxCount = BboxDataCodec.parse(node.widgets.firstOrNull { it.name == "box_data" }?.value, cw, ch).boxes.size
                return computeBboxEditorWorldHeight(node.width, boxCount)
            }

            @Composable
            override fun RenderBody(ctx: NodeRenderContext, modifier: Modifier) {
                BoundingBoxEditorWidget(
                    node = ctx.node,
                    state = ctx.state,
                    density = ctx.density,
                    modifier = modifier,
                )
            }

            @Composable
            override fun RenderSearchPreview(classType: String, modifier: Modifier) {
                Box(
                    modifier = modifier
                        .fillMaxWidth()
                        .padding(start = 7.dp, end = 7.dp, bottom = 7.dp)
                        .height(64.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(Color(0xFF17191D))
                        .border(1.dp, Color(0x33FFFFFF), RoundedCornerShape(4.dp)),
                ) {
                    Box(
                        modifier = Modifier
                            .offset(14.dp, 10.dp)
                            .size(64.dp, 44.dp)
                            .background(Color(0x28FF6B6B))
                            .border(1.2.dp, Color(0xFFFF6B6B)),
                    )
                    Box(
                        modifier = Modifier
                            .offset(96.dp, 22.dp)
                            .size(56.dp, 32.dp)
                            .background(Color(0x284ECDC4))
                            .border(1.2.dp, Color(0xFF4ECDC4)),
                    )
                    Text(
                        text = "Interactive BBox Canvas",
                        color = Color(0xAAFFFFFF),
                        fontSize = 8.5.sp,
                        modifier = Modifier.align(Alignment.BottomEnd).padding(4.dp),
                    )
                }
            }

            override fun onExecuted(node: UiNode, uiPayload: JsonObject, state: GraphEditorState) {
                val bboxPayload = uiPayload["uc_bounding_boxes_editor"]?.jsonArray?.firstOrNull() as? JsonObject ?: return
                val dimsArr = bboxPayload["dims"] as? JsonArray
                if (dimsArr != null && dimsArr.size == 2) {
                    val dw = dimsArr[0].jsonPrimitive.intOrNull
                    val dh = dimsArr[1].jsonPrimitive.intOrNull
                    if (dw != null && dh != null) node.bboxDims = dw to dh
                }
                val bgObj = bboxPayload["background"] as? JsonObject
                if (bgObj != null) {
                    val fn = bgObj["filename"]?.jsonPrimitive?.contentOrNull
                    if (fn != null) {
                        val ref = ImageRef(
                            filename = fn,
                            subfolder = bgObj["subfolder"]?.jsonPrimitive?.contentOrNull ?: "",
                            type = bgObj["type"]?.jsonPrimitive?.contentOrNull ?: "temp",
                        )
                        state.scope.launch {
                            val key = "${ref.type}/${ref.subfolder}/${ref.filename}"
                            val bmp = state.imageCache[key] ?: state.client.fetchImage(ref)?.also { state.putCachedImage(key, it) }
                            node.bboxBackgroundBitmap = bmp
                        }
                    }
                } else {
                    node.bboxBackgroundBitmap = null
                }
                val inRegions = bboxPayload["input_regions"] as? JsonArray
                val upstreamChanged = bboxPayload["upstream_changed"]?.jsonPrimitive?.booleanOrNull == true
                val boxWidget = node.widgets.firstOrNull { it.name == "box_data" }
                if (inRegions != null && boxWidget != null) {
                    val (cw, ch) = resolveBboxCanvasDims(node, state)
                    val cur = BboxDataCodec.parse(boxWidget.value, cw, ch)
                    if (upstreamChanged || cur.boxes.isEmpty()) {
                        val parsedIn = BboxDataCodec.parse(Json.encodeToString(JsonArray.serializer(), inRegions), cw, ch)
                        boxWidget.value = BboxDataCodec.serialize(
                            cur.copy(boxes = parsedIn.boxes, lastIncoming = inRegions)
                        )
                    }
                }
            }

            override fun fileDropHint(node: UiNode, state: GraphEditorState): String =
                "Drop image as background for ${node.title}"

            override fun onFilesDropped(ctx: NodeFileDropContext): Boolean {
                val imageFile = ctx.files.firstOrNull { ctx.state.isImageFilename(it.name) } ?: return false
                ctx.state.scope.launch {
                    val bytes = runCatching { imageFile.readBytes() }.getOrNull() ?: return@launch
                    attachDroppedBackground(ctx.node, ctx.state, imageFile.name, bytes)
                }
                return true
            }

            override fun onImageBytesDropped(ctx: NodeImageBytesDropContext): Boolean {
                ctx.state.scope.launch {
                    attachDroppedBackground(ctx.node, ctx.state, ctx.filename, ctx.bytes)
                }
                return true
            }

            private suspend fun attachDroppedBackground(
                node: UiNode,
                state: GraphEditorState,
                filename: String,
                bytes: ByteArray,
            ) {
                val (uploadedName, bmp) = state.uploadAndDecodeInputImage(filename, bytes)
                val loadNode = state.addNode("LoadImage", node.x - 330f, node.y)
                state.applyUploadedImageToNode(loadNode, uploadedName, bmp)
                val bgSlot = node.inputs.indexOfFirst { it.name == "background" }
                if (bgSlot >= 0) state.connect(loadNode.id, 0, node.id, bgSlot)
                if (bmp != null) {
                    node.bboxBackgroundBitmap = bmp
                    node.bboxDims = bmp.width to bmp.height
                }
                state.statusMessage = "Loaded '$uploadedName' as background for ${node.title}"
                runCatching { state.client.fetchObjectInfo()?.let { state.schemas = it } }
            }
        },
    )
}
