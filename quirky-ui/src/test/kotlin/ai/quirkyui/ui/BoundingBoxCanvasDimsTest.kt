package ai.quirkyui.ui

import ai.quirkyui.core.NodeRegistry
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.server.QuirkyServer
import ai.quirkyui.ui.canvas.completeLinkDrop
import ai.quirkyui.ui.canvas.computeVisibleWidgetBounds
import ai.quirkyui.ui.canvas.findLinkSnapTarget
import ai.quirkyui.ui.client.QuirkyApiClient
import ai.quirkyui.ui.components.resolveBboxCanvasDims
import ai.quirkyui.ui.state.DraggingLink
import ai.quirkyui.ui.state.GraphEditorState
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.ImageBitmap
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonPrimitive
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.net.ServerSocket

class BoundingBoxCanvasDimsTest {

    @Test
    fun `linked width and height ignore stale hidden widget values and resolve live and executed dims`() = runBlocking {
        val port = ServerSocket(0).use { it.localPort }
        val registry = NodeRegistry().also { BuiltinNodes.registerAll(it) }
        val customDir = File("../custom_nodes").takeIf { it.isDirectory } ?: File("custom_nodes")
        val server = QuirkyServer(
            host = "127.0.0.1",
            port = port,
            registry = registry,
            customNodeManager = CustomNodeManager(registry, customDir),
        )
        server.start(wait = false)

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        try {
            val state = GraphEditorState(client, scope)
            state.refreshFromServer(loadTemplateIfEmpty = false)

            // 1. LoadImage (768x1152) -> GetImageSize -> UC_CreateBoundingBoxes (stale widgets 944x1024)
            val loadImg = state.addNode("LoadImage", 0f, 0f)
            loadImg.previewImages = listOf(ImageBitmap(768, 1152))

            val getSize = state.addNode("GetImageSize", 260f, 0f)
            state.connect(loadImg.id, 0, getSize.id, 0)

            val bbox = state.addNode(
                "UC_CreateBoundingBoxes",
                520f,
                0f,
                mapOf("width" to "944", "height" to "1024"),
            )
            // Before linking: unlinked explicit widget values win
            assertEquals(944 to 1024, resolveBboxCanvasDims(bbox, state))

            // Convert width & height to inputs and wire from GetImageSize
            val wSlot = state.convertWidgetToInput(bbox.id, "width")!!
            val hSlot = state.convertWidgetToInput(bbox.id, "height")!!
            state.connect(getSize.id, 0, bbox.id, wSlot)
            state.connect(getSize.id, 1, bbox.id, hSlot)

            // Live resolution immediately picks up 768x1152 instead of stale 944x1024
            assertEquals(768 to 1152, resolveBboxCanvasDims(bbox, state))

            // Prompt graph passes linked width & height references (not stale widget literals)
            val prompt = state.buildPromptGraph()
            val bboxPromptNode = prompt[bbox.id.toString()]!!
            val widthRef = bboxPromptNode.inputs["width"] as? JsonArray
            val heightRef = bboxPromptNode.inputs["height"] as? JsonArray
            assertTrue(widthRef != null && widthRef[0].jsonPrimitive.content == getSize.id.toString() && widthRef[1].jsonPrimitive.int == 0)
            assertTrue(heightRef != null && heightRef[0].jsonPrimitive.content == getSize.id.toString() && heightRef[1].jsonPrimitive.int == 1)

            // 2. Linked to PrimitiveInt through Reroute -> resolves primitive value
            val primW = state.addNode("PrimitiveInt", 0f, 300f, mapOf("value" to "640"))
            val primH = state.addNode("PrimitiveInt", 0f, 400f, mapOf("value" to "896"))
            val rerouteW = state.addNode("Reroute", 200f, 300f)
            state.connect(primW.id, 0, rerouteW.id, 0)
            state.connect(rerouteW.id, 0, bbox.id, wSlot)
            state.connect(primH.id, 0, bbox.id, hSlot)
            assertEquals(640 to 896, resolveBboxCanvasDims(bbox, state))

            // 3. Linked to an upstream node without static preview -> backend bboxDims wins over bgBitmap and stale widgets
            val unexecutedImg = state.addNode("LoadImage", 0f, 600f) // no previewImages loaded
            val getSize2 = state.addNode("GetImageSize", 260f, 600f)
            state.connect(unexecutedImg.id, 0, getSize2.id, 0)
            state.connect(getSize2.id, 0, bbox.id, wSlot)
            state.connect(getSize2.id, 1, bbox.id, hSlot)
            bbox.bboxBackgroundBitmap = ImageBitmap(1024, 1024)
            bbox.bboxDims = 512 to 768
            assertEquals(512 to 768, resolveBboxCanvasDims(bbox, state))

            // 4. Unlinked with widget value 0 -> falls back to background bitmap dims
            state.convertInputToWidget(bbox.id, "width")
            state.convertInputToWidget(bbox.id, "height")
            bbox.widgets.first { it.name == "width" }.value = "0"
            bbox.widgets.first { it.name == "height" }.value = "0"
            assertEquals(1024 to 1024, resolveBboxCanvasDims(bbox, state))

            // 5. Dragging an INT output wire directly onto a compatible widget auto-converts & connects it!
            val bounds = computeVisibleWidgetBounds(bbox, state)
            val widthBound = bounds.first { it.first.name == "width" }
            val dropPt = Offset(bbox.x + 80f, (widthBound.second + widthBound.third) * 0.5f)
            val drag = DraggingLink(
                fromNodeId = getSize.id,
                fromSlotIndex = 0,
                isFromOutput = true,
                type = "INT",
                currentWorldPos = dropPt,
            )
            val snap = findLinkSnapTarget(state, drag, dropPt)
            assertEquals(bbox.id, snap?.nodeId)
            assertEquals("width", snap?.widgetName)
            assertTrue(completeLinkDrop(state, drag, dropPt))
            assertTrue(bbox.widgets.first { it.name == "width" }.isConvertedToInput)
            assertTrue(bbox.inputs.any { it.name == "width" && it.fromWidget && it.linkId != null })
        } finally {
            client.close()
            scope.cancel()
            server.close()
        }
    }
}
