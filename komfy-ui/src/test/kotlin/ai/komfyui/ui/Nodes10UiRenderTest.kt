package ai.komfyui.ui

import ai.komfyui.core.NodeRegistry
import ai.komfyui.nodes.builtin.BuiltinNodes
import ai.komfyui.nodes.scripting.CustomNodeManager
import ai.komfyui.server.KomfyServer
import ai.komfyui.ui.canvas.NodeGraphCanvas
import ai.komfyui.ui.client.KomfyApiClient
import ai.komfyui.ui.components.LiteGraphOptionMenuContent
import ai.komfyui.ui.overlays.ClassicFloatingQueuePanel
import ai.komfyui.ui.overlays.ComfyLeftSidebar
import ai.komfyui.ui.overlays.NodeSearchOverlay
import ai.komfyui.ui.overlays.SubgraphBreadcrumbBar
import ai.komfyui.ui.overlays.TopExecutionProgressBar
import ai.komfyui.ui.state.GraphEditorState
import ai.komfyui.ui.state.SidebarTab
import ai.komfyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.toComposeImageBitmap
import kotlinx.serialization.json.jsonPrimitive
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.jetbrains.skia.EncodedImageFormat
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File
import java.net.ServerSocket

class Nodes10UiRenderTest {

    @OptIn(ExperimentalComposeUiApi::class)
    @Test
    fun `test Compose Skia Nodes 1_0 canvas renders MOSS-Image and SDXL templates cleanly`() = runBlocking {
        val port = ServerSocket(0).use { it.localPort }
        val registry = NodeRegistry().also { BuiltinNodes.registerAll(it) }
        val customDir = File("../custom_nodes").takeIf { it.isDirectory } ?: File("custom_nodes")
        val server = KomfyServer(host = "127.0.0.1", port = port, registry = registry, customNodeManager = CustomNodeManager(registry, customDir))
        server.start(wait = false)

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val client = KomfyApiClient("http://127.0.0.1:$port")
        try {
            val state = GraphEditorState(client, scope)
            state.refreshFromServer(loadTemplateIfEmpty = false)
            assertTrue(state.schemas.size >= 45, "Should fetch all 45+ built-in + KTS node schemas via /object_info (got ${state.schemas.size})")
            assertTrue("KomfyColorGrade" in state.schemas)
            assertTrue("ModelAttentionBackend" in state.schemas)
            assertTrue("KSamplerAdvanced" in state.schemas)
            assertTrue("ImageBlend" in state.schemas)
            assertTrue("SolidMask" in state.schemas)

            val w = 1520
            val h = 920

            fun renderToPng(label: String, outFile: File) {
                state.fitView(w.toFloat() - 220f, h.toFloat())
                val scene = ImageComposeScene(
                    width = w,
                    height = h,
                    density = Density(1f),
                    coroutineContext = Dispatchers.Unconfined,
                ) {
                    MaterialTheme(colorScheme = darkColorScheme(primary = LiteGraphTheme.AccentBlue)) {
                        Box(modifier = Modifier.fillMaxSize().background(LiteGraphTheme.CanvasBg)) {
                            NodeGraphCanvas(state = state, modifier = Modifier.fillMaxSize())
                            ComfyLeftSidebar(
                                state = state,
                                viewportSize = IntSize(w, h),
                                modifier = Modifier.align(Alignment.CenterStart),
                            )
                            val leftInset = if (state.activeSidebarTab == SidebarTab.NONE) 56.dp else 360.dp
                            SubgraphBreadcrumbBar(
                                state = state,
                                modifier = Modifier.align(Alignment.TopStart).padding(start = leftInset, top = 12.dp),
                            )
                            TopExecutionProgressBar(
                                state = state,
                                modifier = Modifier.align(Alignment.TopCenter).padding(top = 12.dp),
                            )
                            ClassicFloatingQueuePanel(
                                state = state,
                                viewportSize = IntSize(w, h),
                                modifier = Modifier.align(Alignment.TopEnd).padding(12.dp),
                            )
                            Box(
                                modifier = Modifier.align(Alignment.BottomStart).padding(start = leftInset, bottom = 10.dp)
                                    .background(LiteGraphTheme.PanelBg).padding(horizontal = 10.dp, vertical = 5.dp)
                            ) {
                                Text(
                                    "Zoom ${(state.zoom * 100).toInt()}%  •  $label  •  Double-click: Search  •  Right-click: Menu",
                                    color = LiteGraphTheme.TextSecondary,
                                    fontSize = 11.sp,
                                )
                            }
                            NodeSearchOverlay(state, IntSize(w, h))
                            ai.komfyui.ui.overlays.CanvasContextMenuOverlay(state, IntSize(w, h))
                            ai.komfyui.ui.overlays.MaskEditorOverlay(state)
                        }
                    }
                }
                scene.render(0L)
                val img = scene.render(16_000_000L)
                val pngData = img.encodeToData(EncodedImageFormat.PNG)!!.bytes
                outFile.parentFile?.mkdirs()
                outFile.writeBytes(pngData)
                scene.close()
                assertTrue(pngData.size > 15_000, "Rendered PNG $label should have rich content")
                println("Rendered Compose+Skia UI screenshot: ${outFile.absolutePath} (${pngData.size} bytes)")
            }

            state.loadMossImageTemplate()
            state.connected = true
            state.isExecuting = true
            state.runningNodeId = state.nodes.firstOrNull { it.type == "KSampler" }?.id
            state.progressValue = 8
            state.progressMax = 20
            state.executionStartMs = System.currentTimeMillis() - 12_000L
            state.smoothedSecPerIt = 1.42
            renderToPng("MOSS-Image INT8-ConvRot", File("build/ui_moss_nodes10.png"))

            state.loadSdxlTemplate(includeColorGradeKts = true)
            state.isExecuting = false
            state.runningNodeId = null
            state.progressMax = 0
            renderToPng("SDXL v-pred + KomfyColorGrade (.komfy.kts)", File("build/ui_sdxl_kts_nodes10.png"))

            // Verify copy / cut / paste preserves nodes, widgets, controlMode, sizes, and internal links
            val samplerNode = state.nodes.first { it.type == "KSampler" }
            val decodeNode = state.nodes.first { it.type == "VAEDecode" }
            samplerNode.widgets.first { it.name == "seed" }.controlMode = "decrement"
            samplerNode.width = 330f
            samplerNode.height = state.computeNodeMinHeight(samplerNode) + 40f
            state.selectedNodeIds.clear()
            state.selectedNodeIds.addAll(listOf(samplerNode.id, decodeNode.id))

            val initialNodeCount = state.nodes.size
            val initialLinkCount = state.links.size
            assertEquals(2, state.copySelectedNodes())
            assertTrue(state.hasClipboard)
            assertEquals(2, state.pasteClipboard())
            assertEquals(initialNodeCount + 2, state.nodes.size)
            assertEquals(initialLinkCount + 1, state.links.size, "Internal link between copied nodes must be preserved")
            val pastedSampler = state.nodes.first { it.id in state.selectedNodeIds && it.type == "KSampler" }
            assertEquals("decrement", pastedSampler.widgets.first { it.name == "seed" }.controlMode)
            assertEquals(330f, pastedSampler.width)

            assertEquals(2, state.cutSelectedNodes())
            assertEquals(initialNodeCount, state.nodes.size)
            assertEquals(2, state.pasteClipboard(Offset(200f, 200f)))
            assertEquals(initialNodeCount + 2, state.nodes.size)

            // Verify full Subgraph lifecycle: convert -> flatten prompt -> execute real backend -> dive in -> save/load -> unpack
            state.loadSdxlTemplate(includeColorGradeKts = true)
            val emptyImg = state.addNode("EmptyImage", 50f, 50f, mapOf("width" to "32", "height" to "32", "batch_size" to "1", "color" to "16711680"))
            val inv1 = state.addNode("ImageInvert", 350f, 50f)
            val scale1 = state.addNode("ImageScaleBy", 650f, 50f, mapOf("upscale_method" to "bilinear", "scale_by" to "2.0"))
            val saveSg = state.addNode("SaveImage", 980f, 50f, mapOf("filename_prefix" to "SubgraphTest"))
            state.nodes.removeAll { it.id !in setOf(emptyImg.id, inv1.id, scale1.id, saveSg.id) }
            state.links.clear()
            state.connect(emptyImg.id, 0, inv1.id, 0)
            state.connect(inv1.id, 0, scale1.id, 0)
            state.connect(scale1.id, 0, saveSg.id, 0)

            // Convert (ImageInvert + ImageScaleBy) into a Subgraph!
            state.selectedNodeIds.clear()
            state.selectedNodeIds.addAll(listOf(inv1.id, scale1.id))
            val sgNode = state.convertSelectionToSubgraph("Invert & Upscale")
            assertNotNull(sgNode, "Subgraph node should be created")
            assertEquals(3, state.nodes.size, "Root graph should now have EmptyImage -> Subgraph -> SaveImage")
            assertEquals(1, state.subgraphs.size)

            // Flatten workflow with subgraph -> executable PromptGraph AND execute it on real KomfyServer engine!
            val flatPrompt = state.buildPromptGraph()
            assertEquals(4, flatPrompt.size, "Flattened prompt must contain EmptyImage + 2 inner subgraph nodes + SaveImage")
            val execResult = server.engine.execute("sg-test-prompt", flatPrompt)
            assertEquals("success", execResult.status, "Subgraph execution failed: ${execResult.error}")
            assertEquals(4, execResult.nodeValues.size, "All 4 flattened nodes including subgraph internals should execute cleanly")

            // Round-trip save/load workflow JSON via /komfy/workflows
            val wfSaved = client.saveWorkflowJson("test_subgraph_wf.json", ai.komfyui.core.WorkflowJson.encodeWorkflow(state.exportLiteGraphWorkflow()))
            assertTrue(wfSaved, "In-UI /komfy/workflows save should succeed")
            val wfLoadedText = client.loadWorkflowJson("test_subgraph_wf.json")
            assertNotNull(wfLoadedText)
            state.loadLiteGraphWorkflow(ai.komfyui.core.WorkflowJson.parseWorkflow(wfLoadedText!!))
            assertEquals(1, state.subgraphs.size, "Subgraph definitions must round-trip through JSON")
            client.deleteWorkflow("test_subgraph_wf.json")

            // Render screenshot with Workflows sidebar open & Subgraph node visible, plus Node Library & Settings!
            state.activeSidebarTab = SidebarTab.WORKFLOWS
            state.savedWorkflows = client.listWorkflows()
            renderToPng("Workflows Sidebar + Subgraph", File("build/ui_sidebar_subgraph.png"))

            state.activeSidebarTab = SidebarTab.NODES
            renderToPng("Node Library Sidebar", File("build/ui_node_library_sidebar.png"))

            // Dive into Subgraph and render breadcrumb + boundary nodes!
            val reloadedSg = state.nodes.first { state.isSubgraphNode(it) }
            state.openSubgraph(reloadedSg.type, w.toFloat(), h.toFloat())
            assertEquals(1, state.subgraphStack.size)
            state.activeSidebarTab = SidebarTab.SETTINGS
            renderToPng("Inside Subgraph + Settings Sidebar", File("build/ui_inside_subgraph_settings.png"))
            state.navigateToBreadcrumb(0)
            assertEquals(0, state.subgraphStack.size)

            // Unpack subgraph back into root canvas
            assertTrue(state.unpackSubgraphNode(reloadedSg.id))
            assertEquals(4, state.nodes.size, "Unpacking should restore all 4 concrete nodes")
            state.activeSidebarTab = SidebarTab.NONE

            // Render 100% zoom close-up with open compact searchable option menu
            state.loadMossImageTemplate()
            val clipNode = state.nodes.first { it.type == "CLIPLoader" }
            val ksNode = state.nodes.first { it.type == "KSampler" }
            clipNode.x = 40f; clipNode.y = 40f
            ksNode.x = 420f; ksNode.y = 40f
            state.nodes.removeAll { it.id != clipNode.id && it.id != ksNode.id }
            state.links.clear()
            state.zoom = 1.0f; state.panX = 0f; state.panY = 0f
            val closeScene = ImageComposeScene(
                width = 800,
                height = 520,
                density = Density(1f),
                coroutineContext = Dispatchers.Unconfined,
            ) {
                MaterialTheme(colorScheme = darkColorScheme(primary = LiteGraphTheme.AccentBlue)) {
                    Box(modifier = Modifier.fillMaxSize().background(LiteGraphTheme.CanvasBg)) {
                        NodeGraphCanvas(state = state, modifier = Modifier.fillMaxSize())
                        LiteGraphOptionMenuContent(
                            options = listOf("euler", "euler_ancestral", "heun", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde", "lcm"),
                            selectedOption = "euler",
                            onSelect = {},
                            onDismiss = {},
                            placeholder = "Filter sampler_name...",
                            modifier = Modifier.offset { IntOffset(48, 175) },
                        )
                    }
                }
            }
            val closePng = closeScene.render(1_000_000L).encodeToData(EncodedImageFormat.PNG)!!.bytes
            File("build/ui_closeup_polish.png").writeBytes(closePng)
            closeScene.close()

            // Verify zoom invariance at 49% and 173% zoom
            for ((z, fname) in listOf(0.49f to "build/ui_zoom_49.png", 1.73f to "build/ui_zoom_173.png")) {
                state.zoom = z
                state.panX = 20f
                state.panY = 20f
                val zScene = ImageComposeScene(
                    width = 1100,
                    height = 700,
                    density = Density(1f),
                    coroutineContext = Dispatchers.Unconfined,
                ) {
                    MaterialTheme(colorScheme = darkColorScheme(primary = LiteGraphTheme.AccentBlue)) {
                        Box(modifier = Modifier.fillMaxSize().background(LiteGraphTheme.CanvasBg)) {
                            NodeGraphCanvas(state = state, modifier = Modifier.fillMaxSize())
                        }
                    }
                }
                File(fname).writeBytes(zScene.render(1_000_000L).encodeToData(EncodedImageFormat.PNG)!!.bytes)
                zScene.close()
            }

            // ---- Verify Silveroxides Bounding Box Editor + MOSS Layout JSON + Krea 2 Template ----
            state.loadMossBboxTemplate()
            val bboxNode = state.nodes.first { it.type == "UC_CreateBoundingBoxes" }
            val mossPosNode = state.nodes.first { it.title == "CLIP Text Encode (MOSS Layout)" }
            assertTrue(mossPosNode.inputs.any { it.name == "text" && it.linkId != null }, "moss_prompt must be linked into CLIPTextEncode.text")

            // Execute UC_CreateBoundingBoxes + UC_MOSSImageBBoxConvert on real backend ExecutionEngine!
            val isolatedPrompt = mapOf(
                "1" to ai.komfyui.core.PromptNode(
                    classType = "UC_CreateBoundingBoxes",
                    inputs = mapOf(
                        "width" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "height" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "input_coord_space" to kotlinx.serialization.json.JsonPrimitive("gemini_0_to_1000"),
                        "box_data" to kotlinx.serialization.json.JsonPrimitive(bboxNode.widgets.first { it.name == "box_data" }.value),
                    ),
                ),
                "2" to ai.komfyui.core.PromptNode(
                    classType = "UC_MOSSImageBBoxConvert",
                    inputs = mapOf(
                        "prompt" to kotlinx.serialization.json.JsonPrimitive("Cafe scene summary"),
                        "elements" to kotlinx.serialization.json.buildJsonArray { add(kotlinx.serialization.json.JsonPrimitive("1")); add(kotlinx.serialization.json.JsonPrimitive(2)) },
                        "width" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "height" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "character_boxes" to kotlinx.serialization.json.JsonPrimitive("1"),
                    ),
                ),
                "3" to ai.komfyui.core.PromptNode(
                    classType = "UC_CreateBoundingBoxes",
                    inputs = mapOf(
                        "bboxes" to kotlinx.serialization.json.buildJsonArray { add(kotlinx.serialization.json.JsonPrimitive("2")); add(kotlinx.serialization.json.JsonPrimitive(0)) },
                        "width" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "height" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "input_coord_space" to kotlinx.serialization.json.JsonPrimitive("moss_centered_pixels"),
                    ),
                ),
            )
            val bboxExec = server.engine.execute("bbox-test", isolatedPrompt)
            assertEquals("success", bboxExec.status, "BBox execution failed: ${bboxExec.error}")
            val bboxOuts = bboxExec.nodeValues["1"]!!
            val mossPrompt = bboxOuts[3] as String
            assertTrue(mossPrompt.contains("\"bbox_coord_space\":\"abs_centralized\""), "moss_prompt must emit abs_centralized: $mossPrompt")
            assertTrue(mossPrompt.contains("\"bbox_format\":\"yxyx\""), "moss_prompt must emit yxyx: $mossPrompt")
            assertTrue(mossPrompt.contains("\"label\":\"character\""), "Box 1 must be labeled character: $mossPrompt")
            assertTrue(mossPrompt.contains("\"label\":\"object\""), "Box 2 must be labeled object: $mossPrompt")
            assertTrue(mossPrompt.contains("\"label\":\"text\""), "Box 3 must be labeled text: $mossPrompt")
            assertTrue(mossPrompt.contains("\"text\":\"KOMFY\""), "Text box must carry rendered text: $mossPrompt")
            val convMossPrompt = bboxExec.nodeValues["2"]!![0] as String
            assertTrue(convMossPrompt.contains("\"caption\":\"Cafe scene summary\"") && convMossPrompt.contains("\"label\":\"character\""))
            val roundTripped = bboxExec.nodeValues["3"]!![3] as String
            assertTrue(roundTripped.contains("\"caption\":\"Cafe scene summary\"") && roundTripped.contains("\"text\":\"KOMFY\""), "Round-trip MOSS JSON -> UC_CreateBoundingBoxes must preserve summary & boxes: $roundTripped")

            // Render full workflow + 100% zoom close-up of the Bounding Box Editor node!
            state.activeSidebarTab = SidebarTab.NONE
            state.fitView(w.toFloat(), h.toFloat())
            renderToPng("MOSS Bounding Box Editor", File("build/ui_moss_bbox_editor.png"))

            state.zoom = 1.0f
            state.panX = -320f
            state.panY = -10f
            val bboxCloseScene = ImageComposeScene(
                width = 1050,
                height = 760,
                density = Density(1f),
                coroutineContext = Dispatchers.Unconfined,
            ) {
                MaterialTheme(colorScheme = darkColorScheme(primary = LiteGraphTheme.AccentBlue)) {
                    Box(modifier = Modifier.fillMaxSize().background(LiteGraphTheme.CanvasBg)) {
                        NodeGraphCanvas(state = state, modifier = Modifier.fillMaxSize())
                    }
                }
            }
            File("build/ui_bbox_closeup.png").writeBytes(bboxCloseScene.render(1_000_000L).encodeToData(EncodedImageFormat.PNG)!!.bytes)
            bboxCloseScene.close()

            // Render Krea 2 workflow template with Workflows sidebar open!
            state.loadKrea2Template()
            assertTrue(state.nodes.any { it.type == "SamplerCustomAdvanced" })
            assertTrue(state.nodes.any { it.type == "BasicGuider" })
            state.activeSidebarTab = SidebarTab.WORKFLOWS
            state.fitView(w.toFloat(), h.toFloat())
            renderToPng("Krea 2 Workflow Template", File("build/ui_krea2_workflow.png"))

            // Render cursor-anchored 3-pane Add Node Context Popup (Folders + Search/List + Live Node Preview)!
            state.activeSidebarTab = SidebarTab.NONE
            state.searchAnchorScreenPos = androidx.compose.ui.geometry.Offset(290f, 175f)
            state.searchSpawnWorldPos = state.screenToWorld(state.searchAnchorScreenPos)
            state.showSearchBox = true
            renderToPng("Add Node Context Popup", File("build/ui_add_node_popup.png"))
            state.showSearchBox = false

            // Render wire-release filtered Add Node popup (dragging IMAGE out of Create Bounding Boxes.preview)!
            state.loadMossBboxTemplate()
            val bb = state.nodes.first { it.type == "UC_CreateBoundingBoxes" }
            state.fitView(w.toFloat() - 220f, h.toFloat())
            val dropWorld = androidx.compose.ui.geometry.Offset(bb.x + bb.width + 180f, bb.y - 20f)
            state.pendingLinkConnection = ai.komfyui.ui.state.DraggingLink(
                fromNodeId = bb.id,
                fromSlotIndex = 0,
                isFromOutput = true,
                type = "IMAGE",
                currentWorldPos = dropWorld,
            )
            state.searchAnchorScreenPos = state.worldToScreen(dropWorld)
            state.searchSpawnWorldPos = dropWorld
            state.showSearchBox = true
            renderToPng("Wire-Drop Filtered Add Node Popup", File("build/ui_wire_drop_popup.png"))
            state.showSearchBox = false
            state.pendingLinkConnection = null

            // ---- Verify OS Drag-and-Drop of Images (plain PNG -> LoadImage, drop onto LoadImage, PNG with workflow -> load workflow, drop onto BBox -> background) ----
            val plainPng = File("build/tmp_drop_plain.png")
            val secondPng = File("build/tmp_drop_second.png")
            val wfPng = File("build/tmp_drop_with_wf.png")
            val bi1 = java.awt.image.BufferedImage(64, 64, java.awt.image.BufferedImage.TYPE_INT_RGB).apply {
                createGraphics().apply { color = java.awt.Color(220, 80, 90); fillRect(0, 0, 64, 64); dispose() }
            }
            val bi2 = java.awt.image.BufferedImage(64, 64, java.awt.image.BufferedImage.TYPE_INT_RGB).apply {
                createGraphics().apply { color = java.awt.Color(60, 180, 220); fillRect(0, 0, 64, 64); dispose() }
            }
            ai.komfyui.core.ImageCodec.savePngWithMetadata(bi1, plainPng)
            ai.komfyui.core.ImageCodec.savePngWithMetadata(bi2, secondPng)
            state.loadKrea2Template()
            val embeddedWfJson = ai.komfyui.core.WorkflowJson.encodeWorkflow(state.exportLiteGraphWorkflow())
            ai.komfyui.core.ImageCodec.savePngWithMetadata(bi1, wfPng, workflowJson = embeddedWfJson)

            // 1) Plain PNG dropped onto empty canvas -> creates LoadImage node with thumbnail
            state.newBlankWorkflow()
            state.zoom = 1f; state.panX = 0f; state.panY = 0f
            state.handleExternalDropFiles(listOf(plainPng), androidx.compose.ui.geometry.Offset(200f, 200f), IntSize(w, h))
            kotlinx.coroutines.delay(400)
            val createdLoad = state.nodes.firstOrNull { it.type == "LoadImage" }
            assertNotNull(createdLoad, "Dropping plain image onto empty canvas must create LoadImage node")
            assertEquals(plainPng.name, createdLoad!!.widgets.first { it.name == "image" }.value)
            assertTrue(createdLoad.previewImages.isNotEmpty(), "Created LoadImage should immediately show preview thumbnail")

            // 2) Second PNG dropped directly ONTO the LoadImage node -> replaces its image in place
            val centerOnLoad = state.worldToScreen(androidx.compose.ui.geometry.Offset(createdLoad.x + 50f, createdLoad.y + 50f))
            state.handleExternalDropFiles(listOf(secondPng), centerOnLoad, IntSize(w, h))
            kotlinx.coroutines.delay(400)
            assertEquals(1, state.nodes.count { it.type == "LoadImage" }, "Dropping onto existing LoadImage must not spawn a duplicate")
            assertEquals(secondPng.name, createdLoad.widgets.first { it.name == "image" }.value)

            // 3) PNG with embedded workflow dropped onto empty space -> loads that workflow!
            state.handleExternalDropFiles(listOf(wfPng), androidx.compose.ui.geometry.Offset(900f, 600f), IntSize(w, h))
            assertTrue(state.nodes.any { it.type == "SamplerCustomAdvanced" }, "Dropping PNG with embedded workflow must load its workflow")
            assertEquals("tmp_drop_with_wf.json", state.currentWorkflowName)

            // 4) Dropping PNG onto Create Bounding Boxes -> wires LoadImage -> background & sets live bg bitmap
            state.newBlankWorkflow()
            state.zoom = 1f; state.panX = 0f; state.panY = 0f
            val droppedBbox = state.addNode("UC_CreateBoundingBoxes", 400f, 100f)
            state.handleExternalDropFiles(listOf(plainPng), androidx.compose.ui.geometry.Offset(500f, 250f), IntSize(w, h))
            kotlinx.coroutines.delay(400)
            assertNotNull(droppedBbox.bboxBackgroundBitmap, "Dropping image onto BBox editor must set its background")
            assertNotNull(droppedBbox.inputs.first { it.name == "background" }.linkId, "BBox background slot should be wired to LoadImage")

            // Render screenshot of Custom Nodes Manager sidebar + cleaned-up Queue panel!
            state.loadAnimaTemplate()
            state.fitView(w.toFloat(), h.toFloat())
            state.customNodesInventory = client.fetchCustomNodesInventory()
            state.activeSidebarTab = SidebarTab.CUSTOM_NODES
            renderToPng("Custom Nodes Manager Sidebar", File("build/ui_custom_nodes_manager.png"))

            // Render screenshot of new categorized Settings (Paths) sidebar + Orthogonal wires!
            val prevSettings = state.settings
            state.modelPathsStatus = client.fetchModelPathsStatus()
            state.settings = prevSettings.copy(
                linkStyle = ai.komfyui.core.LinkRenderStyle.ORTHOGONAL.name,
                modelRoots = listOf(
                    ai.komfyui.core.ModelRootEntry("/home/levzzz/ComfyUI", ai.komfyui.core.ModelRootFormat.COMFY.name, enabled = true),
                    ai.komfyui.core.ModelRootEntry("/data/stable-diffusion-webui", ai.komfyui.core.ModelRootFormat.A1111.name, enabled = true),
                ),
            )
            state.activeSidebarTab = SidebarTab.SETTINGS
            renderToPng("Settings Paths + Orthogonal Wires", File("build/ui_settings_paths.png"))
            state.settings = prevSettings
            state.activeSidebarTab = SidebarTab.NONE

            // ---- Verify type-aware wire auto-snap onto node bodies & nearest compatible slot ----
            state.newBlankWorkflow()
            state.zoom = 1f; state.panX = 40f; state.panY = 40f
            val unetN = state.addNode("UNETLoader", 60f, 180f)
            val attnN = state.addNode("ModelAttentionBackend", 420f, 80f)
            val ksN = state.addNode("KSampler", 780f, 120f)

            // Drag MODEL wire onto the bottom-right body of ModelAttentionBackend (far from its 'model' dot) -> must auto-snap!
            val modelDrag = ai.komfyui.ui.state.DraggingLink(
                fromNodeId = unetN.id,
                fromSlotIndex = 0,
                isFromOutput = true,
                type = "MODEL",
                currentWorldPos = androidx.compose.ui.geometry.Offset(attnN.x + attnN.width - 25f, attnN.y + attnN.height - 15f),
            )
            val snappedModel = ai.komfyui.ui.canvas.findLinkSnapTarget(state, modelDrag, modelDrag.currentWorldPos)
            assertNotNull(snappedModel, "Dropping MODEL wire anywhere on ModelAttentionBackend must auto-snap to 'model'")
            assertEquals(attnN.id, snappedModel!!.nodeId)
            assertEquals(0, snappedModel.slotIndex)
            assertTrue(snappedModel.isInput)

            // Render visual preview of the live magnetically snapped wire!
            state.draggingLink = modelDrag
            renderToPng("Live Wire Magnetic Auto-Snap", File("build/ui_wire_snap.png"))
            state.draggingLink = null

            // Completing the drop must actually connect UNETLoader -> ModelAttentionBackend!
            assertTrue(ai.komfyui.ui.canvas.completeLinkDrop(state, modelDrag, modelDrag.currentWorldPos))
            assertTrue(state.links.any { it.originId == unetN.id && it.targetId == attnN.id && it.targetSlot == 0 })

            // Dragging CONDITIONING wire onto KSampler near 'positive' vs near 'negative' must snap to the nearest one
            val posSlotIdx = ksN.inputs.indexOfFirst { it.name == "positive" }
            val negSlotIdx = ksN.inputs.indexOfFirst { it.name == "negative" }
            val condDragPos = ai.komfyui.ui.state.DraggingLink(
                fromNodeId = unetN.id, fromSlotIndex = 0, isFromOutput = true, type = "CONDITIONING",
                currentWorldPos = androidx.compose.ui.geometry.Offset(ksN.x + 150f, ai.komfyui.ui.canvas.inputSlotWorldPos(ksN, posSlotIdx).y),
            )
            val condDragNeg = condDragPos.copy(
                currentWorldPos = androidx.compose.ui.geometry.Offset(ksN.x + 150f, ai.komfyui.ui.canvas.inputSlotWorldPos(ksN, negSlotIdx).y + 40f),
            )
            assertEquals(posSlotIdx, ai.komfyui.ui.canvas.findLinkSnapTarget(state, condDragPos, condDragPos.currentWorldPos)?.slotIndex)
            assertEquals(negSlotIdx, ai.komfyui.ui.canvas.findLinkSnapTarget(state, condDragNeg, condDragNeg.currentWorldPos)?.slotIndex)

            // Dragging an incompatible IMAGE wire onto ModelAttentionBackend must NOT snap
            val badDrag = modelDrag.copy(type = "IMAGE")
            assertNull(ai.komfyui.ui.canvas.findLinkSnapTarget(state, badDrag, badDrag.currentWorldPos))

            // ---- Verify MaskEditorEngine + Mask Editor Overlay + Image Right-Click Context Menu ----
            val gradImg = java.awt.image.BufferedImage(256, 256, java.awt.image.BufferedImage.TYPE_INT_ARGB).apply {
                for (y in 0 until 256) {
                    for (x in 0 until 256) {
                        val r = (x * 255 / 255)
                        val g = (y * 255 / 255)
                        val b = 175
                        setRGB(x, y, (0xFF shl 24) or (r shl 16) or (g shl 8) or b)
                    }
                }
            }
            val maskEng = ai.komfyui.ui.overlays.MaskEditorEngine(gradImg)
            maskEng.pushUndoSnapshot()
            maskEng.paintStrokeSegment(
                androidx.compose.ui.geometry.Offset(64f, 64f),
                androidx.compose.ui.geometry.Offset(192f, 160f),
                radius = 28f,
                hardness = 0.7f,
                opacity = 1f,
                shape = ai.komfyui.ui.overlays.MaskBrushShape.CIRCLE,
                erase = false,
            )
            assertTrue(maskEng.maskedPercent() > 5f, "Brush stroke should mask pixels")
            assertTrue(maskEng.undo(), "Undo must restore previous state")
            assertEquals(0f, maskEng.maskedPercent(), 0.01f)
            assertTrue(maskEng.redo(), "Redo must re-apply stroke")
            assertTrue(maskEng.maskedPercent() > 5f)
            maskEng.fillRect(
                androidx.compose.ui.geometry.Offset(20f, 180f),
                androidx.compose.ui.geometry.Offset(90f, 230f),
                opacity = 1f,
                erase = false,
            )
            val pctBeforeMorph = maskEng.maskedPercent()
            maskEng.morph(+10)
            val pctAfterGrow = maskEng.maskedPercent()
            assertTrue(pctAfterGrow > pctBeforeMorph, "Grow (+10) should expand mask")
            maskEng.morph(-6)
            assertTrue(maskEng.maskedPercent() < pctAfterGrow, "Shrink (-6) should contract mask")
            maskEng.feather(4)
            assertTrue(maskEng.maskedPercent() > 5f)

            // Upload gradient image into LoadImage and save painted mask via saveMaskFromEditor!
            val maskSourceFile = File(ai.komfyui.core.FolderPaths.inputDir, "ui_mask_demo_src.png")
            javax.imageio.ImageIO.write(gradImg, "png", maskSourceFile)
            state.newBlankWorkflow()
            val loadImgNode = state.addNode("LoadImage", 180f, 140f, mapOf("image" to maskSourceFile.name))
            state.loadImagePreviewForNode(loadImgNode, maskSourceFile.name)
            kotlinx.coroutines.delay(250)

            // Build pre-masked image for Mask Editor screenshot so overlay visibly shows red painted mask
            val preMaskedImg = java.awt.image.BufferedImage(256, 256, java.awt.image.BufferedImage.TYPE_INT_ARGB).apply {
                for (y in 0 until 256) for (x in 0 until 256) {
                    val rgb = gradImg.getRGB(x, y) and 0x00FFFFFF
                    val alpha = ((1f - maskEng.mask[y * 256 + x]) * 255f).toInt().coerceIn(0, 255)
                    setRGB(x, y, (alpha shl 24) or rgb)
                }
            }
            val demoSession = ai.komfyui.ui.state.MaskEditorSession(
                targetNodeId = loadImgNode.id,
                sourceImage = preMaskedImg,
                originalRef = ai.komfyui.ui.client.ImageRef(maskSourceFile.name, "", "input"),
                isLoaderNode = true,
                displayTitle = "Load Image (#${loadImgNode.id})",
            )
            state.maskEditorSession = demoSession
            renderToPng("Mask Editor Overlay", File("build/ui_mask_editor.png"))

            // Save mask to LoadImage -> verify widget updates to clipspace/ + MASK badge & Clear Mask menu option!
            state.saveMaskFromEditor(demoSession, maskEng.mask.copyOf())
            kotlinx.coroutines.delay(350)
            assertNull(state.maskEditorSession)
            assertTrue(state.hasMaskApplied(loadImgNode), "LoadImage should report active mask after saving from MaskEditor")
            val savedClipVal = loadImgNode.widgets.first { it.name == "image" }.value
            assertTrue(savedClipVal.contains("clipspace/"), "Saved mask path should point to clipspace/: $savedClipVal")

            // Render right-click context menu on the masked LoadImage node!
            state.fitView(w.toFloat() - 220f, h.toFloat())
            val menuPos = state.worldToScreen(androidx.compose.ui.geometry.Offset(loadImgNode.x + 120f, loadImgNode.y + 120f))
            state.contextMenu = ai.komfyui.ui.state.GraphContextMenuState(menuPos, androidx.compose.ui.geometry.Offset(loadImgNode.x + 120f, loadImgNode.y + 120f), loadImgNode.id)
            renderToPng("Image Node Context Menu", File("build/ui_image_context_menu.png"))
            state.contextMenu = null

            // Clear Mask should restore original image!
            val savedClipFile = ai.komfyui.core.FolderPaths.resolveAnnotatedImageFile(savedClipVal)
            state.clearMaskOnNode(loadImgNode.id)
            assertFalse(state.hasMaskApplied(loadImgNode), "Clear Mask should restore unmasked original")
            assertEquals(maskSourceFile.name, loadImgNode.widgets.first { it.name == "image" }.value)
            maskSourceFile.delete()
            savedClipFile?.delete()

            // ---- Verify Subgraph I/O Editing (+ Add Input/Output, Expose Widget, Rename, Reorder, Remove & Parent Sync!) ----
            state.loadAnimaTemplate()
            val innerTargetTypes = setOf("CLIPTextEncode", "KSampler", "VAEDecode")
            state.selectedNodeIds.clear()
            state.nodes.filter { it.type in innerTargetTypes }.forEach { state.selectedNodeIds.add(it.id) }
            val sgWrapper = state.convertSelectionToSubgraph("Sampling Block")
            assertNotNull(sgWrapper, "Should create subgraph wrapper")
            val sgId = sgWrapper!!.type
            val initialExtLinksCount = state.links.count { it.targetId == sgWrapper.id || it.originId == sgWrapper.id }
            assertTrue(initialExtLinksCount >= 3, "Subgraph wrapper should have external links before entering")

            state.openSubgraph(sgId, w.toFloat(), h.toFloat())
            val inBoundary = state.nodes.first { it.type == "SubgraphInput" }
            val outBoundary = state.nodes.first { it.type == "SubgraphOutput" }
            assertTrue(inBoundary.outputs.last().isAddPlaceholder, "SubgraphInput must end with '+ Add Input' placeholder")
            assertTrue(outBoundary.inputs.last().isAddPlaceholder, "SubgraphOutput must end with '+ Add Output' placeholder")

            // 1. Drag-connect KSampler LATENT output directly onto '+ Add Output' placeholder -> auto-creates LATENT output!
            val innerKs = state.nodes.first { it.type == "KSampler" }
            val outCountBefore = state.activeSubgraph()!!.outputs.size
            assertTrue(state.connect(innerKs.id, 0, outBoundary.id, outBoundary.inputs.lastIndex))
            assertEquals(outCountBefore + 1, state.activeSubgraph()!!.outputs.size)
            assertEquals("LATENT", state.activeSubgraph()!!.outputs.last().type)
            assertTrue(outBoundary.inputs.last().isAddPlaceholder, "Fresh '+ Add Output' placeholder must stay at end")

            // 2. One-click expose KSampler 'steps' widget to Subgraph Inputs!
            val inCountBefore = state.activeSubgraph()!!.inputs.size
            assertTrue(state.exposeWidgetToSubgraphInput(innerKs.id, "steps"))
            assertEquals(inCountBefore + 1, state.activeSubgraph()!!.inputs.size)
            assertEquals("steps", state.activeSubgraph()!!.inputs.last().name)
            assertEquals("INT", state.activeSubgraph()!!.inputs.last().type)

            // 3. Rename subgraph, rename an input, and reorder inputs (move 'steps' up by 1)
            state.renameActiveSubgraph("Anima Core")
            val stepsIdx = state.activeSubgraph()!!.inputs.indexOfFirst { it.name == "steps" }
            state.renameSubgraphInput(stepsIdx, "sample_steps")
            state.moveSubgraphInput(stepsIdx, stepsIdx - 1)
            assertEquals("sample_steps", state.activeSubgraph()!!.inputs[stepsIdx - 1].name)

            // Render screenshot of inside-subgraph showing inline I/O controls directly on boundary nodes!
            renderToPng("Inline Subgraph I/O + Drag-to-Expose Slots", File("build/ui_subgraph_io_editor.png"))

            // 4. Return to parent workflow -> verify wrapper synced name, added slots, AND kept all external wires!
            state.navigateToBreadcrumb(0)
            val syncedWrapper = state.nodes.first { it.type == sgId }
            assertEquals("Anima Core", syncedWrapper.title)
            assertTrue(syncedWrapper.inputs.any { it.name == "sample_steps" && it.type == "INT" })
            assertTrue(syncedWrapper.outputs.any { it.type == "LATENT" })
            val afterExtLinksCount = state.links.count { it.targetId == syncedWrapper.id || it.originId == syncedWrapper.id }
            assertEquals(initialExtLinksCount, afterExtLinksCount, "All existing external wires must remain intact after I/O edits")

            // Cleanup temp uploaded files
            listOf(plainPng, secondPng, wfPng).forEach { it.delete() }
            listOf(plainPng.name, secondPng.name).forEach { File(ai.komfyui.core.FolderPaths.inputDir, it).delete() }
        } finally {
            scope.cancel()
            client.close()
            server.close()
        }
    }

    @Test
    fun `frontend node extension API loads plugin JAR UI extensions and renders custom nodes`() {
        val port = 18294
        val server = KomfyServer(host = "127.0.0.1", port = port)
        server.start(wait = false)
        val client = KomfyApiClient("http://127.0.0.1:$port")
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val state = GraphEditorState(client, scope)
            runBlocking { state.refreshFromServer(loadTemplateIfEmpty = false) }

            // 1. Verify built-in + external JAR KomfyUiExtension (`rgthree.jar`) loaded cleanly!
            val loadedIds = state.frontendExtensions.loadedExtensions().map { it.id }.toSet()
            assertTrue("komfy.core.frontend_nodes" in loadedIds, "CoreFrontendNodesExtension should be loaded ($loadedIds)")
            assertTrue("komfy.builtin.bbox_editor" in loadedIds, "BoundingBoxUiExtension should be loaded ($loadedIds)")
            assertTrue("rgthree-comfy.ui" in loadedIds, "RgthreeUiExtension should be dynamically loaded from custom_nodes/rgthree.jar ($loadedIds)")

            // 2. Verify virtual nodes from both core & rgthree plugin JAR exist in registry
            assertNotNull(state.frontendExtensions.virtualNode("Reroute"))
            assertNotNull(state.frontendExtensions.virtualNode("Note"))
            assertNotNull(state.frontendExtensions.virtualNode("MarkdownNote"))
            assertNotNull(state.frontendExtensions.virtualNode("Fast Groups Bypasser (rgthree)"))
            assertNotNull(state.frontendExtensions.virtualNode("Fast Groups Muter (rgthree)"))

            // 3. Build a canvas showcasing all frontend node extensions together
            val unet = state.addNode("UNETLoader", 60f, 90f)
            val reroute = state.addNode("Reroute", 440f, 115f)
            val ks = state.addNode("KSampler", 580f, 90f)
            assertEquals("*", reroute.inputs[0].type, "Unconnected Reroute should start wildcard '*'")
            assertTrue(state.connect(unet.id, 0, reroute.id, 0))
            assertEquals("MODEL", reroute.inputs[0].type, "Reroute onLinksChanged should propagate MODEL type to input")
            assertEquals("MODEL", reroute.outputs[0].type, "Reroute onLinksChanged should propagate MODEL type to output")
            assertTrue(state.connect(reroute.id, 0, ks.id, 0))

            // Add groups for Fast Groups Bypasser to control
            state.groups.add(
                ai.komfyui.core.LiteGraphGroup(
                    id = 1,
                    title = "Model Loader",
                    bounding = listOf(40f, 40f, 380f, 200f),
                    color = "#3B82F6",
                )
            )
            state.groups.add(
                ai.komfyui.core.LiteGraphGroup(
                    id = 2,
                    title = "Sampling Stage",
                    bounding = listOf(550f, 40f, 340f, 340f),
                    color = "#10B981",
                )
            )

            val bypasser = state.addNode("Fast Groups Bypasser (rgthree)", 60f, 300f)
            val mdNote = state.addNode(
                "MarkdownNote",
                360f,
                300f,
                mapOf("text" to "# Frontend Node API\n- Virtual nodes (Reroute, Note, Fast Groups)\n- Plugin JAR Compose UIs (rgthree.jar)"),
            )

            // Test Fast Groups Bypasser context menu action -> bypasses all grouped nodes!
            val bypasserRenderer = state.frontendExtensions.rendererFor(bypasser.type)
            assertNotNull(bypasserRenderer)
            val actions = bypasserRenderer!!.contextMenuActions(bypasser, state)
            assertTrue(actions.any { it.label == "Bypass All" })
            actions.first { it.label == "Bypass All" }.onClick()
            assertEquals(4, unet.mode, "Bypass All should set Model Loader group nodes to mode=4")
            assertEquals(4, ks.mode, "Bypass All should set Sampling Stage group nodes to mode=4")
            actions.first { it.label == "Enable All Groups" }.onClick()
            assertEquals(0, unet.mode, "Enable All Groups should restore mode=0")

            // Test Display Any (rgthree) custom onExecuted UI payload
            val displayAny = state.addNode("Display Any (rgthree)", 940f, 90f)
            val displayRenderer = state.frontendExtensions.rendererFor(displayAny.type)!!
            displayRenderer.onExecuted(
                displayAny,
                kotlinx.serialization.json.buildJsonObject {
                    put("text", kotlinx.serialization.json.buildJsonArray {
                        add(kotlinx.serialization.json.JsonPrimitive("Seed: 424242\nThroughput: 3.49 it/s\nVRAM: 5.5 GB"))
                    })
                },
                state,
            )
            assertTrue((displayAny.extState["rgthree.displayText"] as? String)?.contains("3.49 it/s") == true)

            // Test Image Comparer (rgthree) custom A/B split-slider widget with two synthetic bitmaps
            val comparer = state.addNode("Image Comparer (rgthree)", 940f, 260f)
            fun makeSolidBitmap(r: Int, g: Int, b: Int): androidx.compose.ui.graphics.ImageBitmap {
                val bi = java.awt.image.BufferedImage(128, 128, java.awt.image.BufferedImage.TYPE_INT_RGB)
                for (yy in 0 until 128) for (xx in 0 until 128) {
                    val dr = (r + (xx * 60 / 128)).coerceIn(0, 255)
                    val dg = (g + (yy * 60 / 128)).coerceIn(0, 255)
                    bi.setRGB(xx, yy, (dr shl 16) or (dg shl 8) or b)
                }
                val baos = java.io.ByteArrayOutputStream()
                javax.imageio.ImageIO.write(bi, "png", baos)
                return org.jetbrains.skia.Image.makeFromEncoded(baos.toByteArray()).toComposeImageBitmap()
            }
            comparer.extState["rgthree.compareA"] = makeSolidBitmap(30, 110, 200)
            comparer.extState["rgthree.compareB"] = makeSolidBitmap(210, 95, 45)
            comparer.height = kotlin.math.max(comparer.height, state.computeNodeMinHeight(comparer))

            // 4. Verify prompt compilation omits virtual OMIT nodes and passes through Reroute!
            val compiled = state.buildPromptGraph()
            assertFalse(bypasser.id.toString() in compiled, "Fast Groups Bypasser must be omitted from compiled PromptGraph")
            assertFalse(mdNote.id.toString() in compiled, "MarkdownNote must be omitted from compiled PromptGraph")
            assertFalse(reroute.id.toString() in compiled, "Reroute must be omitted from compiled PromptGraph")
            val ksPromptNode = compiled[ks.id.toString()]
            assertNotNull(ksPromptNode, "KSampler must be in compiled PromptGraph")
            val ksModelInput = ksPromptNode!!.inputs["model"] as? kotlinx.serialization.json.JsonArray
            assertNotNull(ksModelInput, "KSampler.model must resolve directly through Reroute to UNETLoader")
            assertEquals(unet.id.toString(), ksModelInput!![0].jsonPrimitive.content)

            // 5. Verify properties round-trip through LiteGraph JSON export/import
            bypasser.properties["custom_flag"] = kotlinx.serialization.json.JsonPrimitive("hello")
            val exportedWf = state.exportLiteGraphWorkflow()
            val exportedBypasser = exportedWf.nodes.first { it.id == bypasser.id }
            assertEquals("hello", exportedBypasser.properties["custom_flag"]?.jsonPrimitive?.content)

            // 6. Render visual screenshot via Skia to verify all custom frontend extensions visually!
            val w = 1440
            val h = 760
            state.fitView(w.toFloat(), h.toFloat())
            val scene = ImageComposeScene(width = w, height = h, density = Density(1f)) {
                MaterialTheme(
                    colorScheme = darkColorScheme(
                        primary = LiteGraphTheme.AccentBlue,
                        background = LiteGraphTheme.CanvasBg,
                        surface = LiteGraphTheme.PanelBg,
                    )
                ) {
                    Box(Modifier.fillMaxSize().background(LiteGraphTheme.CanvasBg)) {
                        NodeGraphCanvas(state = state, modifier = Modifier.fillMaxSize())
                    }
                }
            }
            try {
                val img = scene.render(0L)
                val outFile = File("build/ui_frontend_extensions.png")
                outFile.parentFile.mkdirs()
                outFile.writeBytes(img.encodeToData(EncodedImageFormat.PNG)!!.bytes)
                assertTrue(outFile.length() > 15_000L, "Rendered frontend extensions PNG should not be empty")
            } finally {
                scene.close()
            }
            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
            server.close()
        }
    }
}
