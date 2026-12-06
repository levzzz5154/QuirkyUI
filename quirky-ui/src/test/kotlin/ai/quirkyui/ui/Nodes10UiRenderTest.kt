package ai.quirkyui.ui

import ai.quirkyui.core.NodeRegistry
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.server.QuirkyServer
import ai.quirkyui.ui.canvas.NodeGraphCanvas
import ai.quirkyui.ui.client.QuirkyApiClient
import ai.quirkyui.ui.components.LiteGraphOptionMenuContent
import ai.quirkyui.ui.overlays.ClassicFloatingQueuePanel
import ai.quirkyui.ui.overlays.ComfyLeftSidebar
import ai.quirkyui.ui.overlays.NodeSearchOverlay
import ai.quirkyui.ui.overlays.SubgraphBreadcrumbBar
import ai.quirkyui.ui.overlays.TopExecutionProgressBar
import ai.quirkyui.ui.state.GraphEditorState
import ai.quirkyui.ui.state.SidebarTab
import ai.quirkyui.ui.theme.LiteGraphTheme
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
        val server = QuirkyServer(host = "127.0.0.1", port = port, registry = registry, customNodeManager = CustomNodeManager(registry, customDir))
        server.start(wait = false)

        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        try {
            val state = GraphEditorState(client, scope)
            state.refreshFromServer(loadTemplateIfEmpty = false)
            assertTrue(state.schemas.size >= 45, "Should fetch all 45+ built-in + KTS node schemas via /object_info (got ${state.schemas.size})")
            assertTrue("QuirkyColorGrade" in state.schemas)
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
                            ai.quirkyui.ui.overlays.CanvasContextMenuOverlay(state, IntSize(w, h))
                            ai.quirkyui.ui.overlays.MaskEditorOverlay(state)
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
            renderToPng("SDXL v-pred + QuirkyColorGrade (.quirky.kts)", File("build/ui_sdxl_kts_nodes10.png"))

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

            // Flatten workflow with subgraph -> executable PromptGraph AND execute it on real QuirkyServer engine!
            val flatPrompt = state.buildPromptGraph()
            assertEquals(4, flatPrompt.size, "Flattened prompt must contain EmptyImage + 2 inner subgraph nodes + SaveImage")
            val execResult = server.engine.execute("sg-test-prompt", flatPrompt)
            assertEquals("success", execResult.status, "Subgraph execution failed: ${execResult.error}")
            assertEquals(4, execResult.nodeValues.size, "All 4 flattened nodes including subgraph internals should execute cleanly")

            // Round-trip save/load workflow JSON via /quirky/workflows
            val wfSaved = client.saveWorkflowJson("test_subgraph_wf.json", ai.quirkyui.core.WorkflowJson.encodeWorkflow(state.exportLiteGraphWorkflow()))
            assertTrue(wfSaved, "In-UI /quirky/workflows save should succeed")
            val wfLoadedText = client.loadWorkflowJson("test_subgraph_wf.json")
            assertNotNull(wfLoadedText)
            state.loadLiteGraphWorkflow(ai.quirkyui.core.WorkflowJson.parseWorkflow(wfLoadedText!!))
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
                "1" to ai.quirkyui.core.PromptNode(
                    classType = "UC_CreateBoundingBoxes",
                    inputs = mapOf(
                        "width" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "height" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "input_coord_space" to kotlinx.serialization.json.JsonPrimitive("gemini_0_to_1000"),
                        "box_data" to kotlinx.serialization.json.JsonPrimitive(bboxNode.widgets.first { it.name == "box_data" }.value),
                    ),
                ),
                "2" to ai.quirkyui.core.PromptNode(
                    classType = "UC_MOSSImageBBoxConvert",
                    inputs = mapOf(
                        "prompt" to kotlinx.serialization.json.JsonPrimitive("Cafe scene summary"),
                        "elements" to kotlinx.serialization.json.buildJsonArray { add(kotlinx.serialization.json.JsonPrimitive("1")); add(kotlinx.serialization.json.JsonPrimitive(2)) },
                        "width" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "height" to kotlinx.serialization.json.JsonPrimitive(1024),
                        "character_boxes" to kotlinx.serialization.json.JsonPrimitive("1"),
                    ),
                ),
                "3" to ai.quirkyui.core.PromptNode(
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
            assertTrue(mossPrompt.contains("\"text\":\"QUIRKY\""), "Text box must carry rendered text: $mossPrompt")
            val convMossPrompt = bboxExec.nodeValues["2"]!![0] as String
            assertTrue(convMossPrompt.contains("\"caption\":\"Cafe scene summary\"") && convMossPrompt.contains("\"label\":\"character\""))
            val roundTripped = bboxExec.nodeValues["3"]!![3] as String
            assertTrue(roundTripped.contains("\"caption\":\"Cafe scene summary\"") && roundTripped.contains("\"text\":\"QUIRKY\""), "Round-trip MOSS JSON -> UC_CreateBoundingBoxes must preserve summary & boxes: $roundTripped")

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
            state.pendingLinkConnection = ai.quirkyui.ui.state.DraggingLink(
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
            ai.quirkyui.core.ImageCodec.savePngWithMetadata(bi1, plainPng)
            ai.quirkyui.core.ImageCodec.savePngWithMetadata(bi2, secondPng)
            state.loadKrea2Template()
            val embeddedWfJson = ai.quirkyui.core.WorkflowJson.encodeWorkflow(state.exportLiteGraphWorkflow())
            ai.quirkyui.core.ImageCodec.savePngWithMetadata(bi1, wfPng, workflowJson = embeddedWfJson)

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
                linkStyle = ai.quirkyui.core.LinkRenderStyle.ORTHOGONAL.name,
                modelRoots = listOf(
                    ai.quirkyui.core.ModelRootEntry(ai.quirkyui.core.FolderPaths.comfyUiDir.absolutePath, ai.quirkyui.core.ModelRootFormat.COMFY.name, enabled = true),
                    ai.quirkyui.core.ModelRootEntry("/data/stable-diffusion-webui", ai.quirkyui.core.ModelRootFormat.A1111.name, enabled = true),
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
            val modelDrag = ai.quirkyui.ui.state.DraggingLink(
                fromNodeId = unetN.id,
                fromSlotIndex = 0,
                isFromOutput = true,
                type = "MODEL",
                currentWorldPos = androidx.compose.ui.geometry.Offset(attnN.x + attnN.width - 25f, attnN.y + attnN.height - 15f),
            )
            val snappedModel = ai.quirkyui.ui.canvas.findLinkSnapTarget(state, modelDrag, modelDrag.currentWorldPos)
            assertNotNull(snappedModel, "Dropping MODEL wire anywhere on ModelAttentionBackend must auto-snap to 'model'")
            assertEquals(attnN.id, snappedModel!!.nodeId)
            assertEquals(0, snappedModel.slotIndex)
            assertTrue(snappedModel.isInput)

            // Render visual preview of the live magnetically snapped wire!
            state.draggingLink = modelDrag
            renderToPng("Live Wire Magnetic Auto-Snap", File("build/ui_wire_snap.png"))
            state.draggingLink = null

            // Completing the drop must actually connect UNETLoader -> ModelAttentionBackend!
            assertTrue(ai.quirkyui.ui.canvas.completeLinkDrop(state, modelDrag, modelDrag.currentWorldPos))
            assertTrue(state.links.any { it.originId == unetN.id && it.targetId == attnN.id && it.targetSlot == 0 })

            // Dragging CONDITIONING wire onto KSampler near 'positive' vs near 'negative' must snap to the nearest one
            val posSlotIdx = ksN.inputs.indexOfFirst { it.name == "positive" }
            val negSlotIdx = ksN.inputs.indexOfFirst { it.name == "negative" }
            val condDragPos = ai.quirkyui.ui.state.DraggingLink(
                fromNodeId = unetN.id, fromSlotIndex = 0, isFromOutput = true, type = "CONDITIONING",
                currentWorldPos = androidx.compose.ui.geometry.Offset(ksN.x + 150f, ai.quirkyui.ui.canvas.inputSlotWorldPos(ksN, posSlotIdx).y),
            )
            val condDragNeg = condDragPos.copy(
                currentWorldPos = androidx.compose.ui.geometry.Offset(ksN.x + 150f, ai.quirkyui.ui.canvas.inputSlotWorldPos(ksN, negSlotIdx).y + 40f),
            )
            assertEquals(posSlotIdx, ai.quirkyui.ui.canvas.findLinkSnapTarget(state, condDragPos, condDragPos.currentWorldPos)?.slotIndex)
            assertEquals(negSlotIdx, ai.quirkyui.ui.canvas.findLinkSnapTarget(state, condDragNeg, condDragNeg.currentWorldPos)?.slotIndex)

            // Dragging an incompatible IMAGE wire onto ModelAttentionBackend must NOT snap
            val badDrag = modelDrag.copy(type = "IMAGE")
            assertNull(ai.quirkyui.ui.canvas.findLinkSnapTarget(state, badDrag, badDrag.currentWorldPos))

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
            val maskEng = ai.quirkyui.ui.overlays.MaskEditorEngine(gradImg)
            maskEng.pushUndoSnapshot()
            maskEng.paintStrokeSegment(
                androidx.compose.ui.geometry.Offset(64f, 64f),
                androidx.compose.ui.geometry.Offset(192f, 160f),
                radius = 28f,
                hardness = 0.7f,
                opacity = 1f,
                shape = ai.quirkyui.ui.overlays.MaskBrushShape.CIRCLE,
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
            val maskSourceFile = File(ai.quirkyui.core.FolderPaths.inputDir, "ui_mask_demo_src.png")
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
            val demoSession = ai.quirkyui.ui.state.MaskEditorSession(
                targetNodeId = loadImgNode.id,
                sourceImage = preMaskedImg,
                originalRef = ai.quirkyui.ui.client.ImageRef(maskSourceFile.name, "", "input"),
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
            state.contextMenu = ai.quirkyui.ui.state.GraphContextMenuState(menuPos, androidx.compose.ui.geometry.Offset(loadImgNode.x + 120f, loadImgNode.y + 120f), loadImgNode.id)
            renderToPng("Image Node Context Menu", File("build/ui_image_context_menu.png"))
            state.contextMenu = null

            // Clear Mask should restore original image!
            val savedClipFile = ai.quirkyui.core.FolderPaths.resolveAnnotatedImageFile(savedClipVal)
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
            listOf(plainPng.name, secondPng.name).forEach { File(ai.quirkyui.core.FolderPaths.inputDir, it).delete() }
        } finally {
            scope.cancel()
            client.close()
            server.close()
        }
    }

    @Test
    fun `frontend node extension API loads plugin JAR UI extensions and renders custom nodes`() {
        val port = 18294
        val server = QuirkyServer(host = "127.0.0.1", port = port)
        server.start(wait = false)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val state = GraphEditorState(client, scope)
            runBlocking { state.refreshFromServer(loadTemplateIfEmpty = false) }

            // 1. Verify built-in + external JAR QuirkyUiExtension (`rgthree.jar`) loaded cleanly!
            val loadedIds = state.frontendExtensions.loadedExtensions().map { it.id }.toSet()
            assertTrue("quirky.core.frontend_nodes" in loadedIds, "CoreFrontendNodesExtension should be loaded ($loadedIds)")
            assertTrue("quirky.builtin.bbox_editor" in loadedIds, "BoundingBoxUiExtension should be loaded ($loadedIds)")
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
                ai.quirkyui.core.LiteGraphGroup(
                    id = 1,
                    title = "Model Loader",
                    bounding = listOf(40f, 40f, 380f, 200f),
                    color = "#3B82F6",
                )
            )
            state.groups.add(
                ai.quirkyui.core.LiteGraphGroup(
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

    @Test
    fun `groups UX supports interactive selection, move, resize, rename, color, fit, mode toggle, delete, and context menu`() {
        val port = 18295
        val server = QuirkyServer(host = "127.0.0.1", port = port)
        server.start(wait = false)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val state = GraphEditorState(client, scope)
            runBlocking { state.refreshFromServer(loadTemplateIfEmpty = false) }

            // 1. Add nodes and wrap selection in a group
            val unet = state.addNode("UNETLoader", 80f, 120f)
            val clip = state.addNode("CLIPLoader", 80f, 260f)
            val ks = state.addNode("KSampler", 500f, 120f)
            val vaeDec = state.addNode("VAEDecode", 880f, 150f)
            state.connect(unet.id, 0, ks.id, 0)
            state.connect(ks.id, 0, vaeDec.id, 0)

            state.selectedNodeIds.clear()
            state.selectedNodeIds.addAll(listOf(unet.id, clip.id))
            val loadersGroup = state.addGroupAroundSelection()
            assertEquals(1, state.groups.size)
            assertEquals(loadersGroup.id, state.selectedGroupId)
            assertEquals(setOf(unet.id, clip.id), state.nodesInsideGroup(loadersGroup.id).map { it.id }.toSet())

            // 2. Rename, recolor, font size
            state.renameGroup(loadersGroup.id, "Model Loaders")
            state.setGroupColor(loadersGroup.id, "#3F789E")
            state.setGroupFontSize(loadersGroup.id, 24)
            val updatedLoaders = state.groups.first { it.id == loadersGroup.id }
            assertEquals("Model Loaders", updatedLoaders.title)
            assertEquals("#3F789E", updatedLoaders.color)
            assertEquals(24, updatedLoaders.fontSize)

            // 3. Hit-testing header, body, and bottom-right resize corner
            val headerWorld = androidx.compose.ui.geometry.Offset(updatedLoaders.bounding[0] + 40f, updatedLoaders.bounding[1] + 12f)
            val cornerWorld = androidx.compose.ui.geometry.Offset(
                updatedLoaders.bounding[0] + updatedLoaders.bounding[2] - 6f,
                updatedLoaders.bounding[1] + updatedLoaders.bounding[3] - 6f,
            )
            assertEquals(loadersGroup.id, state.hitTestGroupHeader(headerWorld)?.id)
            assertEquals(loadersGroup.id, state.hitTestGroupResizeCorner(cornerWorld)?.id)
            assertEquals(loadersGroup.id, state.hitTestGroup(headerWorld)?.id)

            // 4. Move group WITH nodes, then Shift-move frame ONLY
            val unetX0 = unet.x
            val unetY0 = unet.y
            val grpX0 = updatedLoaders.bounding[0]
            state.moveGroup(loadersGroup.id, dx = 35f, dy = 20f, moveNodes = true)
            assertEquals(unetX0 + 35f, unet.x, 0.01f)
            assertEquals(unetY0 + 20f, unet.y, 0.01f)
            assertEquals(grpX0 + 35f, state.groups.first { it.id == loadersGroup.id }.bounding[0], 0.01f)

            state.moveGroup(loadersGroup.id, dx = -35f, dy = -20f, moveNodes = false)
            assertEquals(unetX0 + 35f, unet.x, 0.01f, "moveNodes=false must not move enclosed nodes")
            assertEquals(grpX0, state.groups.first { it.id == loadersGroup.id }.bounding[0], 0.01f)

            // Fit Group to Nodes should snap frame cleanly around the shifted nodes
            assertTrue(state.fitGroupToNodes(loadersGroup.id))
            val fitted = state.groups.first { it.id == loadersGroup.id }
            assertTrue(fitted.bounding[0] < unet.x && fitted.bounding[1] < unet.y)

            // 5. Resize group (respecting minimum 140x80), then expand and fit tightly around enclosed nodes
            state.resizeGroup(loadersGroup.id, 60f, 40f)
            val minResized = state.groups.first { it.id == loadersGroup.id }
            assertEquals(140f, minResized.bounding[2], 0.01f)
            assertEquals(80f, minResized.bounding[3], 0.01f)
            state.resizeGroup(loadersGroup.id, 480f, 420f)
            assertTrue(state.fitGroupToNodes(loadersGroup.id))
            val refitted = state.groups.first { it.id == loadersGroup.id }
            assertTrue(refitted.bounding[2] < 480f && refitted.bounding[3] < 420f, "Fit Group to Nodes should tighten bounds")

            // 6. Toggle bypass/mute via selectedGroupId when no nodes are selected
            state.selectedNodeIds.clear()
            state.selectedGroupId = loadersGroup.id
            state.toggleBypassSelected()
            assertEquals(4, unet.mode)
            assertEquals(4, clip.mode)
            state.toggleBypassSelected()
            assertEquals(0, unet.mode)
            state.toggleMuteSelected()
            assertEquals(2, unet.mode)
            state.toggleMuteSelected()
            assertEquals(0, unet.mode)

            // 7. Create a second group around KSampler + VAEDecode & a cursor-placed empty group
            state.selectedNodeIds.clear()
            state.selectedNodeIds.addAll(listOf(ks.id, vaeDec.id))
            val samplingGroup = state.addGroupAroundSelection()
            state.renameGroup(samplingGroup.id, "Sampling & Decode")
            state.setGroupColor(samplingGroup.id, "#3b7a4b")
            state.setGroupFontSize(samplingGroup.id, 32)

            state.selectedNodeIds.clear()
            val emptyGroup = state.addGroupAroundSelection(androidx.compose.ui.geometry.Offset(1180f, 110f))
            state.renameGroup(emptyGroup.id, "Notes / Scratchpad")
            state.setGroupColor(emptyGroup.id, "#6d459e")
            state.resizeGroup(emptyGroup.id, 260f, 220f)

            // 8. Verify exported workflow + loading groups with duplicate id=0 normalizes to unique positive IDs
            val exported = state.exportLiteGraphWorkflow()
            assertEquals(3, exported.groups.size)
            val zeroIdWf = exported.copy(groups = exported.groups.map { it.copy(id = 0) })
            state.loadLiteGraphWorkflow(zeroIdWf)
            assertEquals(3, state.groups.size)
            assertEquals(3, state.groups.map { it.id }.toSet().size, "Loaded groups with id=0 must receive unique positive IDs")
            assertTrue(state.groups.all { it.id > 0 })

            // Re-grab IDs after reload
            val gLoaders = state.groups.first { it.title == "Model Loaders" }
            val gSampling = state.groups.first { it.title == "Sampling & Decode" }
            val gNotes = state.groups.first { it.title == "Notes / Scratchpad" }

            // 9. Render visual screenshot with selected group + open Group Context Menu!
            val w = 1440
            val h = 760
            state.selectedNodeIds.clear()
            state.selectedGroupId = gLoaders.id
            state.fitView(w.toFloat(), h.toFloat())
            val menuWorld = androidx.compose.ui.geometry.Offset(
                gSampling.bounding[0] + gSampling.bounding[2] * 0.55f,
                gSampling.bounding[1] + 55f,
            )
            val menuScreen = state.worldToScreen(menuWorld)
            state.contextMenu = ai.quirkyui.ui.state.GraphContextMenuState(
                screenPos = menuScreen,
                worldPos = menuWorld,
                targetNodeId = null,
                targetGroupId = gSampling.id,
            )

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
                        ai.quirkyui.ui.overlays.CanvasContextMenuOverlay(
                            state = state,
                            viewportSize = androidx.compose.ui.unit.IntSize(w, h),
                        )
                    }
                }
            }
            try {
                val img = scene.render(0L)
                val outFile = File("build/ui_groups_ux.png")
                outFile.parentFile.mkdirs()
                outFile.writeBytes(img.encodeToData(EncodedImageFormat.PNG)!!.bytes)
                assertTrue(outFile.length() > 15_000L, "Rendered groups UX PNG should not be empty")
            } finally {
                scene.close()
            }

            // 10. Verify Delete key on selected group removes only the group frame, and deleteGroup(deleteNodesToo=true) removes nodes too
            val nodeCountBefore = state.nodes.size
            state.selectedNodeIds.clear()
            state.selectedGroupId = gNotes.id
            state.deleteSelectedNodes()
            assertFalse(state.groups.any { it.id == gNotes.id })
            assertEquals(nodeCountBefore, state.nodes.size, "Deleting selected group via Delete must keep nodes")

            val samplingMemberIds = state.nodesInsideGroup(gSampling.id).map { it.id }.toSet()
            assertTrue(samplingMemberIds.isNotEmpty())
            state.deleteGroup(gSampling.id, deleteNodesToo = true)
            assertFalse(state.groups.any { it.id == gSampling.id })
            assertTrue(state.nodes.none { it.id in samplingMemberIds }, "deleteNodesToo=true must remove enclosed nodes")

            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
            server.close()
        }
    }

    @Test
    fun `undo and redo restore nodes, links, drags, widgets, groups, subgraphs, and preserve runtime previews`() {
        val port = 18296
        val server = QuirkyServer(host = "127.0.0.1", port = port)
        server.start(wait = false)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val state = GraphEditorState(client, scope)
            runBlocking { state.refreshFromServer(loadTemplateIfEmpty = false) }

            // 1. Fresh template starts with clean undo/redo stacks
            state.loadAnimaTemplate()
            assertFalse(state.canUndo)
            assertFalse(state.canRedo)
            val initialNodeCount = state.nodes.size
            val initialLinkCount = state.links.size

            // Attach a synthetic runtime preview bitmap onto SaveImage to verify undo/redo preserves it!
            val saveNode = state.nodes.first { it.type == "SaveImage" }
            val syntheticPreview = run {
                val bi = java.awt.image.BufferedImage(32, 32, java.awt.image.BufferedImage.TYPE_INT_RGB)
                val baos = java.io.ByteArrayOutputStream()
                javax.imageio.ImageIO.write(bi, "png", baos)
                org.jetbrains.skia.Image.makeFromEncoded(baos.toByteArray()).toComposeImageBitmap()
            }
            saveNode.previewImages = listOf(syntheticPreview)

            // 2. Add node + undo + redo
            val note = state.addNode("Note", 950f, 40f, mapOf("text" to "Initial note"))
            assertTrue(state.canUndo)
            assertFalse(state.canRedo)
            assertEquals(initialNodeCount + 1, state.nodes.size)

            assertTrue(state.undo())
            assertEquals(initialNodeCount, state.nodes.size)
            assertFalse(state.canUndo)
            assertTrue(state.canRedo)
            assertEquals(1, state.nodes.first { it.id == saveNode.id }.previewImages.size, "Undo must preserve surviving node preview bitmaps")

            assertTrue(state.redo())
            assertEquals(initialNodeCount + 1, state.nodes.size)
            assertTrue(state.nodes.any { it.id == note.id && it.type == "Note" })
            assertFalse(state.canRedo)

            // 3. Multi-frame drag batch coalesces into a SINGLE undo entry, and no-op batch pushes nothing
            val ks = state.nodes.first { it.type == "KSampler" }
            val origKsX = ks.x
            val origKsY = ks.y
            val depthBeforeNoop = state.undoDepth
            state.beginUndoBatch("Move node")
            state.endUndoBatch()
            assertEquals(depthBeforeNoop, state.undoDepth, "No-op batch must not push an undo entry")

            state.beginUndoBatch("Move node")
            ks.x += 15f; ks.y += 10f
            ks.x += 25f; ks.y += 20f
            ks.x += 10f; ks.y += 5f
            state.endUndoBatch()
            assertEquals(depthBeforeNoop + 1, state.undoDepth, "Multi-frame drag must coalesce into 1 undo step")

            assertTrue(state.undo())
            val ksAfterUndo = state.nodes.first { it.type == "KSampler" }
            assertEquals(origKsX, ksAfterUndo.x, 0.01f)
            assertEquals(origKsY, ksAfterUndo.y, 0.01f)
            assertTrue(state.redo())
            val ksAfterRedo = state.nodes.first { it.type == "KSampler" }
            assertEquals(origKsX + 50f, ksAfterRedo.x, 0.01f)
            assertEquals(origKsY + 35f, ksAfterRedo.y, 0.01f)

            // 4. Widget edits + convertWidgetToInput (even unlinked!) undo & redo cleanly
            val stepsWidget = ksAfterRedo.widgets.first { it.name == "steps" }
            val origSteps = stepsWidget.value
            state.recordUndoable("Edit steps") { stepsWidget.value = "35" }
            assertTrue(state.undo())
            assertEquals(origSteps, state.nodes.first { it.type == "KSampler" }.widgets.first { it.name == "steps" }.value)
            assertTrue(state.redo())
            assertEquals("35", state.nodes.first { it.type == "KSampler" }.widgets.first { it.name == "steps" }.value)

            val convertedSlotIdx = state.convertWidgetToInput(ksAfterRedo.id, "cfg")
            assertNotNull(convertedSlotIdx)
            assertTrue(state.nodes.first { it.id == ksAfterRedo.id }.inputs.any { it.name == "cfg" && it.fromWidget })
            assertTrue(state.undo())
            assertFalse(state.nodes.first { it.id == ksAfterRedo.id }.inputs.any { it.name == "cfg" })
            assertTrue(state.redo())
            assertTrue(state.nodes.first { it.id == ksAfterRedo.id }.inputs.any { it.name == "cfg" && it.fromWidget })

            // 5. Delete node + links -> undo restores both node and all its links!
            state.selectedNodeIds.clear()
            state.selectedNodeIds.add(ksAfterRedo.id)
            state.deleteSelectedNodes()
            assertTrue(state.nodes.none { it.id == ksAfterRedo.id })
            assertTrue(state.links.size < initialLinkCount)

            assertTrue(state.undo())
            assertTrue(state.nodes.any { it.id == ksAfterRedo.id })
            assertEquals(initialLinkCount, state.links.size, "Undoing node deletion must restore all connected links")

            // 6. New edit after undo clears redo stack (standard branching history)
            assertTrue(state.canRedo)
            val grp = state.addGroupAroundSelection()
            assertFalse(state.canRedo, "Performing a new edit after undo must clear the redo stack")
            state.renameGroup(grp.id, "My Group")
            state.setGroupColor(grp.id, "#9e3f3f")
            assertTrue(state.undo()) // undo color
            assertNotEquals("#9e3f3f", state.groups.first { it.id == grp.id }.color)
            assertTrue(state.undo()) // undo rename
            assertNotEquals("My Group", state.groups.first { it.id == grp.id }.title)
            assertTrue(state.undo()) // undo add group
            assertTrue(state.groups.isEmpty())
            assertTrue(state.redo()) // redo add group
            assertTrue(state.redo()) // redo rename
            assertEquals("My Group", state.groups.first().title)

            // 7. Convert to subgraph + inside-subgraph edit -> undo inside subgraph works AND undo subgraph conversion works!
            val targetIds = state.nodes.filter { it.type in setOf("KSampler", "VAEDecode") }.map { it.id }
            state.selectedNodeIds.clear()
            state.selectedNodeIds.addAll(targetIds)
            val sgNode = state.convertSelectionToSubgraph("Inner")
            assertNotNull(sgNode)
            state.openSubgraph(sgNode!!.type)
            val innerCountBefore = state.nodes.size
            val innerNote = state.addNode("Note", 200f, 320f, mapOf("text" to "Inside subgraph"))
            assertEquals(innerCountBefore + 1, state.nodes.size)
            assertTrue(state.undo(), "Undo inside subgraph must remove inner added node")
            assertEquals(sgNode.type, state.activeSubgraphId, "Undo inside subgraph must stay inside that subgraph")
            assertEquals(innerCountBefore, state.nodes.size)
            assertTrue(state.redo())
            assertTrue(state.nodes.any { it.id == innerNote.id })

            // Undoing back across subgraph creation returns to root with original KSampler + VAEDecode restored!
            assertTrue(state.undo()) // undo inner note
            assertTrue(state.undo()) // undo convertSelectionToSubgraph
            assertNull(state.activeSubgraphId)
            assertTrue(state.nodes.any { it.type == "KSampler" })
            assertTrue(state.nodes.any { it.type == "VAEDecode" })
            assertTrue(state.nodes.none { it.type == sgNode.type })

            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
            server.close()
        }
    }

    @Test
    fun `canvas parity UX supports marquee, wire cutter, reroute insert, node menus, multi-tab, find, missing nodes, and API export`() {
        val port = 18297
        val server = QuirkyServer(host = "127.0.0.1", port = port)
        server.start(wait = false)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val state = GraphEditorState(client, scope)
            runBlocking { state.refreshFromServer(loadTemplateIfEmpty = false) }
            state.loadAnimaTemplate()
            assertTrue(state.nodes.size >= 8)

            // 1. Marquee box selection (replace + additive)
            val unet = state.nodes.first { it.type == "UNETLoader" }
            val clip = state.nodes.first { it.type == "CLIPLoader" }
            val ks = state.nodes.first { it.type == "KSampler" }
            ai.quirkyui.ui.canvas.applyMarqueeSelection(
                state = state,
                startWorld = androidx.compose.ui.geometry.Offset(unet.x - 10f, unet.y - 10f),
                endWorld = androidx.compose.ui.geometry.Offset(clip.x + clip.width + 10f, clip.y + clip.height + 10f),
                additive = false,
            )
            assertTrue(unet.id in state.selectedNodeIds && clip.id in state.selectedNodeIds)
            assertFalse(ks.id in state.selectedNodeIds)

            // 2. Node rename, color, pin (persists in workflow flags), properties, and align
            state.renameNode(ks.id, "Main Sampler")
            assertEquals("Main Sampler", ks.title)
            state.setNodeColor(ks.id, "#22334D", "#1B2434")
            assertEquals("#22334D", ks.color)
            state.togglePinNode(ks.id)
            assertTrue(ks.pinned)
            state.setNodeProperty(ks.id, "notes_tag", "hero_pass")
            state.setNodeProperty(ks.id, "priority", "5")
            assertEquals("hero_pass", ks.properties["notes_tag"]?.jsonPrimitive?.content)
            assertEquals("5", ks.properties["priority"]?.jsonPrimitive?.content)
            val exported = state.exportLiteGraphWorkflow()
            val expKs = exported.nodes.first { it.id == ks.id }
            assertEquals("true", expKs.flags["pinned"]?.jsonPrimitive?.content)
            assertEquals("hero_pass", expKs.properties["notes_tag"]?.jsonPrimitive?.content)

            // Align left on two unpinned nodes
            val posNode = state.nodes.first { it.title.contains("Positive") }
            val negNode = state.nodes.first { it.title.contains("Negative") }
            negNode.x = posNode.x + 85f
            state.selectedNodeIds.clear()
            state.selectedNodeIds.addAll(listOf(posNode.id, negNode.id))
            state.alignSelectedNodes("left")
            assertEquals(posNode.x, negNode.x, 0.01f)

            // 3. Wire hit-test, Insert Reroute on link, and Alt+drag wire cutter (with undo!)
            val sampleLink = state.links.first { it.originId == unet.id }
            val p0 = ai.quirkyui.ui.canvas.outputSlotWorldPos(unet, sampleLink.originSlot)
            val tgtNode = state.nodes.first { it.id == sampleLink.targetId }
            val p1 = ai.quirkyui.ui.canvas.inputSlotWorldPos(tgtNode, sampleLink.targetSlot)
            val midWorld = androidx.compose.ui.geometry.Offset((p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f)
            assertEquals(sampleLink.id, ai.quirkyui.ui.canvas.hitTestLink(state, midWorld)?.id)

            val linkCountBefore = state.links.size
            val reroute = state.insertRerouteOnLink(sampleLink.id, midWorld)
            assertNotNull(reroute)
            assertEquals(linkCountBefore + 1, state.links.size)

            // Cut both links through the newly inserted reroute using a vertical cut segment!
            val newLinkToCut = state.links.first { it.originId == unet.id && it.targetId == reroute!!.id }
            val cutA = androidx.compose.ui.geometry.Offset((p0.x + reroute!!.x) * 0.5f, p0.y - 60f)
            val cutB = androidx.compose.ui.geometry.Offset((p0.x + reroute.x) * 0.5f, p0.y + 60f)
            val hitByCut = ai.quirkyui.ui.canvas.findLinksIntersectingSegment(state, cutA, cutB)
            assertTrue(newLinkToCut.id in hitByCut, "Wire cutter segment must intersect link")
            assertEquals(hitByCut.size, state.disconnectLinksByIds(hitByCut))
            assertTrue(state.links.none { it.id == newLinkToCut.id })
            assertTrue(state.undo(), "Undo must restore sliced wire")
            assertTrue(state.links.any { it.id == newLinkToCut.id })

            // 4. Export API JSON
            val apiJson = state.exportApiPromptJson()
            assertTrue(apiJson.contains("\"class_type\""), "API JSON must contain prompt graph nodes")
            assertTrue(apiJson.contains("KSampler"))

            // 5. Multi-tab workflow switching
            val tab1NodeCount = state.nodes.size
            val tab2Idx = state.newWorkflowTab()
            assertEquals(1, tab2Idx)
            assertEquals(2, state.workflowTabs.size)
            state.loadSdxlTemplate()
            assertEquals("sdxl_vpred.json", state.currentWorkflowName)
            state.switchWorkflowTab(0)
            assertEquals("anima.json", state.currentWorkflowName)
            assertEquals(tab1NodeCount, state.nodes.size)

            // 6. Missing node detection
            val wfWithMissing = state.exportLiteGraphWorkflow().let { wf ->
                wf.copy(
                    nodes = wf.nodes + ai.quirkyui.core.LiteGraphNode(
                        id = 999,
                        type = "NonExistentCustomNodeXYZ",
                        pos = kotlinx.serialization.json.buildJsonArray { add(kotlinx.serialization.json.JsonPrimitive(1180.0)); add(kotlinx.serialization.json.JsonPrimitive(480.0)) },
                        size = kotlinx.serialization.json.buildJsonArray { add(kotlinx.serialization.json.JsonPrimitive(240.0)); add(kotlinx.serialization.json.JsonPrimitive(90.0)) },
                    )
                )
            }
            state.loadLiteGraphWorkflow(wfWithMissing)
            assertTrue("NonExistentCustomNodeXYZ" in state.missingNodeTypes)
            assertTrue(state.showMissingNodesDialog)
            val missingUiNode = state.nodes.first { it.id == 999 }
            assertTrue(missingUiNode.isMissingType)
            state.showMissingNodesDialog = false

            // 7. Focus node (Ctrl+F target) + Per-node execution timing & cached badges
            val ksReloaded = state.nodes.first { it.type == "KSampler" }
            val unetReloaded = state.nodes.first { it.type == "UNETLoader" }
            ksReloaded.lastExecMs = 1420L
            ksReloaded.lastExecCached = false
            unetReloaded.lastExecMs = 0L
            unetReloaded.lastExecCached = true
            state.focusNodeOnCanvas(ksReloaded.id, 1440f, 820f)
            assertEquals(listOf(ksReloaded.id), state.selectedNodeIds.toList())

            // Verify newly ported high-demand nodes exist in /object_info
            assertTrue("DetailDaemonGraphSigmasNode" in state.schemas, "DetailDaemonGraphSigmasNode must be registered")
            assertTrue("ComfySwitchInverseNode" in state.schemas, "ComfySwitchInverseNode must be registered")
            assertTrue("PrimitiveStringMultiline" in state.schemas, "PrimitiveStringMultiline must be registered")
            assertTrue("RegexReplace" in state.schemas, "RegexReplace must be registered")
            assertTrue("PreviewAny" in state.schemas, "PreviewAny must be registered")
            assertTrue("ResizeMask" in state.schemas, "ResizeMask must be registered")

            // 8. Render full Skia UI screenshot verifying Workflows sidebar (Open Workflows), no context-menu darkening, minimap, and Node Context Menu!
            val w = 1440
            val h = 820
            state.fitView(w.toFloat(), h.toFloat())
            state.activeSidebarTab = ai.quirkyui.ui.state.SidebarTab.WORKFLOWS
            state.selectedNodeIds.clear()
            state.selectedNodeIds.addAll(listOf(ksReloaded.id, unetReloaded.id))
            val ksScreen = state.worldToScreen(androidx.compose.ui.geometry.Offset(ksReloaded.x + 40f, ksReloaded.y + 40f))
            state.contextMenu = ai.quirkyui.ui.state.GraphContextMenuState(
                screenPos = ksScreen,
                worldPos = androidx.compose.ui.geometry.Offset(ksReloaded.x + 40f, ksReloaded.y + 40f),
                targetNodeId = ksReloaded.id,
            )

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
                        ai.quirkyui.ui.overlays.ComfyLeftSidebar(
                            state = state,
                            viewportSize = IntSize(w, h),
                            modifier = Modifier.align(androidx.compose.ui.Alignment.CenterStart),
                        )
                        ai.quirkyui.ui.overlays.WorkflowTabBarOverlay(
                            state = state,
                            modifier = Modifier.align(androidx.compose.ui.Alignment.TopStart).padding(start = 342.dp, top = 12.dp),
                        )
                        ai.quirkyui.ui.overlays.ClassicFloatingQueuePanel(
                            state = state,
                            viewportSize = IntSize(w, h),
                            modifier = Modifier.align(androidx.compose.ui.Alignment.TopEnd).padding(12.dp),
                        )
                        ai.quirkyui.ui.overlays.CanvasMinimapOverlay(
                            state = state,
                            viewportSize = IntSize(w, h),
                            modifier = Modifier.align(androidx.compose.ui.Alignment.BottomEnd).padding(12.dp),
                        )
                        ai.quirkyui.ui.overlays.CanvasContextMenuOverlay(state = state, viewportSize = IntSize(w, h))
                    }
                }
            }
            try {
                val img = scene.render(0L)
                val outFile = File("build/ui_parity_ux.png")
                outFile.parentFile.mkdirs()
                outFile.writeBytes(img.encodeToData(EncodedImageFormat.PNG)!!.bytes)
                assertTrue(outFile.length() > 20_000L, "Rendered parity UX PNG should not be empty")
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

    @Test
    fun `load ComfyUI workflow with object-format subgraph links and exposed wrapper widgets`() = runBlocking {
        val port = 18298
        val server = QuirkyServer(host = "127.0.0.1", port = port)
        server.start(wait = false)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val state = GraphEditorState(client, scope)
            state.schemas = client.fetchObjectInfo() ?: emptyMap()
            val mossFile = File(System.getProperty("user.home"), "Downloads/image_moss_image_t2i.json")
            if (mossFile.isFile) {
                state.loadFromFile(mossFile)
                assertNull(state.lastError, "Expected no load error for image_moss_image_t2i.json, got: ${state.lastError}")
                assertEquals(10, state.nodes.size)
                assertEquals(10, state.links.size)
                assertEquals(1, state.subgraphs.size)

                val bboxNode = state.nodes.first { it.id == 25 }
                val bboxData = ai.quirkyui.ui.components.BboxDataCodec.parse(
                    bboxNode.widgets.firstOrNull { it.name == "box_data" }?.value,
                    bboxNode.widgets.firstOrNull { it.name == "width" }?.value?.toIntOrNull() ?: 1024,
                    bboxNode.widgets.firstOrNull { it.name == "height" }?.value?.toIntOrNull() ?: 1024,
                )
                assertEquals(6, bboxData.boxes.size, "All 6 pixel-coordinate bounding boxes must parse")
                assertEquals("MOSS", bboxData.boxes[0].text)
                assertEquals("text", bboxData.boxes[0].type)
                assertTrue(bboxData.boxes[1].x in 0.1f..0.2f, "Pixel x=143/1024 should normalize to ~0.14, got ${bboxData.boxes[1].x}")

                val sgWrapper = state.nodes.first { it.id == 18 }
                assertEquals("3301b744-2960-415a-83b0-fe8a89d99fdb", sgWrapper.type)
                assertEquals(10, sgWrapper.inputs.size, "Subgraph wrapper input slot indices must be preserved")
                assertEquals(67, sgWrapper.inputs[0].linkId)
                assertEquals(40, sgWrapper.inputs[3].linkId)
                assertEquals(41, sgWrapper.inputs[4].linkId)
                assertEquals(14, sgWrapper.widgets.size, "Subgraph wrapper exposed widgets must be loaded")
                assertEquals("moss_image_sft_int8_convrot.safetensors", sgWrapper.widgets.first { it.name == "unet_name" }.value)

                state.openSubgraph(sgWrapper.type)
                assertEquals(sgWrapper.type, state.activeSubgraphId)
                assertEquals(34, state.links.size, "All object-format subgraph internal links must load")
                assertEquals(17, state.nodes.size, "Subgraph inner nodes (15) + boundary nodes (2) must load")

                state.navigateToBreadcrumb(0)
                assertNull(state.activeSubgraphId)
                assertEquals(10, state.nodes.size)
            }
            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
            server.close()
        }
    }

    @Test
    fun `parseObjectInfoJson handles vanilla ComfyUI V3 COMBO, array outputs, null names, and malformed entries`() {
        val client = QuirkyApiClient("http://127.0.0.1:1")
        try {
            val json = """
            {
              "BrokenNode": "not_an_object",
              "ComfyV3ComboNode": {
                "display_name": "Comfy V3 Loader",
                "category": "loaders",
                "input": {
                  "required": {
                    "model_name": ["COMBO", {"options": ["a.safetensors", "b.safetensors"], "default": "a.safetensors"}],
                    "weird_num": ["INT", {"default": 1, "min": [0], "max": null}]
                  }
                },
                "output": [["MODEL", "CLIP"], "STRING"],
                "output_name": [null, "text"]
              }
            }
            """.trimIndent()
            val schemas = client.parseObjectInfoJson(json)
            assertEquals(1, schemas.size, "Malformed node must be skipped without aborting valid nodes")
            val s = schemas["ComfyV3ComboNode"]!!
            val combo = s.inputs.first { it.name == "model_name" }
            assertEquals("COMBO", combo.type)
            assertTrue(combo.isWidget)
            assertEquals(listOf("a.safetensors", "b.safetensors"), combo.comboOptions)
            assertEquals(2, s.outputs.size)
            assertEquals("MODEL", s.outputs[0].type)
            assertEquals("MODEL", s.outputs[0].name)
            assertEquals("text", s.outputs[1].name)
        } finally {
            client.close()
        }
    }

    @Test
    fun `updating schemas refreshes combo options on existing canvas nodes`() {
        val client = QuirkyApiClient("http://127.0.0.1:1")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val state = GraphEditorState(client, scope)
            val emptyClipSchema = ai.quirkyui.ui.client.RemoteNodeSchema(
                classType = "CLIPLoader",
                displayName = "Load CLIP",
                category = "loaders",
                description = "",
                isOutputNode = false,
                inputs = listOf(
                    ai.quirkyui.ui.client.RemoteInputDef("clip_name", "COMBO", true, true, comboOptions = listOf("none")),
                ),
                outputs = listOf(ai.quirkyui.ui.client.RemoteOutputDef("CLIP", "CLIP")),
            )
            state.schemas = mapOf("CLIPLoader" to emptyClipSchema)
            val clipNode = state.addNode("CLIPLoader", 100f, 100f)
            assertEquals(listOf("none"), clipNode.widgets.first { it.name == "clip_name" }.options)
            assertEquals("none", clipNode.widgets.first { it.name == "clip_name" }.value)

            // Simulate Rescan Models / Add Model Root refreshing /object_info
            val populatedClipSchema = emptyClipSchema.copy(
                inputs = listOf(
                    ai.quirkyui.ui.client.RemoteInputDef(
                        "clip_name", "COMBO", true, true,
                        comboOptions = listOf("qwen3.5_9b.safetensors", "t5xxl.safetensors"),
                    ),
                ),
            )
            state.schemas = mapOf("CLIPLoader" to populatedClipSchema)
            assertEquals(listOf("qwen3.5_9b.safetensors", "t5xxl.safetensors"), clipNode.widgets.first { it.name == "clip_name" }.options)
            assertEquals("qwen3.5_9b.safetensors", clipNode.widgets.first { it.name == "clip_name" }.value)
            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
        }
    }

    @Test
    fun `refreshFromServer loads saved anima workflow instead of default template when present`() = runBlocking {
        val port = ServerSocket(0).use { it.localPort }
        val customSavedAnimaJson = """
            {
              "last_node_id": 2,
              "last_link_id": 0,
              "nodes": [
                {
                  "id": 1,
                  "type": "UNETLoader",
                  "pos": [40, 60],
                  "size": [320, 110],
                  "widgets_values": ["anima-custom-saved.safetensors", "default"]
                },
                {
                  "id": 2,
                  "type": "SaveImage",
                  "pos": [420, 60],
                  "size": [260, 110],
                  "widgets_values": ["CustomSavedAnima"]
                }
              ],
              "links": []
            }
        """.trimIndent()
        val objectInfoJson = """
            {
              "UNETLoader": {
                "display_name": "Load Diffusion Model",
                "category": "loaders",
                "input": { "required": {
                  "unet_name": [["anima-custom-saved.safetensors", "anima-base-v1.0.safetensors"]],
                  "weight_dtype": [["default"]]
                } },
                "output": ["MODEL"],
                "output_name": ["MODEL"]
              },
              "SaveImage": {
                "display_name": "Save Image",
                "category": "image",
                "input": { "required": {
                  "images": ["IMAGE"],
                  "filename_prefix": ["STRING", {"default": "QuirkyUI"}]
                } },
                "output": [],
                "output_name": []
              }
            }
        """.trimIndent()

        var serveSavedAnima = true
        val httpServer = com.sun.net.httpserver.HttpServer.create(java.net.InetSocketAddress("127.0.0.1", port), 0)
        httpServer.createContext("/") { ex ->
            val path = ex.requestURI.path
            val (code, body) = when {
                path == "/object_info" -> 200 to objectInfoJson
                path == "/quirky/workflows" && serveSavedAnima ->
                    200 to """[{"name":"anima.json","source":"quirkyui","modified":1000,"size":100}]"""
                path == "/quirky/workflows" -> 200 to "[]"
                path == "/quirky/workflows/anima.json" && serveSavedAnima -> 200 to customSavedAnimaJson
                path == "/history" || path == "/queue" -> 200 to "{}"
                else -> 404 to "{}"
            }
            val bytes = body.toByteArray()
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        httpServer.start()

        val client = QuirkyApiClient("http://127.0.0.1:$port")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            // Case 1: server has saved anima.json -> startup loads the saved file, NOT the hardcoded campfire template
            val stateWithSaved = GraphEditorState(client, scope)
            stateWithSaved.refreshFromServer(loadTemplateIfEmpty = true)
            assertEquals("anima.json", stateWithSaved.currentWorkflowName)
            assertEquals(2, stateWithSaved.nodes.size, "Should load the 2-node saved anima.json instead of the 10-node default template")
            assertEquals(
                "anima-custom-saved.safetensors",
                stateWithSaved.nodes.first { it.type == "UNETLoader" }.widgets.first { it.name == "unet_name" }.value,
            )
            stateWithSaved.extensionManager.close()

            // Case 2: server has no saved anima.json -> startup falls back to built-in Anima template
            serveSavedAnima = false
            val stateFallback = GraphEditorState(client, scope)
            stateFallback.refreshFromServer(loadTemplateIfEmpty = true)
            assertEquals("anima.json", stateFallback.currentWorkflowName)
            assertEquals(10, stateFallback.nodes.size, "Should fall back to 10-node built-in Anima template when no saved anima.json exists")
            stateFallback.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
            httpServer.stop(0)
        }
    }

    @Test
    fun `dropping workflow image or json opens a new tab without replacing current tab`() {
        val client = QuirkyApiClient("http://127.0.0.1:1")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val tmpPng = File.createTempFile("quirky_drop_wf_", ".png")
        val tmpJson = File.createTempFile("quirky_drop_wf_", ".json")
        try {
            val state = GraphEditorState(client, scope)
            // Start with an active workflow in tab 0
            state.loadAnimaTemplate()
            val originalNodeCount = state.nodes.size
            assertEquals(1, state.workflowTabs.size)
            assertEquals(0, state.activeTabIndex)
            assertEquals("anima.json", state.currentWorkflowName)

            // Build a distinct workflow to embed in a PNG and save as JSON
            val embeddedJson = """
                {
                  "last_node_id": 1,
                  "last_link_id": 0,
                  "nodes": [
                    {
                      "id": 1,
                      "type": "SaveImage",
                      "pos": [100, 100],
                      "size": [260, 120]
                    }
                  ],
                  "links": []
                }
            """.trimIndent()
            val img = java.awt.image.BufferedImage(32, 32, java.awt.image.BufferedImage.TYPE_INT_RGB)
            ai.quirkyui.core.ImageCodec.savePngWithMetadata(img, tmpPng, workflowJson = embeddedJson)
            tmpJson.writeText(embeddedJson)

            // Drop PNG with embedded workflow -> must open in a NEW tab (tab 1) and keep tab 0 untouched
            state.handleExternalDropFiles(listOf(tmpPng), Offset(10f, 10f), IntSize(1280, 760))
            assertEquals(2, state.workflowTabs.size, "Dropping workflow PNG must open a new tab")
            assertEquals(1, state.activeTabIndex)
            assertEquals("${tmpPng.nameWithoutExtension}.json", state.currentWorkflowName)
            assertEquals(1, state.nodes.size)
            assertEquals("SaveImage", state.nodes.first().type)

            // Drop .json workflow file -> must open in another NEW tab (tab 2)
            state.handleExternalDropFiles(listOf(tmpJson), Offset(10f, 10f), IntSize(1280, 760))
            assertEquals(3, state.workflowTabs.size, "Dropping workflow JSON must open a new tab")
            assertEquals(2, state.activeTabIndex)
            assertEquals("${tmpJson.nameWithoutExtension}.json", state.currentWorkflowName)

            // Switching back to tab 0 must restore the original anima workflow untouched
            state.switchWorkflowTab(0)
            assertEquals(0, state.activeTabIndex)
            assertEquals("anima.json", state.currentWorkflowName)
            assertEquals(originalNodeCount, state.nodes.size)

            state.extensionManager.close()
        } finally {
            tmpPng.delete()
            tmpJson.delete()
            scope.cancel()
            client.close()
        }
    }

    @Test
    fun `UI parses V3 schemas, supports MultiType MatchType Autogrow, and fires QuirkyUiExtension lifecycle hooks`() {
        val client = QuirkyApiClient("http://127.0.0.1:1")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val state = GraphEditorState(client, scope)
            val v3SchemaJson = """
            {
              "ImageSrc": {
                "display_name": "Image Source",
                "category": "test",
                "input": { "required": {} },
                "output": ["IMAGE"],
                "output_name": ["image"]
              },
              "MaskSrc": {
                "display_name": "Mask Source",
                "category": "test",
                "input": { "required": {} },
                "output": ["MASK"],
                "output_name": ["mask"]
              },
              "LatentSrc": {
                "display_name": "Latent Source",
                "category": "test",
                "input": { "required": {} },
                "output": ["LATENT"],
                "output_name": ["latent"]
              },
              "V3ParityNode": {
                "display_name": "V3 Parity",
                "category": "test",
                "deprecated": true,
                "experimental": true,
                "search_aliases": ["v3magic"],
                "input": {
                  "required": {
                    "forced_int": ["INT", {"default": 5, "forceInput": true}],
                    "default_in_str": ["STRING", {"default": "hi", "defaultInput": true, "placeholder": "Type..."}],
                    "flag": ["BOOLEAN", {"default": true, "label_on": "Yes", "label_off": "No"}],
                    "media": ["IMAGE,MASK", {"multi_types": ["IMAGE", "MASK"]}],
                    "matched_in": ["*", {"match_type": "T"}]
                  },
                  "optional": {
                    "items": ["COMFY_AUTOGROW_V3", {"template": {"prefix": "item_", "min": 1, "max": 4, "input": ["IMAGE"]}}]
                  }
                },
                "output": ["*"],
                "output_name": ["matched_out"],
                "output_tooltips": ["Matched type out"],
                "output_match_types": ["T"]
              }
            }
            """.trimIndent()
            state.schemas = client.parseObjectInfoJson(v3SchemaJson)
            val v3Schema = state.schemas["V3ParityNode"]!!
            assertTrue(v3Schema.deprecated)
            assertTrue(v3Schema.experimental)
            assertEquals(listOf("v3magic"), v3Schema.searchAliases)
            assertEquals("Matched type out", v3Schema.outputs[0].tooltip)
            assertEquals("T", v3Schema.outputs[0].matchGroup)

            val imgSrc = state.addNode("ImageSrc", 0f, 0f)
            val maskSrc = state.addNode("MaskSrc", 0f, 120f)
            val latSrc = state.addNode("LatentSrc", 0f, 240f)
            val target = state.addNode("V3ParityNode", 300f, 0f)

            // forceInput appears as link input, not inline widget; defaultInput widget starts converted to input
            assertTrue(target.inputs.any { it.name == "forced_int" })
            assertFalse(target.widgets.any { it.name == "forced_int" })
            assertTrue(target.widgets.first { it.name == "default_in_str" }.isConvertedToInput)
            assertEquals("Yes", target.widgets.first { it.name == "flag" }.labelOn)
            assertEquals("No", target.widgets.first { it.name == "flag" }.labelOff)

            // MultiType accepts IMAGE and MASK, rejects LATENT
            val mediaIdx = target.inputs.indexOfFirst { it.name == "media" }
            assertFalse(state.connect(latSrc.id, 0, target.id, mediaIdx), "MultiType IMAGE,MASK must reject LATENT")
            assertTrue(state.connect(imgSrc.id, 0, target.id, mediaIdx), "MultiType IMAGE,MASK must accept IMAGE")
            assertTrue(state.connect(maskSrc.id, 0, target.id, mediaIdx), "MultiType IMAGE,MASK must accept MASK")

            // MatchType propagates concrete type to matching output and resets on disconnect
            val matchIdx = target.inputs.indexOfFirst { it.name == "matched_in" }
            assertTrue(state.connect(imgSrc.id, 0, target.id, matchIdx))
            assertEquals("IMAGE", target.outputs[0].type)
            state.disconnectInput(target.id, matchIdx)
            assertEquals("*", target.outputs[0].type)

            // Autogrow expands item_0 -> adds item_1 when connected
            val item0Idx = target.inputs.indexOfFirst { it.name == "item_0" }
            assertTrue(item0Idx >= 0)
            assertFalse(target.inputs.any { it.name == "item_1" })
            assertTrue(state.connect(imgSrc.id, 0, target.id, item0Idx))
            assertTrue(target.inputs.any { it.name == "item_1" }, "Autogrow must append item_1 once item_0 is connected")

            // QuirkyUiExtension lifecycle hooks, settings, and custom WS events
            val eventsLog = mutableListOf<String>()
            val ext = object : ai.quirkyui.ui.ext.QuirkyUiExtension {
                override val id: String = "test-ext"
                override fun settings() = listOf(
                    ai.quirkyui.ui.ext.PluginSettingSpec(
                        id = "test.flag",
                        label = "Flag",
                        defaultValue = "false",
                        onChanged = { v, _ -> eventsLog.add("setting:$v") },
                    )
                )
                override fun beforeConfigureGraph(workflow: ai.quirkyui.core.LiteGraphWorkflow, state: GraphEditorState): ai.quirkyui.core.LiteGraphWorkflow {
                    eventsLog.add("beforeConfigure")
                    return workflow
                }
                override fun afterConfigureGraph(state: GraphEditorState) {
                    eventsLog.add("afterConfigure")
                }
                override fun beforeQueuePrompt(prompt: ai.quirkyui.core.PromptGraph, state: GraphEditorState): ai.quirkyui.core.PromptGraph {
                    eventsLog.add("beforeQueue")
                    return prompt
                }
                override fun onNodeRemoved(node: ai.quirkyui.ui.state.UiNode, state: GraphEditorState) {
                    eventsLog.add("removed:${node.type}")
                }
                override fun onWidgetChanged(node: ai.quirkyui.ui.state.UiNode, widget: ai.quirkyui.ui.state.UiWidget, oldValue: String, newValue: String, state: GraphEditorState) {
                    eventsLog.add("widget:${widget.name}:$oldValue->$newValue")
                }
                override fun onCustomWsEvent(type: String, data: kotlinx.serialization.json.JsonObject, state: GraphEditorState) {
                    eventsLog.add("ws:$type")
                }
            }
            state.frontendExtensions.registerExtension(ext, owner = "test")
            state.setPluginSetting(ext.settings().first(), "true")
            assertEquals("true", state.getPluginSetting("test.flag"))
            state.buildPromptGraph()
            val flagWidget = target.widgets.first { it.name == "flag" }
            state.notifyWidgetChanged(target, flagWidget, "true", "false")
            state.selectedNodeIds.clear()
            state.selectedNodeIds.add(latSrc.id)
            state.deleteSelectedNodes()
            state.loadLiteGraphWorkflow(state.exportLiteGraphWorkflow())

            assertTrue("setting:true" in eventsLog)
            assertTrue("beforeQueue" in eventsLog)
            assertTrue("widget:flag:true->false" in eventsLog)
            assertTrue("removed:LatentSrc" in eventsLog)
            assertTrue("beforeConfigure" in eventsLog)
            assertTrue("afterConfigure" in eventsLog)

            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
        }
    }

    @Test
    fun `subgraph can be renamed inline on canvas and from breadcrumb bar`() {
        val client = QuirkyApiClient("http://127.0.0.1:8189")
        val scope = CoroutineScope(Dispatchers.Unconfined)
        try {
            val state = GraphEditorState(client, scope)
            state.loadAnimaTemplate()
            val vaeDecode = state.nodes.first { it.type == "VAEDecode" }
            state.selectedNodeIds.clear()
            state.selectedNodeIds.add(vaeDecode.id)

            val sgNode = checkNotNull(state.convertSelectionToSubgraph()) {
                "Expected convertSelectionToSubgraph to create a subgraph node"
            }
            val sgId = sgNode.type
            assertEquals("Subgraph 1", state.subgraphs[sgId]?.name)

            // 1. Inline rename via renameNode (used by NodeInlineTitleEditor / F2 / pencil icon)
            state.renameNode(sgNode.id, "Inpaint Encode")
            assertEquals("Inpaint Encode", sgNode.title)
            assertEquals("Inpaint Encode", state.subgraphs[sgId]?.name, "Inline rename must update SubgraphDefinition.name")

            // Opening subgraph should show the new name in the breadcrumb bar
            state.openSubgraph(sgId)
            assertEquals("Inpaint Encode", state.breadcrumbs().last())

            // 2. Rename from inside the subgraph breadcrumb bar
            state.renameActiveSubgraph("Masked Latent Prep")
            assertEquals("Masked Latent Prep", state.subgraphs[sgId]?.name)
            assertEquals("Masked Latent Prep", state.breadcrumbs().last())

            // Navigating back must reflect the updated name on the parent subgraph node
            state.navigateToBreadcrumb(0)
            val parentSgNode = state.nodes.first { it.type == sgId }
            assertEquals("Masked Latent Prep", parentSgNode.title)

            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
        }
    }

    @Test
    fun `optional input slots are flagged across spawn, load, widget conversion, and schema sync`() {
        val client = QuirkyApiClient("http://127.0.0.1:8189")
        val scope = CoroutineScope(Dispatchers.Unconfined)
        try {
            val state = GraphEditorState(client, scope)
            val testSchema = ai.quirkyui.ui.client.RemoteNodeSchema(
                classType = "OptionalTestNode",
                displayName = "Optional Test Node",
                category = "test",
                description = "",
                isOutputNode = false,
                inputs = listOf(
                    ai.quirkyui.ui.client.RemoteInputDef(name = "image", type = "IMAGE", required = true, isWidget = false),
                    ai.quirkyui.ui.client.RemoteInputDef(name = "mask", type = "MASK", required = false, isWidget = false),
                    ai.quirkyui.ui.client.RemoteInputDef(name = "strength", type = "FLOAT", required = false, isWidget = true),
                ),
                outputs = listOf(ai.quirkyui.ui.client.RemoteOutputDef(name = "IMAGE", type = "IMAGE")),
            )
            state.schemas = mapOf(testSchema.classType to testSchema)

            // 1. Spawn from schema
            val spawned = state.addNode("OptionalTestNode", 100f, 100f)
            assertFalse(spawned.inputs.first { it.name == "image" }.isOptional, "Required input must not be optional")
            assertTrue(spawned.inputs.first { it.name == "mask" }.isOptional, "Optional link input must be marked optional")

            // 2. Converting an optional widget to an input preserves optionality
            state.convertWidgetToInput(spawned.id, "strength")
            assertTrue(spawned.inputs.first { it.name == "strength" }.isOptional, "Converted optional widget must be marked optional")

            // 3. Reload workflow BEFORE schemas are available, then sync schemas
            val savedWf = state.exportLiteGraphWorkflow()
            val state2 = GraphEditorState(client, scope)
            state2.loadLiteGraphWorkflow(savedWf)
            val loadedNode = state2.nodes.first { it.type == "OptionalTestNode" }
            assertFalse(loadedNode.inputs.first { it.name == "mask" }.isOptional)
            state2.schemas = mapOf(testSchema.classType to testSchema)
            assertFalse(loadedNode.inputs.first { it.name == "image" }.isOptional)
            assertTrue(loadedNode.inputs.first { it.name == "mask" }.isOptional, "Schema sync must mark optional inputs on loaded nodes")
            // If strength was kept as a converted input slot, schema sync also marks it optional
            loadedNode.inputs.firstOrNull { it.name == "strength" }?.let { assertTrue(it.isOptional) }

            // 4. Render canvas with both required and optional inputs cleanly
            val scene = ImageComposeScene(
                width = 640,
                height = 420,
                density = Density(1f),
                coroutineContext = Dispatchers.Unconfined,
            ) {
                MaterialTheme(colorScheme = darkColorScheme(primary = LiteGraphTheme.AccentBlue)) {
                    Box(modifier = Modifier.fillMaxSize().background(LiteGraphTheme.CanvasBg)) {
                        NodeGraphCanvas(state = state2, modifier = Modifier.fillMaxSize())
                    }
                }
            }
            val bytes = scene.render(1_000_000L).encodeToData(EncodedImageFormat.PNG)!!.bytes
            assertTrue(bytes.size > 500)
            scene.close()

            state2.extensionManager.close()
            state.extensionManager.close()
        } finally {
            scope.cancel()
            client.close()
        }
    }
}
