package ai.quirkyui.core

import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.awt.image.BufferedImage
import java.io.File
import java.util.concurrent.atomic.AtomicInteger

class CoreEngineTest {

    @Test
    fun `test FolderPaths discovers local ComfyUI models`() {
        val checkpoints = FolderPaths.listFiles("checkpoints")
        val diffusion = FolderPaths.listFiles("diffusion_models")
        val vaes = FolderPaths.listFiles("vae")
        val encoders = FolderPaths.listFiles("text_encoders")
        println("Found checkpoints=${checkpoints.size}, diffusion=${diffusion.size}, vaes=${vaes.size}, text_encoders=${encoders.size}")
        if (File(FolderPaths.comfyUiDir, "models").isDirectory) {
            assertTrue(checkpoints.isNotEmpty() || diffusion.isNotEmpty() || vaes.isNotEmpty() || encoders.isNotEmpty())
        }
    }

    @Test
    fun `test Nodes 1_0 workflow parsing on real ComfyUI default_workflow json`() {
        val defaultWf = File(FolderPaths.comfyUiDir, "default_workflow.json")
        if (!defaultWf.isFile) return
        val wf = WorkflowJson.parseWorkflow(defaultWf.readText())
        assertTrue(wf.nodes.isNotEmpty())
        assertTrue(wf.links.isNotEmpty())
        val reencoded = WorkflowJson.encodeWorkflow(wf)
        val reparsed = WorkflowJson.parseWorkflow(reencoded)
        assertEquals(wf.nodes.size, reparsed.nodes.size)
        assertEquals(wf.links.size, reparsed.links.size)
    }

    @Test
    fun `test PNG workflow and prompt metadata round-trip`() {
        val tmp = File.createTempFile("quirky_meta_test", ".png")
        try {
            val img = BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB)
            val promptJson = """{"1":{"class_type":"EmptyLatentImage","inputs":{"width":512}}}"""
            val workflowJson = """{"last_node_id":1,"nodes":[],"links":[]}"""
            ImageCodec.savePngWithMetadata(img, tmp, promptJson = promptJson, workflowJson = workflowJson)
            val read = ImageCodec.readPngMetadata(tmp)
            assertEquals(promptJson, read["prompt"])
            assertEquals(workflowJson, read["workflow"])
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun `test DAG execution engine with caching and topological sort`() = runBlocking {
        val registry = NodeRegistry()
        val addCalls = AtomicInteger(0)
        val sinkCalls = AtomicInteger(0)

        registry.register(quirkyNode("AddNumbers") {
            intInput("a", default = 1)
            intInput("b", default = 2)
            output("SUM", "INT")
            execute { inp ->
                addCalls.incrementAndGet()
                NodeResult(listOf(inp.long("a") + inp.long("b")))
            }
        })
        registry.register(quirkyNode("SinkNode") {
            isOutputNode = true
            input("val", "INT")
            intInput("mult", default = 1)
            execute { inp ->
                sinkCalls.incrementAndGet()
                val v = inp.long("val") * inp.long("mult")
                NodeResult(ui = buildJsonObject { put("result", v) })
            }
        })

        val engine = ExecutionEngine(registry)
        val prompt1: PromptGraph = mapOf(
            "1" to PromptNode("AddNumbers", mapOf("a" to JsonPrimitive(10), "b" to JsonPrimitive(32))),
            "2" to PromptNode("SinkNode", mapOf("val" to buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) }, "mult" to JsonPrimitive(2))),
        )
        val r1 = engine.execute("p1", prompt1)
        assertEquals("success", r1.status)
        assertEquals(JsonPrimitive(84L), r1.outputs["2"]!!["result"])
        assertEquals(1, addCalls.get())
        assertEquals(1, sinkCalls.get())

        // Re-run changing only downstream mult: upstream AddNumbers MUST be cached!
        val prompt2: PromptGraph = mapOf(
            "1" to PromptNode("AddNumbers", mapOf("a" to JsonPrimitive(10), "b" to JsonPrimitive(32))),
            "2" to PromptNode("SinkNode", mapOf("val" to buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) }, "mult" to JsonPrimitive(3))),
        )
        val r2 = engine.execute("p2", prompt2)
        assertEquals("success", r2.status)
        assertEquals(JsonPrimitive(126L), r2.outputs["2"]!!["result"])
        assertEquals(1, addCalls.get(), "Upstream AddNumbers should be served from cache")
        assertEquals(2, sinkCalls.get())
    }

    @Test
    fun `test custom model root formats COMFY A1111 and SDNEXT`() {
        val prevDto = QuirkyRuntimeSettings.toDto()
        val tmpRoot = java.nio.file.Files.createTempDirectory("quirky_model_roots_test").toFile()
        try {
            // 1. ComfyUI layout
            val comfyDir = File(tmpRoot, "my_comfy")
            File(comfyDir, "models/checkpoints").apply { mkdirs(); File(this, "comfy_ckpt.safetensors").writeText("x") }
            File(comfyDir, "models/diffusion_models").apply { mkdirs(); File(this, "comfy_dit.safetensors").writeText("x") }
            File(comfyDir, "models/vae").apply { mkdirs(); File(this, "comfy_vae.safetensors").writeText("x") }
            val customTokDir = File(comfyDir, "comfy/text_encoders/custom_test_tokenizer").apply { mkdirs() }

            // 2. A1111 / Forge layout
            val a1111Dir = File(tmpRoot, "my_a1111")
            File(a1111Dir, "models/Stable-diffusion").apply { mkdirs(); File(this, "a1111_sdxl.safetensors").writeText("x") }
            File(a1111Dir, "models/VAE").apply { mkdirs(); File(this, "a1111_vae.safetensors").writeText("x") }
            File(a1111Dir, "models/Lora").apply { mkdirs(); File(this, "a1111_lora.safetensors").writeText("x") }
            File(a1111Dir, "models/ControlNet").apply { mkdirs(); File(this, "a1111_cn.safetensors").writeText("x") }
            File(a1111Dir, "models/ESRGAN").apply { mkdirs(); File(this, "a1111_upscale.pth").writeText("x") }
            File(a1111Dir, "embeddings").apply { mkdirs(); File(this, "a1111_emb.pt").writeText("x") }

            // 3. SD.Next layout
            val sdnextDir = File(tmpRoot, "my_sdnext")
            File(sdnextDir, "models/Stable-diffusion").apply { mkdirs(); File(this, "sdnext_ckpt.safetensors").writeText("x") }
            File(sdnextDir, "models/UNET").apply { mkdirs(); File(this, "sdnext_unet.safetensors").writeText("x") }
            File(sdnextDir, "models/LyCORIS").apply { mkdirs(); File(this, "sdnext_lyco.safetensors").writeText("x") }

            QuirkyRuntimeSettings.apply(
                prevDto.copy(
                    autoDetectLocalComfyUi = false,
                    modelRoots = listOf(
                        ModelRootEntry(comfyDir.absolutePath, ModelRootFormat.COMFY.name, enabled = true),
                        ModelRootEntry(a1111Dir.absolutePath, ModelRootFormat.A1111.name, enabled = true),
                        ModelRootEntry(sdnextDir.absolutePath, ModelRootFormat.SDNEXT.name, enabled = true),
                    ),
                )
            )

            assertTrue("comfy_ckpt.safetensors" in FolderPaths.listFiles("checkpoints"))
            assertTrue("a1111_sdxl.safetensors" in FolderPaths.listFiles("checkpoints"))
            assertTrue("sdnext_ckpt.safetensors" in FolderPaths.listFiles("checkpoints"))
            assertTrue("comfy_dit.safetensors" in FolderPaths.listFiles("diffusion_models"))
            assertTrue("sdnext_unet.safetensors" in FolderPaths.listFiles("diffusion_models"))
            assertTrue("comfy_vae.safetensors" in FolderPaths.listFiles("vae"))
            assertTrue("a1111_vae.safetensors" in FolderPaths.listFiles("vae"))
            assertTrue("a1111_lora.safetensors" in FolderPaths.listFiles("loras"))
            assertTrue("sdnext_lyco.safetensors" in FolderPaths.listFiles("loras"))
            assertTrue("a1111_cn.safetensors" in FolderPaths.listFiles("controlnet"))
            assertTrue("a1111_upscale.pth" in FolderPaths.listFiles("upscale_models"))
            assertTrue("a1111_emb.pt" in FolderPaths.listFiles("embeddings"))
            assertEquals(customTokDir.canonicalPath, FolderPaths.resolveTokenizerDir("custom_test_tokenizer").canonicalPath)

            // Disabling the A1111 root must remove A1111 models on reload
            QuirkyRuntimeSettings.apply(
                QuirkyRuntimeSettings.toDto().copy(
                    modelRoots = listOf(
                        ModelRootEntry(comfyDir.absolutePath, ModelRootFormat.COMFY.name, enabled = true),
                        ModelRootEntry(a1111Dir.absolutePath, ModelRootFormat.A1111.name, enabled = false),
                        ModelRootEntry(sdnextDir.absolutePath, ModelRootFormat.SDNEXT.name, enabled = true),
                    ),
                )
            )
            assertFalse("a1111_sdxl.safetensors" in FolderPaths.listFiles("checkpoints"))
            assertTrue("comfy_ckpt.safetensors" in FolderPaths.listFiles("checkpoints"))
            assertTrue("sdnext_ckpt.safetensors" in FolderPaths.listFiles("checkpoints"))
        } finally {
            QuirkyRuntimeSettings.apply(prevDto, reloadFolders = true)
            FolderPaths.reloadPaths()
            tmpRoot.deleteRecursively()
        }
    }

    @Test
    fun `test ComfyUI subgraph with object links and exposed widget values`() {
        val wfJson = """
        {
          "last_node_id": 20,
          "last_link_id": 30,
          "nodes": [
            {
              "id": 1,
              "type": "ResolutionSelector",
              "outputs": [{"name": "width", "type": "INT", "links": [10]}],
              "widgets_values": ["1:1", 1, 16]
            },
            {
              "id": 2,
              "type": "sg-uuid-1",
              "inputs": [
                {"name": "enable", "label": "enable_flag", "type": "BOOLEAN", "widget": {"name": "enable"}, "link": null},
                {"name": "width", "type": "INT", "widget": {"name": "width"}, "link": 10}
              ],
              "outputs": [{"name": "OUT", "type": "STRING", "links": [11]}],
              "widgets_values": [false, 512, "custom_model.safetensors"],
              "widgets_values_named": {
                "enable": false,
                "width": 512,
                "model_name": "custom_model.safetensors"
              }
            },
            {
              "id": 3,
              "type": "SaveOutput",
              "inputs": [{"name": "text", "type": "STRING", "link": 11}]
            }
          ],
          "links": [
            [10, 1, 0, 2, 1, "INT"],
            [11, 2, 0, 3, 0, "STRING"]
          ],
          "definitions": {
            "subgraphs": [
              {
                "id": "sg-uuid-1",
                "name": "Test Subgraph",
                "inputNode": {"id": -10, "bounding": [0, 0, 140, 120]},
                "outputNode": {"id": -20, "bounding": [500, 0, 140, 120]},
                "inputs": [
                  {"id": "i0", "name": "enable", "type": "BOOLEAN", "linkIds": [1], "label": "enable_flag"},
                  {"id": "i1", "name": "width", "type": "INT", "linkIds": [2]},
                  {"id": "i2", "name": "model_name", "type": "COMBO", "linkIds": [3]}
                ],
                "outputs": [
                  {"id": "o0", "name": "OUT", "type": "STRING", "linkIds": [4]}
                ],
                "nodes": [
                  {
                    "id": 10,
                    "type": "InnerNode",
                    "inputs": [
                      {"name": "enable", "type": "BOOLEAN", "widget": {"name": "enable"}, "link": 1},
                      {"name": "width", "type": "INT", "widget": {"name": "width"}, "link": 2},
                      {"name": "model_name", "type": "COMBO", "widget": {"name": "model_name"}, "link": 3}
                    ],
                    "outputs": [{"name": "OUT", "type": "STRING", "links": [4]}],
                    "widgets_values": [true, 1024, "default_model.safetensors"]
                  }
                ],
                "links": [
                  {"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 10, "target_slot": 0, "type": "BOOLEAN"},
                  {"id": 2, "origin_id": -10, "origin_slot": 1, "target_id": 10, "target_slot": 1, "type": "INT"},
                  {"id": 3, "origin_id": -10, "origin_slot": 2, "target_id": 10, "target_slot": 2, "type": "COMBO"},
                  {"id": 4, "origin_id": 10, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "STRING"}
                ]
              }
            ]
          }
        }
        """.trimIndent()

        val wf = WorkflowJson.parseWorkflow(wfJson)
        val sg = wf.definitions!!.subgraphs.single()
        assertEquals(4, sg.links.size)
        assertEquals(4, sg.links.mapNotNull { LiteGraphLink.fromJsonElement(it) }.size)

        val prompt = WorkflowJson.toPromptGraph(wf) { classType ->
            when (classType) {
                "InnerNode" -> listOf(
                    WorkflowJson.WidgetSpecInfo("enable"),
                    WorkflowJson.WidgetSpecInfo("width"),
                    WorkflowJson.WidgetSpecInfo("model_name"),
                )
                else -> null
            }
        }
        val inner = prompt["2:10"]
        assertNotNull(inner, "Inner subgraph node must be compiled")
        assertEquals(JsonPrimitive(false), inner!!.inputs["enable"], "Unlinked subgraph widget override must propagate")
        assertEquals(buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) }, inner.inputs["width"], "Linked subgraph input must trace to upstream node")
        assertEquals(JsonPrimitive("custom_model.safetensors"), inner.inputs["model_name"], "Exposed-only subgraph widget must propagate")
        assertEquals(buildJsonArray { add(JsonPrimitive("2:10")); add(JsonPrimitive(0)) }, prompt["3"]!!.inputs["text"])
    }
}
