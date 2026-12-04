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
        if (File("/home/levzzz/ComfyUI/models").isDirectory) {
            assertTrue(checkpoints.any { it.contains("NoobAI") || it.contains("rouwei") })
            assertTrue(diffusion.any { it.contains("anima-base") })
            assertTrue(vaes.any { it.contains("wan_2.1_vae") })
            assertTrue(encoders.any { it.contains("qwen_3_06b") })
        }
    }

    @Test
    fun `test Nodes 1_0 workflow parsing on real ComfyUI default_workflow json`() {
        val defaultWf = File("/home/levzzz/ComfyUI/default_workflow.json")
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
}
