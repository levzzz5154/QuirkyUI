package ai.quirkyui.server

import ai.quirkyui.core.*
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.torch.*
import io.ktor.client.request.*
import io.ktor.client.statement.*
import io.ktor.http.*
import io.ktor.server.testing.*
import kotlinx.coroutines.delay
import kotlinx.serialization.json.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

class QuirkyServerTest {

    @Test
    fun `test ComfyUI compatible HTTP endpoints and end-to-end KTS workflow execution`() = testApplication {
        val registry = NodeRegistry().also { BuiltinNodes.registerAll(it) }
        val customDir = File("../custom_nodes").takeIf { it.isDirectory } ?: File("custom_nodes")
        val customMgr = CustomNodeManager(registry, customDir).apply { loadAll() }
        val quirky = QuirkyServer(registry = registry, customNodeManager = customMgr)
        application {
            QuirkyServer.installQuirkyModule(this, quirky)
        }

        // 1. /object_info includes built-in + hot-loaded .quirky.kts custom node
        val infoResp = client.get("/object_info")
        assertEquals(HttpStatusCode.OK, infoResp.status)
        val infoJson = Json.parseToJsonElement(infoResp.bodyAsText()).jsonObject
        assertTrue("KSampler" in infoJson)
        assertTrue("CheckpointLoaderSimple" in infoJson)
        assertTrue("UNETLoader" in infoJson)
        assertTrue("CLIPLoader" in infoJson)
        assertTrue("EmptyFlux2LatentImage" in infoJson)
        assertTrue("QuirkyColorGrade" in infoJson)

        val statsResp = client.get("/system_stats")
        assertEquals(HttpStatusCode.OK, statsResp.status)
        assertTrue(statsResp.bodyAsText().contains("quirkyui_version"))

        // 2. Execute a real pipeline through POST /prompt: LoadImage -> QuirkyColorGrade (.quirky.kts) -> SaveImage
        val testInput = File(FolderPaths.inputDir, "quirky_server_e2e_input.png")
        val srcImg = BufferedImage(32, 32, BufferedImage.TYPE_INT_RGB).apply {
            for (y in 0 until 32) for (x in 0 until 32) setRGB(x, y, 0x804020)
        }
        ImageIO.write(srcImg, "png", testInput)

        val promptPayload = buildJsonObject {
            put("client_id", "test-client")
            put("prompt", buildJsonObject {
                put("1", buildJsonObject {
                    put("class_type", "LoadImage")
                    put("inputs", buildJsonObject { put("image", testInput.name) })
                })
                put("2", buildJsonObject {
                    put("class_type", "QuirkyColorGrade")
                    put("inputs", buildJsonObject {
                        put("image", buildJsonArray { add("1"); add(0) })
                        put("brightness", 1.5)
                        put("contrast", 1.0)
                        put("gamma", 1.0)
                    })
                })
                put("3", buildJsonObject {
                    put("class_type", "SaveImage")
                    put("inputs", buildJsonObject {
                        put("images", buildJsonArray { add("2"); add(0) })
                        put("filename_prefix", "QuirkyServerE2E")
                    })
                })
            })
            put("extra_data", buildJsonObject {
                put("extra_pnginfo", buildJsonObject {
                    put("workflow", buildJsonObject { put("last_node_id", 3) })
                })
            })
        }

        val postResp = client.post("/prompt") {
            contentType(ContentType.Application.Json)
            setBody(promptPayload.toString())
        }
        assertEquals(HttpStatusCode.OK, postResp.status)
        val promptId = Json.parseToJsonElement(postResp.bodyAsText()).jsonObject["prompt_id"]!!.jsonPrimitive.content

        // Wait for worker completion
        var histObj: JsonObject? = null
        repeat(40) {
            val h = Json.parseToJsonElement(client.get("/history/$promptId").bodyAsText()).jsonObject
            if (promptId in h) {
                histObj = h[promptId]!!.jsonObject
                return@repeat
            }
            delay(100)
        }
        assertNotNull(histObj, "Prompt $promptId should appear in /history")
        assertEquals("success", histObj!!["status"]!!.jsonObject["status_str"]!!.jsonPrimitive.content)

        val savedFilename = histObj!!["outputs"]!!.jsonObject["3"]!!.jsonObject["images"]!!
            .jsonArray[0].jsonObject["filename"]!!.jsonPrimitive.content

        // 3. Fetch saved PNG via /view and verify embedded ComfyUI metadata chunks!
        val viewResp = client.get("/view?filename=$savedFilename&type=output")
        assertEquals(HttpStatusCode.OK, viewResp.status)
        val savedFile = File(FolderPaths.outputDir, savedFilename)
        assertTrue(savedFile.isFile)
        val pngMeta = ImageCodec.readPngMetadata(savedFile)
        assertTrue(pngMeta["prompt"]?.contains("QuirkyColorGrade") == true, "Saved PNG must embed prompt JSON")
        assertTrue(pngMeta["workflow"]?.contains("last_node_id") == true, "Saved PNG must embed workflow JSON")

        testInput.delete()
        savedFile.delete()
        quirky.close()
    }

    @Test
    fun `test custom node manager API create toggle reload delete and model paths`() = testApplication {
        val tmpCustomDir = java.nio.file.Files.createTempDirectory("quirky_cn_mgr_test").toFile()
        val registry = NodeRegistry().also { BuiltinNodes.registerAll(it) }
        val customMgr = CustomNodeManager(registry, tmpCustomDir)
        customMgr.loadAll()
        val quirky = QuirkyServer(registry = registry, customNodeManager = customMgr)
        application {
            QuirkyServer.installQuirkyModule(this, quirky)
        }

        try {
            // 1. Initial inventory empty in isolated temp dir
            val inv0 = WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(
                client.get("/quirky/custom_nodes").bodyAsText()
            )
            assertEquals(0, inv0.totalPacks)

            // 2. Create starter .quirky.kts script -> compiles & registers node!
            val createResp = client.post("/quirky/custom_nodes/create_script") {
                contentType(ContentType.Application.Json)
                setBody("""{"name":"demo_gain"}""")
            }
            assertEquals(HttpStatusCode.OK, createResp.status)
            val inv1 = WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(createResp.bodyAsText())
            assertEquals(1, inv1.totalPacks)
            assertEquals(1, inv1.enabledPacks)
            val pack = inv1.packs.first()
            assertEquals("demo_gain.quirky.kts", pack.id)
            assertTrue(pack.enabled)
            assertEquals("loaded", pack.status)
            assertTrue(pack.nodes.any { it.classType == "DemoGain" })
            assertNotNull(registry["DemoGain"], "Created KTS node must be registered in /object_info")

            // 3. Disable pack -> renames to .disabled and unregisters node live!
            val disableResp = client.post("/quirky/custom_nodes/toggle") {
                contentType(ContentType.Application.Json)
                setBody("""{"id":"demo_gain.quirky.kts","enabled":false}""")
            }
            assertEquals(HttpStatusCode.OK, disableResp.status)
            val inv2 = WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(disableResp.bodyAsText())
            assertEquals(0, inv2.enabledPacks)
            assertEquals(1, inv2.disabledPacks)
            assertFalse(inv2.packs.first().enabled)
            assertNull(registry["DemoGain"], "Disabled KTS node must be unregistered immediately")
            assertTrue(File(tmpCustomDir, "demo_gain.quirky.kts.disabled").isFile)

            // 4. Re-enable pack -> restores file and registers node again!
            val enableResp = client.post("/quirky/custom_nodes/toggle") {
                contentType(ContentType.Application.Json)
                setBody("""{"id":"demo_gain.quirky.kts","enabled":true}""")
            }
            assertEquals(HttpStatusCode.OK, enableResp.status)
            val inv3 = WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(enableResp.bodyAsText())
            assertEquals(1, inv3.enabledPacks)
            assertNotNull(registry["DemoGain"], "Re-enabled KTS node must register again")

            // 5. Reload single pack
            val reloadResp = client.post("/quirky/custom_nodes/reload") {
                contentType(ContentType.Application.Json)
                setBody("""{"id":"demo_gain.quirky.kts"}""")
            }
            assertEquals(HttpStatusCode.OK, reloadResp.status)

            // 6. Delete pack
            val deleteResp = client.post("/quirky/custom_nodes/delete") {
                contentType(ContentType.Application.Json)
                setBody("""{"id":"demo_gain.quirky.kts"}""")
            }
            assertEquals(HttpStatusCode.OK, deleteResp.status)
            val inv4 = WorkflowJson.json.decodeFromString<CustomNodesInventoryDto>(deleteResp.bodyAsText())
            assertEquals(0, inv4.totalPacks)
            assertNull(registry["DemoGain"])

            // 7. Model paths & rescan endpoint
            val mpResp = client.get("/quirky/model_paths")
            assertEquals(HttpStatusCode.OK, mpResp.status)
            val mp = WorkflowJson.json.decodeFromString<ModelPathsStatusDto>(mpResp.bodyAsText())
            assertTrue("checkpoints" in mp.folderCounts)
            val rescanResp = client.post("/quirky/rescan_models")
            assertEquals(HttpStatusCode.OK, rescanResp.status)

            // 8. /upload/mask + LoadImage & LoadImageMask alpha extraction round-trip!
            val origImg = BufferedImage(32, 32, BufferedImage.TYPE_INT_RGB).apply {
                for (y in 0 until 32) for (x in 0 until 32) setRGB(x, y, (200 shl 16) or (100 shl 8) or 50)
            }
            val origName = "mask_test_orig_${System.currentTimeMillis()}.png"
            val origFile = File(FolderPaths.inputDir, origName)
            ImageIO.write(origImg, "png", origFile)

            // Create mask PNG: left half transparent (alpha=0 -> mask=1.0), right half opaque (alpha=255 -> mask=0.0)
            val maskImg = BufferedImage(32, 32, BufferedImage.TYPE_INT_ARGB).apply {
                for (y in 0 until 32) for (x in 0 until 32) {
                    val alpha = if (x < 16) 0 else 255
                    setRGB(x, y, (alpha shl 24))
                }
            }
            val maskBaos = java.io.ByteArrayOutputStream()
            ImageIO.write(maskImg, "png", maskBaos)
            val maskFilename = "clipspace-mask-test-${System.currentTimeMillis()}.png"
            val uploadResp = client.post("/upload/mask") {
                setBody(
                    io.ktor.client.request.forms.MultiPartFormDataContent(
                        io.ktor.client.request.forms.formData {
                            append("type", "input")
                            append("subfolder", "clipspace")
                            append("original_ref", """{"filename":"$origName","subfolder":"","type":"input"}""")
                            append(
                                "image",
                                maskBaos.toByteArray(),
                                Headers.build {
                                    append(HttpHeaders.ContentType, "image/png")
                                    append(HttpHeaders.ContentDisposition, "filename=\"$maskFilename\"")
                                },
                            )
                        }
                    )
                )
            }
            assertEquals(HttpStatusCode.OK, uploadResp.status)
            val uploadObj = Json.parseToJsonElement(uploadResp.bodyAsText()).jsonObject
            assertEquals(maskFilename, uploadObj["name"]!!.jsonPrimitive.content)
            assertEquals("clipspace", uploadObj["subfolder"]!!.jsonPrimitive.content)

            val savedMaskFile = File(File(FolderPaths.inputDir, "clipspace"), maskFilename)
            assertTrue(savedMaskFile.isFile, "Mask PNG should be written to input/clipspace/")

            // Verify LoadImage extracts BOTH original RGB AND real alpha mask!
            val loadDef = registry["LoadImage"]!!
            val loadRes = loadDef.execute(
                NodeExecutionContext("p", "1"),
                NodeInputs(mapOf("image" to "clipspace/$maskFilename [input]")),
            )
            val loadedImg = loadRes.outputs[0] as ImageBatch
            val loadedMask = loadRes.outputs[1] as ai.quirkyui.torch.Tensor
            val imgArr = loadedImg.tensor.toFloatArray()
            val maskArr = loadedMask.toFloatArray()
            // Pixel (4, 4): masked (mask=1.0), RGB preserved from original (200/255 ≈ 0.784)
            assertEquals(1.0f, maskArr[4 * 32 + 4], 0.02f)
            assertEquals(200f / 255f, imgArr[(4 * 32 + 4) * 3], 0.02f)
            // Pixel (24, 4): unmasked (mask=0.0)
            assertEquals(0.0f, maskArr[4 * 32 + 24], 0.02f)
            loadedImg.tensor.close()
            loadedMask.close()

            // Verify LoadImageMask also works on the saved clipspace mask
            val loadMaskDef = registry["LoadImageMask"]!!
            val lmRes = loadMaskDef.execute(
                NodeExecutionContext("p", "2"),
                NodeInputs(mapOf("image" to "clipspace/$maskFilename [input]", "channel" to "alpha")),
            )
            val lmTensor = lmRes.outputs[0] as ai.quirkyui.torch.Tensor
            assertEquals(1.0f, lmTensor.toFloatArray()[4 * 32 + 4], 0.02f)
            assertEquals(0.0f, lmTensor.toFloatArray()[4 * 32 + 24], 0.02f)
            lmTensor.close()

            origFile.delete()
            savedMaskFile.delete()
        } finally {
            quirky.close()
            tmpCustomDir.deleteRecursively()
        }
    }
}
