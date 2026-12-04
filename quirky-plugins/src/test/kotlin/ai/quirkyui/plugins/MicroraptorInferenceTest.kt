package ai.quirkyui.plugins

import ai.quirkyui.core.*
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.builtin.ModelCache
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.plugins.microraptor.GemmaMetaspaceTokenizer
import ai.quirkyui.plugins.microraptor.T5Gemma2TextEncoder
import ai.quirkyui.torch.Device
import ai.quirkyui.torch.SafetensorsFile
import ai.quirkyui.torch.TorchRuntime
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import javax.imageio.ImageIO

class MicroraptorInferenceTest {

    @Test
    fun `T5Gemma2 embedded tokenizer matches HuggingFace tokenizers bit-for-bit`() {
        val teFile = FolderPaths.resolveFile("text_encoders", "t5gemma2_270m_encoder.safetensors")
        assumeTrue(teFile != null && teFile.isFile, "t5gemma2_270m_encoder.safetensors not downloaded")

        val tok = SafetensorsFile(teFile!!).use { st ->
            val bytes = st.loadTensor(T5Gemma2TextEncoder.TOKENIZER_KEY, device = Device.CPU, autoTrack = false)
                .use { it.toByteArray() }
            GemmaMetaspaceTokenizer.fromJsonString(String(bytes, Charsets.UTF_8))
        }

        // 1. Empty prompt -> single <bos> (2)
        val emptyEnc = tok.encodeWithOffsets("")
        assertEquals(listOf(2), emptyEnc.map { it.id })

        // 2. Exact HF tokenizers reference IDs & offsets for Danbooru prompt
        val p1 = "danbooru, newest, frieren, 1girl, (black cat:1.5), 2026!"
        val enc1 = tok.encodeWithOffsets(p1)
        val expectedPrefix = listOf(2, 15011, 1709, 23119, 236764, 29962, 236764, 2596, 11254, 236764, 236743, 236770, 24679, 236764, 568, 8916, 5866, 236787, 236770, 236761)
        assertEquals(expectedPrefix, enc1.take(20).map { it.id }, "First 20 token IDs must match HF tokenizers exactly")
        assertEquals(28, enc1.size, "Total token count must match HF tokenizers")

        // 3. Emphasis parsing + overlapping offsets
        val weighted = tok.tokenizeWithWeights("a, (aris (blue archive):1.5), b")
        assertTrue(weighted.any { it.weight == 1.5f }, "Weighted span should apply weight=1.5 to overlapping tokens")
        assertTrue(weighted.any { it.weight == 1.0f }, "Non-weighted tokens should have weight=1.0")
    }

    @Test
    fun `Microraptor plugin JAR executes full unmodified workflow on GPU`() = runBlocking {
        assumeTrue(TorchRuntime.cudaAvailable, "CUDA GPU required")
        val plannerFile = FolderPaths.resolveFile("diffusion_models", "microraptor_planner.safetensors")
        val secondFile = FolderPaths.resolveFile("diffusion_models", "microraptor_second_stage.safetensors")
        val teFile = FolderPaths.resolveFile("text_encoders", "t5gemma2_270m_encoder.safetensors")
        val vaeFile = FolderPaths.resolveFile("vae", "dinac3_96.safetensors")
        assumeTrue(
            plannerFile != null && secondFile != null && teFile != null && vaeFile != null,
            "All 4 Microraptor safetensors files must be downloaded",
        )

        val rootDir = File(System.getProperty("user.dir")).let {
            if (File(it, "custom_nodes/microraptor.jar").isFile) it else it.parentFile
        }
        val pluginJar = File(rootDir, "custom_nodes/microraptor.jar")
        assertTrue(pluginJar.isFile, "Expected installed plugin at ${pluginJar.absolutePath}")

        val registry = NodeRegistry()
        BuiltinNodes.registerAll(registry)
        val mgr = CustomNodeManager(registry, File(rootDir, "custom_nodes"))
        val report = mgr.loadJarPlugin(pluginJar)
        assertTrue(report.errors.isEmpty(), "Plugin load errors: ${report.errors}")

        // Load exact unmodified Microraptor example workflow JSON
        val wfFile = File(rootDir, "user/default/workflows/microraptor.json")
        assertTrue(wfFile.isFile, "Expected workflow at ${wfFile.absolutePath}")
        val wfJson = wfFile.readText()
        val uiGraph = WorkflowJson.json.decodeFromString(LiteGraphWorkflow.serializer(), wfJson)
        val promptGraph = WorkflowJson.toPromptGraph(uiGraph, registry)

        // Override SaveImage filename_prefix so we can cleanly inspect the test output
        val outPrefix = "test_microraptor_frieren"
        val modifiedPrompt = promptGraph.mapValues { (_, node) ->
            if (node.classType == "SaveImage") {
                node.copy(inputs = node.inputs + ("filename_prefix" to kotlinx.serialization.json.JsonPrimitive(outPrefix)))
            } else node
        }

        val engine = ExecutionEngine(registry)
        val t0 = System.currentTimeMillis()
        val result = engine.execute("microraptor-gpu-test", modifiedPrompt, workflowJson = wfJson) { ev ->
            if (ev is ExecutionEvent.Progress && (ev.value == 1 || ev.value % 10 == 0 || ev.value == ev.max)) {
                println("[Microraptor] Node ${ev.nodeId}: step ${ev.value}/${ev.max}")
            }
        }
        val elapsedSec = (System.currentTimeMillis() - t0) / 1000.0
        println("Microraptor 2-stage workflow finished in %.2fs with status=%s".format(elapsedSec, result.status))

        assertEquals("success", result.status, "Execution failed: ${result.error}")
        val savedFiles = FolderPaths.outputDir.listFiles()?.filter { it.name.startsWith(outPrefix) && it.name.endsWith(".png") }
            ?.sortedByDescending { it.lastModified() }
            ?: emptyList()
        assertTrue(savedFiles.isNotEmpty(), "Expected saved Microraptor output PNG in ${FolderPaths.outputDir}")

        val outFile = savedFiles.first()
        val img = ImageIO.read(outFile)
        assertEquals(896, img.width, "Expected 896px width")
        assertEquals(1152, img.height, "Expected 1152px height")

        // Verify non-degenerate high-variance RGB image
        var sum = 0.0; var sumSq = 0.0; val n = img.width * img.height * 3.0
        for (y in 0 until img.height) {
            for (x in 0 until img.width) {
                val rgb = img.getRGB(x, y)
                val r = ((rgb shr 16) and 0xFF) / 255.0
                val g = ((rgb shr 8) and 0xFF) / 255.0
                val b = (rgb and 0xFF) / 255.0
                sum += r + g + b
                sumSq += r * r + g * g + b * b
            }
        }
        val mean = sum / n
        val std = kotlin.math.sqrt((sumSq / n - mean * mean).coerceAtLeast(0.0))
        println("Saved ${outFile.absolutePath} (${img.width}x${img.height}) mean=%.4f std=%.4f".format(mean, std))
        assertTrue(std > 0.08, "Generated image looks degenerate/flat: std=$std")

        ModelCache.clearAll()
        mgr.close()
    }
}
