package ai.quirkyui.models

import ai.quirkyui.core.FolderPaths
import ai.quirkyui.core.ImageCodec
import ai.quirkyui.core.Latent
import ai.quirkyui.models.krea2.Krea2Loader
import ai.quirkyui.models.krea2.Krea2Model
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.samplers.KSamplerEngine
import ai.quirkyui.models.tokenizers.QwenBpeTokenizer
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File

class Krea2InferenceTest {

    @Test
    fun `krea2 tokenizer wraps system template and strips prefix accurately`() {
        val tok = QwenBpeTokenizer()
        val (ids, templateEnd) = tok.encodeKrea2Prompt("a red apple on a wooden table")
        assertTrue(ids.size > templateEnd + 5, "Should produce user prompt tokens after templateEnd=$templateEnd")
        assertEquals(151644, ids[0], "Must start with <|im_start|>")
        // Right before templateEnd should be <|im_start|>, "user" (872), "\n" (198)
        assertEquals(151644, ids[templateEnd - 3])
        assertEquals(872, ids[templateEnd - 2])
        assertEquals(198, ids[templateEnd - 1])
        println("[Krea2Tokenizer] total=${ids.size}, templateEnd=$templateEnd, kept=${ids.size - templateEnd}")
    }

    @Test
    fun `krea2 turbo int8-convrot generates real coherent image on GPU`() {
        val unetFile = FolderPaths.resolveFile("diffusion_models", "turbo-int8-convrot-simple.safetensors")
        val clipFile = FolderPaths.resolveFile("text_encoders", "qwen3vl_4b_int8_convrot.safetensors")
        val vaeFile = FolderPaths.resolveFile("vae", "texture_fix_vae_for_qwen_image_1_and_krea_2_bf16.safetensors")
            ?: FolderPaths.resolveFile("vae", "wan_2.1_vae_fp32.safetensors")
        if (unetFile == null || clipFile == null || vaeFile == null) {
            println("Skipping Krea 2 GPU test (missing weights: unet=$unetFile clip=$clipFile vae=$vaeFile)")
            return
        }

        val t0 = System.currentTimeMillis()
        val te = MossLoader.loadTextEncoderAuto(clipFile, "krea2")
        val prompt = "A high-quality photograph of a glowing glass terrarium with a tiny mossy forest and a bright red mushroom on a wooden desk, warm sunlight streaming through a window"
        val pos = te.encode(prompt)
        val condShape = pos.first().cond.shape
        assertEquals(3, condShape.size)
        assertEquals(12L * 2560L, condShape[2], "Krea 2 Qwen3-VL-4B 12-layer tap must flatten to 30720 features")
        val condStats = pos.first().cond.toFloatArray()
        assertTrue(condStats.all { it.isFinite() }, "Text encoder output must not contain NaN/Inf")
        println("[Krea2] Qwen3-VL-4B INT8 encoded in ${System.currentTimeMillis() - t0}ms (shape=${condShape.contentToString()})")
        (te as? ai.quirkyui.models.krea2.Qwen3VLKrea2TextEncoder)?.weights?.close()
        VramCoordinator.offloadAll()

        val t1 = System.currentTimeMillis()
        val model = MossLoader.loadDiffusionModelAuto(unetFile)
        assertTrue(model is Krea2Model, "Auto-loader must detect Krea2Model")
        val kreaModel = model as Krea2Model

        // 768x768 -> 96x96 latent (16ch Wan2.1)
        val latentIn = Latent(Tensor.zeros(1, 16, 96, 96, dtype = DType.FLOAT32, device = Device.CPU))
        val sampled = KSamplerEngine.sample(
            model = kreaModel,
            latentInput = latentIn,
            positive = pos,
            negative = pos,
            seed = 42L,
            steps = 8,
            cfg = 1.0f,
            samplerName = "er_sde",
            scheduler = "simple",
            onStep = { s, tot, _ -> println("[Krea2 Turbo INT8] step $s/$tot") },
        )
        kreaModel.weights.close()
        VramCoordinator.offloadAll()
        println("[Krea2] 28-layer SingleStreamDiT INT8-ConvRot sampled 8 steps in ${System.currentTimeMillis() - t1}ms")

        val vae = MossLoader.loadVaeAuto(vaeFile)
        val images = vae.decode(sampled.samples)
        val buffered = ImageCodec.tensorToBufferedImages(images).first()
        val outFile = File("output/test_krea2_turbo_int8.png")
        ImageCodec.savePngWithMetadata(buffered, outFile)

        val stats = images.tensor.toFloatArray()
        assertTrue(stats.all { it.isFinite() }, "Krea 2 output must not contain NaN/Inf")
        val mean = stats.average()
        val variance = stats.map { (it - mean) * (it - mean) }.average()
        println("[Krea2] Generated ${buffered.width}x${buffered.height} in ${System.currentTimeMillis() - t0}ms -> ${outFile.absolutePath} (mean=$mean, var=$variance)")
        assertTrue(variance > 0.005, "Krea 2 image should have real visual contrast (var=$variance)")

        VramCoordinator.offloadAll()
    }
}
