package ai.quirkyui.models

import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.flux2.Flux2KleinModel
import ai.quirkyui.models.flux2.Qwen3KleinTextEncoder
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.pid.PidModel
import ai.quirkyui.models.qwenimage21.QwenImage21Model
import ai.quirkyui.models.qwenimage21.QwenImage21TextEncoder
import ai.quirkyui.models.qwenimage21.QwenImage21Vae
import ai.quirkyui.models.upscale.UpscaleModel
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File

class NewModelsVerificationTest {

    private val comfyModels = File(System.getProperty("user.home"), "ComfyUI/models")

    private fun assertFinite(t: Tensor, label: String) {
        val arr = t.float32().cpu().contiguous().toFloatArray()
        assertTrue(arr.isNotEmpty(), "$label should be non-empty")
        var anyNonZero = false
        for (v in arr) {
            assertTrue(v.isFinite(), "$label contains non-finite value: $v")
            if (v != 0f) anyNonZero = true
        }
        assertTrue(anyNonZero, "$label should not be all zeros")
    }

    @Test
    fun `Flux 2 Klein 9B and Qwen3-8B text encoder load and run forward pass`() {
        val ditFile = File(comfyModels, "diffusion_models/flux-2-klein-9b-fp8mixed.safetensors")
        val teFile = File(comfyModels, "text_encoders/qwen_3_8b_fp8mixed.safetensors")
        assumeTrue(ditFile.isFile && teFile.isFile, "Flux 2 Klein weights not found locally")

        val device = Device.default()
        val te = MossLoader.loadTextEncoderAuto(teFile, "flux2")
        assertTrue(te is Qwen3KleinTextEncoder, "Expected Qwen3KleinTextEncoder, got ${te::class.simpleName}")
        val cond = te.encode("a glowing crystal fox in a snowy forest")
        assertEquals(1, cond.size)
        assertEquals(12288L, cond[0].cond.size(2), "Qwen3-8B Klein cond should have 3*4096=12288 channels")
        assertTrue(cond[0].cond.size(1) >= 512L, "Klein cond should be padded to >=512 tokens")
        assertFinite(cond[0].cond, "Flux2Klein TE")
        te.releaseWeights()
        TorchRuntime.emptyCache()

        val model = MossLoader.loadDiffusionModelAuto(ditFile)
        assertTrue(model is Flux2KleinModel, "Expected Flux2KleinModel, got ${model::class.simpleName}")
        tensorScope {
            val x = Tensor.randn(longArrayOf(1, 128, 16, 16), seed = 42L, dtype = DType.FLOAT32, device = device)
            val out = model.forward(x, sigma = 0.5f, cond = cond, device = device)
            assertArrayEquals(longArrayOf(1, 128, 16, 16), out.shape)
            assertFinite(out, "Flux2Klein DiT")
        }
        model.releaseWeights()
        TorchRuntime.emptyCache()
    }

    @Test
    fun `Qwen-Image 2_1 DiT, VAE, and Qwen3-VL-8B load and run forward pass`() {
        val ditFile = File(comfyModels, "diffusion_models/qwen_image_2.1_int8_convrot.safetensors")
        val vaeFile = File(comfyModels, "vae/qwen_image_2.1_vae_bf16.safetensors")
        val teFile = File(comfyModels, "text_encoders/qwen3vl_8b_int8_convrot.safetensors")
        assumeTrue(ditFile.isFile && vaeFile.isFile && teFile.isFile, "Qwen-Image 2.1 weights not found locally")

        val device = Device.default()

        // 1. VAE encode + decode roundtrip (256x256 -> [1, 64, 16, 16] -> 256x256)
        val vae = MossLoader.loadVaeAuto(vaeFile)
        assertTrue(vae is QwenImage21Vae, "Expected QwenImage21Vae, got ${vae::class.simpleName}")
        val imgIn = untrackedScope { Tensor.full(longArrayOf(1, 256, 256, 3), 0.5, DType.FLOAT32, Device.CPU) }
        val encoded = vae.encode(ImageBatch(imgIn))
        assertArrayEquals(longArrayOf(1, 64, 16, 16), encoded.shape)
        assertFinite(encoded, "QwenImage21 VAE encode")
        val decoded = vae.decode(encoded)
        assertArrayEquals(longArrayOf(1, 256, 256, 3), decoded.tensor.shape)
        assertFinite(decoded.tensor, "QwenImage21 VAE decode")
        imgIn.close()
        encoded.close()
        decoded.tensor.close()
        vae.releaseWeights()
        TorchRuntime.emptyCache()

        // 2. Text Encoder (Qwen3-VL-8B)
        val te = MossLoader.loadTextEncoderAuto(teFile, "qwen_image21")
        assertTrue(te is QwenImage21TextEncoder, "Expected QwenImage21TextEncoder, got ${te::class.simpleName}")
        val cond = te.encode("a serene Japanese garden in autumn")
        assertEquals(4096L, cond[0].cond.size(2))
        assertFinite(cond[0].cond, "QwenImage21 TE")
        te.releaseWeights()
        TorchRuntime.emptyCache()

        // 3. DiT forward pass
        val model = MossLoader.loadDiffusionModelAuto(ditFile)
        assertTrue(model is QwenImage21Model, "Expected QwenImage21Model, got ${model::class.simpleName}")
        tensorScope {
            val x = Tensor.randn(longArrayOf(1, 64, 16, 16), seed = 42L, dtype = DType.FLOAT32, device = device)
            val out = model.forward(x, sigma = 0.5f, cond = cond, device = device)
            assertArrayEquals(longArrayOf(1, 64, 16, 16), out.shape)
            assertFinite(out, "QwenImage21 DiT")
        }
        model.releaseWeights()
        TorchRuntime.emptyCache()
    }

    @Test
    fun `PiD 1_5 Pixel Diffusion Decoder loads and runs forward pass`() {
        val pidFile = File(comfyModels, "diffusion_models/pid_1.5_qwenimage_1024_to_4096_4step_int8_convrot.safetensors")
        assumeTrue(pidFile.isFile, "PiD 1.5 weights not found locally")

        val device = Device.default()
        val model = MossLoader.loadDiffusionModelAuto(pidFile)
        assertTrue(model is PidModel, "Expected PidModel, got ${model::class.simpleName}")
        tensorScope {
            // 256x256 pixel-space image + 16-ch LQ latent (8x8 for 4x upscale from 64px latent)
            val x = Tensor.randn(longArrayOf(1, 3, 256, 256), seed = 42L, dtype = DType.FLOAT32, device = device)
            val lq = Tensor.randn(longArrayOf(1, 16, 8, 8), seed = 123L, dtype = DType.FLOAT32, device = Device.CPU)
            val dummyCtx = Tensor.zeros(1L, 1L, 2304L, dtype = DType.FLOAT32, device = Device.CPU)
            val cond = listOf(ConditioningEntry(cond = dummyCtx, metadata = mapOf("lq_latent" to lq, "degrade_sigma" to 0.0f)))
            val out = model.forward(x, sigma = 0.5f, cond = cond, device = device)
            assertArrayEquals(longArrayOf(1, 3, 256, 256), out.shape)
            assertFinite(out, "PiD 1.5 forward")
        }
        model.releaseWeights()
        TorchRuntime.emptyCache()
    }

    @Test
    fun `RCAN upscaler 2x-AnimeSharpV4_RCAN loads and upscales 2x`() {
        val rcanFile = File(comfyModels, "upscale_models/2x-AnimeSharpV4_RCAN.safetensors")
        assumeTrue(rcanFile.isFile, "2x-AnimeSharpV4_RCAN.safetensors not found locally")

        UpscaleModel.load(rcanFile).use { up ->
            assertEquals("RCAN", up.architecture)
            assertEquals(2, up.scale)
            tensorScope {
                val img = Tensor.full(longArrayOf(1, 512, 512, 3), 0.5, DType.FLOAT32, Device.CPU)
                val out = up.upscaleImage(img)
                assertArrayEquals(longArrayOf(1, 1024, 1024, 3), out.shape)
                assertFinite(out, "RCAN 2x upscale")
            }
        }
        TorchRuntime.emptyCache()
    }
}
