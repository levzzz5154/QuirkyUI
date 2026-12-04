package ai.quirkyui.models

import ai.quirkyui.core.ImageCodec
import ai.quirkyui.core.Latent
import ai.quirkyui.models.anima.AnimaLoader
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.samplers.KSamplerEngine
import ai.quirkyui.models.sdxl.SdxlLoader
import ai.quirkyui.models.tokenizers.ClipBpeTokenizer
import ai.quirkyui.models.tokenizers.Qwen35Tokenizer
import ai.quirkyui.models.tokenizers.QwenBpeTokenizer
import ai.quirkyui.models.tokenizers.T5UnigramTokenizer
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File

class ModelsEndToEndTest {

    @Test
    fun `test pure Kotlin CLIP, Qwen3, Qwen3_5, and T5 tokenizers`() {
        val clip = ClipBpeTokenizer()
        val clipChunks = clip.tokenizeWithWeights("masterpiece, (best quality:1.2), 1girl, sunset sky")
        assertEquals(1, clipChunks.size)
        assertEquals(77, clipChunks[0].first.size)
        assertEquals(49406, clipChunks[0].first[0])
        assertTrue(clipChunks[0].second.any { it > 1.15f })

        val qwen = QwenBpeTokenizer()
        val qIds = qwen.encodePrompt("cute anime girl under a starry sky")
        assertTrue(qIds.size >= 5)

        val qwen35 = Qwen35Tokenizer()
        val q35Ids = qwen35.encodeMossPrompt("a glowing neon street at night")
        assertEquals(248045, q35Ids.first(), "MOSS prompt must start with <|im_start|>=248045")
        assertTrue(248068 in q35Ids, "MOSS prompt must contain <think>=248068")

        val t5 = T5UnigramTokenizer()
        val (t5Ids, t5W) = t5.tokenizeWithWeights("cute anime girl, (masterpiece:1.2)")
        assertEquals(1, t5Ids.last(), "T5 sequence must end with EOS=1")
        assertTrue(t5W.any { it > 1.15f })
        println("Tokenizers OK: CLIP=${clipChunks[0].first.take(8)}, Qwen3=${qIds.size}, Qwen3.5=${q35Ids.toList()}, T5=${t5Ids.toList()}")
    }

    @Test
    fun `test real SDXL v-pred 1024x1024 end-to-end GPU image generation`() {
        val ckptFile = File(System.getProperty("user.home"), "ComfyUI/models/checkpoints/rouwei_080_vpred_fp16.safetensors")
        if (!ckptFile.isFile || !TorchRuntime.cudaAvailable) return

        val t0 = System.currentTimeMillis()
        val ckpt = SdxlLoader.loadCheckpoint(ckptFile)
        val pos = ckpt.clip.encode("masterpiece, best quality, anime girl with silver hair standing in a flower meadow, blue sky, soft sunlight")
        val neg = ckpt.clip.encode("lowres, bad anatomy, blurry, worst quality")

        val latentIn = Latent(Tensor.zeros(1, 4, 128, 128, dtype = DType.FLOAT32, device = Device.CPU))
        val sampled = KSamplerEngine.sample(
            model = ckpt.model,
            latentInput = latentIn,
            positive = pos,
            negative = neg,
            seed = 12345L,
            steps = 20,
            cfg = 5.5f,
            samplerName = "euler",
            scheduler = "normal",
            onStep = { s, tot, _ -> if (s % 5 == 0 || s == tot) println("[SDXL 1024] step $s/$tot") },
        )
        val images = ckpt.vae.decode(sampled.samples)
        val buffered = ImageCodec.tensorToBufferedImages(images).first()
        val outFile = File("output/test_sdxl_vpred_1024.png")
        ImageCodec.savePngWithMetadata(buffered, outFile)

        val stats = images.tensor.toFloatArray()
        assertTrue(stats.all { it.isFinite() }, "SDXL output must not contain NaN/Inf")
        val mean = stats.average()
        val variance = stats.map { (it - mean) * (it - mean) }.average()
        println("SDXL v-pred 1024x1024 in ${System.currentTimeMillis() - t0}ms -> ${outFile.absolutePath} (mean=$mean, var=$variance)")
        assertTrue(variance > 0.005, "SDXL generated image should have real visual contrast (var=$variance)")

        (ckpt.model as? ai.quirkyui.models.sdxl.SdxlUnet)?.weights?.close()
        (ckpt.clip as? ai.quirkyui.models.sdxl.SdxlClipEncoder)?.let { it.clipLWeights.close(); it.clipGWeights.close() }
        (ckpt.vae as? ai.quirkyui.models.sdxl.SdxlVae)?.weights?.close()
        VramCoordinator.offloadAll()
    }

    @Test
    fun `test real Anima INT8-ConvRot W8A8 end-to-end GPU image generation`() {
        val animaInt8File = File(System.getProperty("user.home"), "ComfyUI/models/diffusion_models/anima-int8-convrot.safetensors")
        val qwenFile = File(System.getProperty("user.home"), "ComfyUI/models/text_encoders/qwen_3_06b_base.safetensors")
        val vaeFile = File(System.getProperty("user.home"), "ComfyUI/models/vae/wan_2.1_vae.safetensors")
        if (!animaInt8File.isFile || !qwenFile.isFile || !vaeFile.isFile || !TorchRuntime.cudaAvailable) return

        val t0 = System.currentTimeMillis()
        val te = AnimaLoader.loadQwen3TextEncoder(qwenFile)
        val pos = te.encode("masterpiece, best quality, anime girl with fox ears sitting beside a warm campfire under a starry night sky")
        val neg = te.encode("worst quality, lowres, blurry, ugly")
        VramCoordinator.offloadAll()

        val anima = AnimaLoader.loadDiffusionModel(animaInt8File)
        val latentIn = Latent(Tensor.zeros(1, 16, 1, 96, 96, dtype = DType.FLOAT32, device = Device.CPU)) // 768x768
        val sampled = KSamplerEngine.sample(
            model = anima,
            latentInput = latentIn,
            positive = pos,
            negative = neg,
            seed = 424242L,
            steps = 12,
            cfg = 4.0f,
            samplerName = "euler",
            scheduler = "simple",
            onStep = { s, tot, _ -> if (s % 4 == 0 || s == tot) println("[Anima INT8] step $s/$tot") },
        )
        VramCoordinator.offloadAll()

        val vae = MossLoader.loadVaeAuto(vaeFile)
        val images = vae.decode(sampled.samples)
        val buffered = ImageCodec.tensorToBufferedImages(images).first()
        val outFile = File("output/test_anima_int8_convrot.png")
        ImageCodec.savePngWithMetadata(buffered, outFile)

        val stats = images.tensor.toFloatArray()
        assertTrue(stats.all { it.isFinite() }, "Anima INT8 output must not contain NaN/Inf")
        val mean = stats.average()
        val variance = stats.map { (it - mean) * (it - mean) }.average()
        println("Anima INT8-ConvRot generated ${buffered.width}x${buffered.height} in ${System.currentTimeMillis() - t0}ms -> ${outFile.absolutePath} (mean=$mean, var=$variance)")
        assertTrue(variance > 0.005, "Anima INT8 image should have real visual contrast (var=$variance)")

        te.weights.close()
        anima.weights.close()
        (vae as? ai.quirkyui.models.anima.Wan21Vae)?.weights?.close()
        VramCoordinator.offloadAll()
    }

    @Test
    fun `test Anima 1024x1024 INT8-ConvRot + Comfy Kitchen Attention speed and quality`() {
        val animaInt8File = File(System.getProperty("user.home"), "ComfyUI/models/diffusion_models/anima-int8-convrot.safetensors")
        val qwenFile = File(System.getProperty("user.home"), "ComfyUI/models/text_encoders/qwen_3_06b_base.safetensors")
        val vaeFile = File(System.getProperty("user.home"), "ComfyUI/models/vae/wan_2.1_vae.safetensors")
        if (!animaInt8File.isFile || !qwenFile.isFile || !vaeFile.isFile || !TorchRuntime.cudaAvailable) return

        val te = AnimaLoader.loadQwen3TextEncoder(qwenFile)
        val pos = te.encode("masterpiece, best quality, anime girl with fox ears sitting beside a crackling campfire under a starry milky way night sky, warm rim lighting")
        val neg = te.encode("worst quality, lowres, blurry, ugly, deformed")
        VramCoordinator.offloadAll()

        val animaBase = AnimaLoader.loadDiffusionModel(animaInt8File)
        val anima = animaBase.withAttentionBackend(AttentionBackend.COMFY_KITCHEN_INT8)
        val latentIn = Latent(Tensor.zeros(1, 16, 1, 128, 128, dtype = DType.FLOAT32, device = Device.CPU)) // 1024x1024

        // Warmup 1 step so CUDA caches / CUTLASS plans are hot (like 2nd run in UI)
        KSamplerEngine.sample(
            model = anima, latentInput = latentIn, positive = pos, negative = neg,
            seed = 424242L, steps = 2, cfg = 4.0f, samplerName = "euler", scheduler = "simple",
        )
        TorchRuntime.synchronize()

        var step1EndNs = 0L
        val tStartNs = System.nanoTime()
        val sampled = KSamplerEngine.sample(
            model = anima,
            latentInput = latentIn,
            positive = pos,
            negative = neg,
            seed = 424242L,
            steps = 20,
            cfg = 4.0f,
            samplerName = "euler",
            scheduler = "simple",
            onStep = { s, tot, _ ->
                if (s == 1) {
                    TorchRuntime.synchronize()
                    step1EndNs = System.nanoTime()
                }
                if (s % 5 == 0 || s == tot) println("[Anima 1024x1024] step $s/$tot")
            },
        )
        TorchRuntime.synchronize()
        val tEndNs = System.nanoTime()
        val totalSec = (tEndNs - tStartNs) / 1e9
        val steadySec = (tEndNs - step1EndNs) / 1e9
        println("Anima 1024x1024 INT8 + ComfyKitchenAttn (20 steps, Euler, CFG=4):")
        println("  Total:  %.2f s (%.2f it/s, %.1f ms/step)".format(totalSec, 20.0 / totalSec, totalSec * 1000.0 / 20.0))
        println("  Steady: %.2f s for 19 steps (%.2f it/s, %.1f ms/step)".format(steadySec, 19.0 / steadySec, steadySec * 1000.0 / 19.0))

        VramCoordinator.offloadAll()
        val vae = MossLoader.loadVaeAuto(vaeFile)
        val images = vae.decode(sampled.samples)
        val buffered = ImageCodec.tensorToBufferedImages(images).first()
        val outFile = File("output/test_anima_1024_fast.png")
        ImageCodec.savePngWithMetadata(buffered, outFile)

        val stats = images.tensor.toFloatArray()
        assertTrue(stats.all { it.isFinite() }, "Anima 1024x1024 output must not contain NaN/Inf")
        val mean = stats.average()
        val variance = stats.map { (it - mean) * (it - mean) }.average()
        println("Saved ${buffered.width}x${buffered.height} -> ${outFile.absolutePath} (mean=$mean, var=$variance)")
        assertTrue(variance > 0.005)

        te.weights.close()
        animaBase.weights.close()
        (vae as? ai.quirkyui.models.anima.Wan21Vae)?.weights?.close()
        VramCoordinator.offloadAll()
    }

    @Test
    fun `test real MOSS-Image INT8-ConvRot + Qwen3_5-9B + Flux2 VAE with aimdo VBAR offloading`() {
        val mossFile = File(System.getProperty("user.home"), "ComfyUI/models/diffusion_models/moss_image_sft_int8_convrot.safetensors")
        val qwen35File = File(System.getProperty("user.home"), "ComfyUI/models/text_encoders/qwen3.5_9b_int8_convrot.safetensors")
        val flux2VaeFile = File(System.getProperty("user.home"), "ComfyUI/models/vae/flux2-vae.safetensors")
        if (!mossFile.isFile || !qwen35File.isFile || !flux2VaeFile.isFile || !TorchRuntime.cudaAvailable) return

        val t0 = System.currentTimeMillis()
        val te = MossLoader.loadQwen35TextEncoder(qwen35File)
        val pos = te.encode("A cinematic photograph of a cozy rain-soaked Tokyo alleyway at night, glowing neon signs reflecting in wet puddles, warm ramen lantern light")
        val neg = te.encode("")
        te.weights.close()
        VramCoordinator.offloadAll()
        println("[MOSS] Qwen3.5-9B INT8 encoded in ${System.currentTimeMillis() - t0}ms (pos shape=${pos.first().cond.shape.contentToString()})")

        val t1 = System.currentTimeMillis()
        val moss = MossLoader.loadMossImage(mossFile)
        val latentIn = Latent(Tensor.zeros(1, 128, 48, 48, dtype = DType.FLOAT32, device = Device.CPU)) // 768x768
        val sampled = KSamplerEngine.sample(
            model = moss,
            latentInput = latentIn,
            positive = pos,
            negative = neg,
            seed = 777777L,
            steps = 12,
            cfg = 4.0f,
            samplerName = "euler",
            scheduler = "simple",
            onStep = { s, tot, _ -> println("[MOSS INT8] step $s/$tot") },
        )
        moss.weights.close()
        VramCoordinator.offloadAll()
        println("[MOSS] 42-layer INT8-ConvRot sampled 12 steps in ${System.currentTimeMillis() - t1}ms")

        val vae = MossLoader.loadVaeAuto(flux2VaeFile)
        val images = vae.decode(sampled.samples)
        val buffered = ImageCodec.tensorToBufferedImages(images).first()
        val outFile = File("output/test_moss_image_int8.png")
        ImageCodec.savePngWithMetadata(buffered, outFile)

        val stats = images.tensor.toFloatArray()
        assertTrue(stats.all { it.isFinite() }, "MOSS-Image output must not contain NaN/Inf")
        val mean = stats.average()
        val variance = stats.map { (it - mean) * (it - mean) }.average()
        println("MOSS-Image INT8-ConvRot generated ${buffered.width}x${buffered.height} in ${System.currentTimeMillis() - t0}ms -> ${outFile.absolutePath} (mean=$mean, var=$variance)")
        assertTrue(variance > 0.005, "MOSS-Image should have real visual contrast (var=$variance)")

        VramCoordinator.offloadAll()
    }

    @Test
    fun `test MOSS-Image 1024x1024 INT8-ConvRot speed and quality`() {
        val mossFile = File(System.getProperty("user.home"), "ComfyUI/models/diffusion_models/moss_image_sft_int8_convrot.safetensors")
        val qwen35File = File(System.getProperty("user.home"), "ComfyUI/models/text_encoders/qwen3.5_9b_int8_convrot.safetensors")
        val flux2VaeFile = File(System.getProperty("user.home"), "ComfyUI/models/vae/flux2-vae.safetensors")
        if (!mossFile.isFile || !qwen35File.isFile || !flux2VaeFile.isFile || !TorchRuntime.cudaAvailable) return

        val te = MossLoader.loadQwen35TextEncoder(qwen35File)
        val pos = te.encode("A cinematic photograph of a cozy rain-soaked Tokyo alleyway at night, glowing neon signs reflecting in wet puddles, warm ramen lantern light")
        val neg = te.encode("")
        te.weights.close()
        VramCoordinator.offloadAll()

        val moss = MossLoader.loadMossImage(mossFile)
        assertEquals(AttentionBackend.COMFY_KITCHEN_INT8, moss.weights.preferredAttentionBackend, "Should auto-detect comfy_kitchen_int8 from checkpoint metadata")
        val latentIn = Latent(Tensor.zeros(1, 128, 64, 64, dtype = DType.FLOAT32, device = Device.CPU)) // 1024x1024

        // Warmup 2 steps
        KSamplerEngine.sample(
            model = moss, latentInput = latentIn, positive = pos, negative = neg,
            seed = 777777L, steps = 2, cfg = 4.0f, samplerName = "euler", scheduler = "simple",
        )
        TorchRuntime.synchronize()

        var step1EndNs = 0L
        val tStartNs = System.nanoTime()
        val sampled = KSamplerEngine.sample(
            model = moss,
            latentInput = latentIn,
            positive = pos,
            negative = neg,
            seed = 777777L,
            steps = 20,
            cfg = 4.0f,
            samplerName = "euler",
            scheduler = "simple",
            onStep = { s, tot, _ ->
                if (s == 1) {
                    TorchRuntime.synchronize()
                    step1EndNs = System.nanoTime()
                }
                if (s % 5 == 0 || s == tot) println("[MOSS 1024x1024] step $s/$tot")
            },
        )
        TorchRuntime.synchronize()
        val tEndNs = System.nanoTime()
        val totalSec = (tEndNs - tStartNs) / 1e9
        val steadySec = (tEndNs - step1EndNs) / 1e9
        println("MOSS-Image 1024x1024 INT8 + Auto ComfyKitchenAttn (20 steps, Euler, CFG=4):")
        println("  Total:  %.2f s (%.2f it/s, %.1f ms/step)".format(totalSec, 20.0 / totalSec, totalSec * 1000.0 / 20.0))
        println("  Steady: %.2f s for 19 steps (%.2f it/s, %.1f ms/step)".format(steadySec, 19.0 / steadySec, steadySec * 1000.0 / 19.0))

        moss.weights.close()
        VramCoordinator.offloadAll()
        val vae = MossLoader.loadVaeAuto(flux2VaeFile)
        val images = vae.decode(sampled.samples)
        val buffered = ImageCodec.tensorToBufferedImages(images).first()
        val outFile = File("output/test_moss_1024_fast.png")
        ImageCodec.savePngWithMetadata(buffered, outFile)

        val stats = images.tensor.toFloatArray()
        assertTrue(stats.all { it.isFinite() }, "MOSS-Image 1024x1024 output must not contain NaN/Inf")
        val mean = stats.average()
        val variance = stats.map { (it - mean) * (it - mean) }.average()
        println("Saved ${buffered.width}x${buffered.height} -> ${outFile.absolutePath} (mean=$mean, var=$variance)")
        assertTrue(variance > 0.005)

        VramCoordinator.offloadAll()
    }
}
