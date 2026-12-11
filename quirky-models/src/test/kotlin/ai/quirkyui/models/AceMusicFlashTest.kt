package ai.quirkyui.models

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.Latent
import ai.quirkyui.models.acemusic.AceMusicFlashDecoder
import ai.quirkyui.models.acemusic.AceMusicFlashModel
import ai.quirkyui.models.acemusic.AceMusicFlashTextEncoder
import ai.quirkyui.models.samplers.*
import ai.quirkyui.models.sdxl.SdxlLoader
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt

class AceMusicFlashTest {

    @Test
    fun `test ab3 midpoint start and nonuniform steps matches ComfyUI reference`() {
        val times = mutableListOf<Float>()
        val dummyModel = object : DiffusionModel {
            override val name = "DummyAB3"
            override val latentFormat = LatentFormat.AceMusicFlash
            override val modelSampling = ModelSamplingDiscreteFlow(shift = 1.0f, multiplier = 1.0f)
            override val computeDtype = DType.FLOAT32
            override fun prepareForInference(device: Device) {}
            override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = x
            override fun withSampling(newSampling: ModelSampling) = this
        }

        val sigmas = floatArrayOf(1.0f, 0.75f, 0.3f, 0.0f)
        val initial = Tensor.ones(1L, 1L, 1L, dtype = DType.FLOAT32, device = Device.CPU)
        val ctx = SamplerRunContext(
            model = dummyModel,
            x = initial,
            sigmas = sigmas,
            seed = 0L,
            device = Device.CPU,
            checkCancelled = {},
            predictFn = { curX, sigma, _, _ ->
                times.add(sigma)
                curX - (sigma.toDouble() * sigma.toDouble())
            },
            emitStepFn = { _, _, _ -> },
        )

        val out = SamplerRegistry.get("ab3").sample(ctx)
        try {
            assertEquals(listOf(1.0f, 0.875f, 0.75f, 0.3f), times)
            assertEquals(0.5f, out.itemFloat(), 1e-5f)
        } finally {
            initial.close()
            out.close()
        }
    }

    @Test
    fun `test ab3 duplicate sigmas with 3D audio latent`() {
        val dummyModel = object : DiffusionModel {
            override val name = "DummyAB3Audio"
            override val latentFormat = LatentFormat.AceMusicFlash
            override val modelSampling = ModelSamplingDiscreteFlow(shift = 1.0f, multiplier = 1.0f)
            override val computeDtype = DType.FLOAT32
            override fun prepareForInference(device: Device) {}
            override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = x
            override fun withSampling(newSampling: ModelSampling) = this
        }

        val sigmas = floatArrayOf(12.0f, 6.5f, 6.5f, 1.2f, 0.0f)
        val initial = Tensor.zeros(2L, 128L, 16L, dtype = DType.FLOAT32, device = Device.CPU)
        val ctx = SamplerRunContext(
            model = dummyModel,
            x = initial,
            sigmas = sigmas,
            seed = 0L,
            device = Device.CPU,
            checkCancelled = {},
            predictFn = { curX, sigma, _, _ ->
                curX - (sigma.toDouble() * 0.25)
            },
            emitStepFn = { _, _, _ -> },
        )

        val out = SamplerRegistry.get("ab3").sample(ctx)
        try {
            val arr = out.toFloatArray()
            for (v in arr) {
                assertEquals(-3.0f, v, 1e-4f)
            }
        } finally {
            initial.close()
            out.close()
        }
    }

    @Test
    fun `test deltanetDecodeStep matches chunkGatedDeltaRuleWithState numerically`() {
        val dev = Device.default()
        val numKeyHeads = 4
        val numValHeads = 4
        val headDim = 16
        val keyDim = numKeyHeads * headDim
        val valDim = numValHeads * headDim
        val convDim = keyDim * 2 + valDim
        val totalLen = 12
        val prefillLen = 7

        tensorScope {
            val projAll = Tensor.randn(longArrayOf(1L, totalLen.toLong(), convDim.toLong()), seed = 101L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val zAll = Tensor.randn(longArrayOf(1L, totalLen.toLong(), valDim.toLong()), seed = 102L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val aAll = Tensor.randn(longArrayOf(1L, totalLen.toLong(), numValHeads.toLong()), seed = 103L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val bAll = Tensor.randn(longArrayOf(1L, totalLen.toLong(), numValHeads.toLong()), seed = 104L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val convW = (Tensor.randn(longArrayOf(convDim.toLong(), 1L, 4L), seed = 105L, dtype = DType.FLOAT32, device = Device.CPU) * 0.25).to(dev)
            val aLog = Tensor.randn(longArrayOf(numValHeads.toLong()), seed = 106L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val dtBias = Tensor.randn(longArrayOf(numValHeads.toLong()), seed = 107L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val normW = Tensor.ones(headDim.toLong(), dtype = DType.FLOAT32, device = dev)

            // Reference: full parallel 12-token chunked pass
            val convFull = projAll.transpose(1, 2).conv1d(convW, padding = 3, groups = convDim).slice(2, 0L, totalLen.toLong()).silu().transpose(1, 2)
            val qFull = convFull.slice(-1, 0L, keyDim.toLong()).reshape(1L, totalLen.toLong(), numKeyHeads.toLong(), headDim.toLong())
            val kFull = convFull.slice(-1, keyDim.toLong(), (keyDim * 2).toLong()).reshape(1L, totalLen.toLong(), numKeyHeads.toLong(), headDim.toLong())
            val vFull = convFull.slice(-1, (keyDim * 2).toLong(), convDim.toLong()).reshape(1L, totalLen.toLong(), numValHeads.toLong(), headDim.toLong())
            val gFull = (-aLog.exp()) * (aAll + dtBias).softplus()
            val betaFull = bAll.sigmoid()
            val (coreFull, stateFull) = Tensor.chunkGatedDeltaRuleWithState(qFull, kFull, vFull, gFull, betaFull, null, chunkSize = 8)
            val refNormed = (coreFull.reshape(-1L, headDim.toLong()).rmsNorm(normW, 1e-6) * zAll.reshape(-1L, headDim.toLong()).silu())
                .reshape(1L, totalLen.toLong(), valDim.toLong())

            // Incremental: prefill 7 tokens + 5 single-token decode steps
            val projPre = projAll.slice(1, 0L, prefillLen.toLong())
            val mixedPreT = projPre.transpose(1, 2)
            val convState = mixedPreT.slice(2, (prefillLen - 3).toLong(), prefillLen.toLong()).clone()
            val convPre = mixedPreT.conv1d(convW, padding = 3, groups = convDim).slice(2, 0L, prefillLen.toLong()).silu().transpose(1, 2)
            val qPre = convPre.slice(-1, 0L, keyDim.toLong()).reshape(1L, prefillLen.toLong(), numKeyHeads.toLong(), headDim.toLong())
            val kPre = convPre.slice(-1, keyDim.toLong(), (keyDim * 2).toLong()).reshape(1L, prefillLen.toLong(), numKeyHeads.toLong(), headDim.toLong())
            val vPre = convPre.slice(-1, (keyDim * 2).toLong(), convDim.toLong()).reshape(1L, prefillLen.toLong(), numValHeads.toLong(), headDim.toLong())
            val gPre = (-aLog.exp()) * (aAll.slice(1, 0L, prefillLen.toLong()) + dtBias).softplus()
            val betaPre = bAll.slice(1, 0L, prefillLen.toLong()).sigmoid()
            val (_, recState) = Tensor.chunkGatedDeltaRuleWithState(qPre, kPre, vPre, gPre, betaPre, null, chunkSize = 8)

            val decodeOuts = mutableListOf<Tensor>()
            for (t in prefillLen until totalLen) {
                val stepOut = Tensor.deltanetDecodeStep(
                    qkvProj = projAll.slice(1, t.toLong(), t + 1L),
                    z = zAll.slice(1, t.toLong(), t + 1L),
                    a = aAll.slice(1, t.toLong(), t + 1L),
                    b = bAll.slice(1, t.toLong(), t + 1L),
                    convWeight = convW,
                    aLog = aLog,
                    dtBias = dtBias,
                    normWeight = normW,
                    convState = convState,
                    recurrentState = recState,
                    numKeyHeads = numKeyHeads,
                    numValueHeads = numValHeads,
                    keyHeadDim = headDim,
                    valueHeadDim = headDim,
                    eps = 1e-6,
                )
                decodeOuts.add(stepOut)
            }
            val incTail = Tensor.cat(decodeOuts, dim = 1).cpu().toFloatArray()
            val refTail = refNormed.slice(1, prefillLen.toLong(), totalLen.toLong()).cpu().toFloatArray()
            var maxDiff = 0f
            for (i in refTail.indices) {
                val d = abs(refTail[i] - incTail[i])
                if (d > maxDiff) maxDiff = d
            }
            assertTrue(maxDiff < 1e-4f, "deltanetDecodeStep output maxDiff=$maxDiff exceeded 1e-4")

            val refS = stateFull.cpu().toFloatArray()
            val incS = recState.cpu().toFloatArray()
            var maxStateDiff = 0f
            for (i in refS.indices) {
                val d = abs(refS[i] - incS[i])
                if (d > maxStateDiff) maxStateDiff = d
            }
            assertTrue(maxStateDiff < 1e-4f, "deltanetDecodeStep state maxDiff=$maxStateDiff exceeded 1e-4")
        }
    }

    @Test
    fun `test istftRealImag produces valid stereo length audio`() {
        val dev = Device.default()
        tensorScope {
            val frames = 2
            val real = Tensor.randn(longArrayOf(1L, (frames * 4).toLong(), 2048L), seed = 7L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val imag = Tensor.randn(longArrayOf(1L, (frames * 4).toLong(), 2048L), seed = 8L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
            val wav = Tensor.istftRealImag(real, imag, nFft = 4096, hopLength = 480, length = frames * 1920 + 240, padLastFreqBin = true)
                .slice(1, 0L, frames * 1920L)
            assertArrayEquals(longArrayOf(1L, (frames * 1920).toLong()), wav.shape)
            val arr = wav.cpu().toFloatArray()
            var sumSq = 0.0
            for (v in arr) {
                assertTrue(v.isFinite(), "Non-finite sample in istft output")
                sumSq += v * v
            }
            assertTrue(sqrt(sumSq / arr.size) > 1e-5, "Expected non-silent istft output")
        }
    }

    @Test
    fun `test end-to-end ACE Music v1 Flash checkpoint inference when downloaded`() {
        val ckptFile = File(System.getProperty("user.home"), "ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors")
        if (!ckptFile.isFile || ckptFile.length() < 6_900_000_000L) {
            println("Skipping E2E test: checkpoint not fully downloaded yet (${ckptFile.length()} bytes)")
            return
        }

        val loaded = SdxlLoader.loadCheckpoint(ckptFile)
        try {
            val model = assertInstanceOf(AceMusicFlashModel::class.java, loaded.model)
            val clip = assertInstanceOf(AceMusicFlashTextEncoder::class.java, loaded.clip)
            val vae = assertInstanceOf(AceMusicFlashDecoder::class.java, loaded.vae)

            val caption = "Upbeat acoustic guitar and warm electric piano lo-fi instrumental, 110 BPM, C major, cozy sunny afternoon vibe."
            val lyrics = ""
            val duration = 6.0
            val seed = 42L

            val (abc, plan) = clip.generateAbc(
                caption = caption,
                lyrics = lyrics,
                duration = duration,
                seed = seed,
                maxAbcTokens = 512,
            )
            println("Generated YAML plan:\n$plan")
            println("Generated ABC score (first 300 chars):\n${abc.take(300)}")
            assertTrue(plan.isNotBlank(), "Generated YAML plan should not be blank")

            val (cond, seconds) = clip.encodeMusic(
                caption = caption,
                lyrics = lyrics,
                duration = duration,
                seed = seed,
                useAbc = false,
                suppliedPlan = plan,
                suppliedAbc = abc,
            )
            println("Generated music conditioning: seconds=$seconds, cond=${cond[0].cond}")
            assertTrue(seconds > 0.5, "Generated song seconds should be > 0.5, got $seconds")

            val frames = kotlin.math.max(1, kotlin.math.round(seconds * 25.0).toInt())
            val emptyLatent = untrackedScope { Tensor.zeros(1L, 128L, frames.toLong(), dtype = DType.FLOAT32, device = Device.CPU) }
            val sampled = KSamplerEngine.sample(
                model = model,
                latentInput = Latent(emptyLatent),
                positive = cond,
                negative = emptyList(),
                seed = seed,
                steps = 15,
                cfg = 1.0f,
                samplerName = "ab3",
                scheduler = "simple",
                denoise = 1.0f,
            )
            emptyLatent.close()

            val audio = vae.decodeAudio(sampled.samples)
            sampled.samples.close()
            try {
                assertEquals(48000, audio.sampleRate)
                assertEquals(2, audio.channels)
                assertTrue(audio.numSamples >= frames * 1920)
                val samples = audio.waveform.float32().cpu().toFloatArray()
                var sumSq = 0.0
                var maxAbs = 0f
                for (v in samples) {
                    assertTrue(v.isFinite(), "Audio sample is non-finite!")
                    sumSq += v * v
                    val a = abs(v)
                    if (a > maxAbs) maxAbs = a
                }
                val rms = sqrt(sumSq / samples.size)
                println("Decoded 48kHz stereo audio: ${audio.numSamples} samples (${String.format("%.2f", audio.numSamples / 48000.0)}s), RMS=$rms, peak=$maxAbs")
                assertTrue(rms > 1e-4, "Decoded audio appears silent (RMS=$rms)")

                val outDir = File("output").apply { mkdirs() }
                val wavFile = File(outDir, "test_ace_music_flash.wav")
                writeTestWav(samples, 2, audio.numSamples, 48000, wavFile)
                println("Saved E2E verification audio -> ${wavFile.absolutePath} (${wavFile.length()} bytes)")
                assertTrue(wavFile.length() > 100_000L)
            } finally {
                audio.waveform.close()
            }
        } finally {
            loaded.model.releaseWeights()
            loaded.clip.releaseWeights()
            loaded.vae.releaseWeights()
        }
    }

    private fun writeTestWav(planar: FloatArray, channels: Int, numSamples: Int, sampleRate: Int, file: File) {
        val blockAlign = channels * 2
        val dataBytes = numSamples * blockAlign
        val hdr = java.nio.ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray())
            putInt(36 + dataBytes)
            put("WAVE".toByteArray())
            put("fmt ".toByteArray())
            putInt(16)
            putShort(1)
            putShort(channels.toShort())
            putInt(sampleRate)
            putInt(sampleRate * blockAlign)
            putShort(blockAlign.toShort())
            putShort(16)
            put("data".toByteArray())
            putInt(dataBytes)
        }
        java.io.BufferedOutputStream(java.io.FileOutputStream(file)).use { out ->
            out.write(hdr.array())
            for (t in 0 until numSamples) {
                for (c in 0 until channels) {
                    val pcm = (planar[c * numSamples + t].coerceIn(-1f, 1f) * 32767f).toInt().coerceIn(-32768, 32767)
                    out.write(pcm and 0xFF)
                    out.write((pcm shr 8) and 0xFF)
                }
            }
        }
    }
}
