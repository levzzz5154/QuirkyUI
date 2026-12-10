package ai.quirkyui.plugins

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.plugins.mosspromptweight.MossPromptWeightPlugin
import ai.quirkyui.torch.*
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.imageio.ImageIO

class CustomPluginsSuiteTest {

    /** Lightweight deterministic DiffusionModel for exercising samplers, CFG patches, and wrappers on CPU. */
    private class DummyFlowModel : DiffusionModel {
        override val name: String = "DummyFlow"
        override val latentFormat: LatentFormat = LatentFormat.SDXL
        override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 3.0f, multiplier = 1.0f)
        override val computeDtype: DType = DType.FLOAT32

        val seenSigmas = mutableListOf<Float>()
        val seenNegFlags = mutableListOf<Boolean>()
        val seenShapes = mutableListOf<LongArray>()

        override fun prepareForInference(device: Device) {}

        override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor =
            forward(x, sigma, cond, device, isNegative = false)

        override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor {
            seenSigmas.add(sigma)
            seenNegFlags.add(isNegative)
            seenShapes.add(x.shape.copyOf())
            val scale = if (isNegative) 0.1 else 0.35
            return x * scale
        }

        override fun withSampling(newSampling: ModelSampling): DiffusionModel = this
    }

    private fun rootDir(): File = File(System.getProperty("user.dir")).let {
        if (File(it, "custom_nodes/microraptor.jar").isFile) it else it.parentFile
    }

    private fun dummyCtx(id: String = "1") = NodeExecutionContext("test-prompt", id)

    @Test
    fun `all 18 installed custom_nodes plugin JARs load cleanly and execute core nodes`() = runBlocking {
        val root = rootDir()
        val customDir = File(root, "custom_nodes")
        val registry = NodeRegistry()
        BuiltinNodes.registerAll(registry)
        val mgr = CustomNodeManager(registry, customDir)
        val reports = mgr.loadAll()

        val jarReports = reports.filter { it.source.startsWith("jar:") }
        assertTrue(jarReports.size >= 18, "Expected >=18 plugin JARs, got ${jarReports.size}")
        for (r in jarReports) {
            assertTrue(r.errors.isEmpty(), "Plugin ${r.source} failed to load: ${r.errors}")
        }

        val totalNodes = registry.all().size
        println("Loaded ${jarReports.size} plugin JARs -> $totalNodes total registered nodes!")
        assertTrue(totalNodes >= 200, "Expected >=200 total nodes (built-in + 18 packs), got $totalNodes")

        // Verify custom samplers & schedulers registered dynamically into KSampler / BasicScheduler!
        val samplers = SamplerRegistry.allNames()
        val schedulers = SchedulerRegistry.allNames()
        assertTrue("ipndm" in samplers && "gradient_estimation" in samplers)
        assertTrue("sigmoid_offset" in schedulers)

        val dummyModel = DummyFlowModel()
        val condPos: Conditioning = listOf(ConditioningEntry(Tensor.ones(1, 4, 16)))
        val condNeg: Conditioning = listOf(ConditioningEntry(Tensor.zeros(1, 4, 16)))
        val emptyLat = Latent(Tensor.zeros(1, 4, 16, 16))
        val testImg = ImageBatch(Tensor.randn(longArrayOf(1, 32, 32, 3), seed = 42L).abs().clamp(0.0, 1.0))
        val testMask = Tensor.ones(1, 32, 32) * 0.5

        // 1. BasicScheduler + Detail Daemon & Lying Sigma Sampler & Graph Sigmas
        val baseSigmas = registry["BasicScheduler"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "scheduler" to "sigmoid_offset", "steps" to 4, "denoise" to 1.0))
        ).outputs[0] as SigmasSpec
        assertTrue(baseSigmas.sigmas.size >= 5)
        val baseEuler = SamplerSpec("euler")
        val ddSampler = registry["DetailDaemonSamplerNode"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("sampler" to baseEuler, "detail_amount" to 0.5, "cfg_scale_override" to 2.0))
        ).outputs[0] as SamplerSpec
        val lssSampler = registry["LyingSigmaSampler"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("sampler" to ddSampler, "dishonesty_factor" to -0.1, "start_percent" to 0.0, "end_percent" to 1.0))
        ).outputs[0] as SamplerSpec
        val ddOut = KSamplerEngine.sampleWithSampler(
            dummyModel, emptyLat, condPos, condNeg, baseSigmas.sigmas, 1L, 2.0f, lssSampler, device = Device.CPU
        )
        assertArrayEquals(longArrayOf(1, 4, 16, 16), ddOut.samples.shape)
        ddOut.samples.close()
        assertTrue(dummyModel.seenNegFlags.contains(true) && dummyModel.seenNegFlags.contains(false))
        val ddGraph = registry["DetailDaemonGraphSigmasNode"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("sigmas" to baseSigmas, "detail_amount" to 0.25))
        )
        assertNotNull(ddGraph.ui)

        // 3. FDGuidance (Laplacian pyramid + True APG)
        val fdgModel = registry["FrequencyDecoupledGuidance"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "enabled" to true, "levels" to 3, "apply_apg_projection" to true))
        ).outputs[0] as DiffusionModel
        val apgModel = registry["FDG_APG_Patcher"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "enabled" to true, "levels" to 3))
        ).outputs[0] as DiffusionModel
        for (m in listOf(fdgModel, apgModel)) {
            val out = KSamplerEngine.sample(m, emptyLat, condPos, condNeg, 2L, 3, 4.0f, "euler", "simple", device = Device.CPU)
            assertArrayEquals(longArrayOf(1, 4, 16, 16), out.samples.shape)
            out.samples.close()
        }

        // 4. BlurGuidance (Gaussian + native Butterworth FFT low-pass)
        val refLat = Latent(Tensor.randn(longArrayOf(1, 4, 16, 16), seed = 9L))
        for (mode in listOf("gaussian", "fft")) {
            val blurred = registry["LatentBlur"]!!.execute(
                dummyCtx(), NodeInputs(mapOf("latent" to refLat, "filter_mode" to mode, "blur_sigma" to 2.0, "kernel_size" to 5, "fft_cutoff" to 0.2))
            ).outputs[0] as Latent
            assertArrayEquals(longArrayOf(1, 4, 16, 16), blurred.samples.shape)
            blurred.samples.close()

            val bgModel = registry["BlurGuidance"]!!.execute(
                dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "latent" to refLat, "filter_mode" to mode, "strength" to 0.5))
            ).outputs[0] as DiffusionModel
            val out = KSamplerEngine.sample(bgModel, emptyLat, condPos, condNeg, 3L, 2, 2.0f, "euler", "simple", device = Device.CPU)
            out.samples.close()
        }

        // 5. SigmoidOffsetScheduler & RandomAhhScheduler
        val sigSched = registry["SigmoidOffsetScheduler"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "steps" to 12, "square_k" to 1.2, "base_c" to 0.4))
        ).outputs[0] as SigmasSpec
        assertTrue(sigSched.sigmas.size >= 3 && sigSched.sigmas.last() == 0.0f)

        // 6. AdaptiveSamplerCustom (user's own pack!)
        val adaptiveRes = registry["AdaptiveSamplerCustom"]!!.execute(
            dummyCtx(),
            NodeInputs(
                mapOf(
                    "noise" to NoiseSpec(7L, true),
                    "guider" to GuiderSpec(dummyModel, condPos, condNeg, 2.0f),
                    "sampler" to SamplerSpec("euler"),
                    "latent_image" to emptyLat,
                    "denoise" to 1.0,
                    "error_type" to "cosine",
                    "base_step_size" to 0.2,
                    "min_step_size" to 0.15,
                    "max_step_size" to 0.35,
                    "max_steps" to 8,
                )
            ),
        )
        val adaptLat = adaptiveRes.outputs[0] as Latent
        val adaptSig = adaptiveRes.outputs[2] as SigmasSpec
        assertTrue(adaptSig.sigmas.size >= 3)
        adaptLat.samples.close()
        (adaptiveRes.outputs[1] as Latent).samples.close()

        // 7. HDR: TonemapImage, 16-bit HDRSaveImage, SaveLatentToNpy
        val aces = registry["TonemapImage"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("image" to testImg, "mode" to "aces"))
        ).outputs[0] as ImageBatch
        assertEquals(32, aces.width)
        aces.tensor.close()
        val hdrSave = registry["HDRSaveImage"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("images" to testImg, "filename_prefix" to "test_hdr16", "tonemap_for_viewing" to true))
        )
        assertNotNull(hdrSave.ui)
        val npyOut = registry["SaveLatentToNpy"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("samples" to refLat, "filename_prefix" to "test_lat_npy"))
        )
        assertNotNull(npyOut.ui)
        val npyFile = FolderPaths.outputDir.listFiles()?.firstOrNull { it.name.startsWith("test_lat_npy") && it.name.endsWith(".npy") }
        assertNotNull(npyFile)
        val npyBytes = npyFile!!.readBytes()
        assertEquals(0x93.toByte(), npyBytes[0])
        assertEquals('N'.code.toByte(), npyBytes[1])
        assertEquals('U'.code.toByte(), npyBytes[2])
        npyFile.delete()

        // 8. MOSS Prompt Weight parser
        val terms = mutableListOf<MossPromptWeightPlugin.Companion.WeightedTerm>()
        val stripped = MossPromptWeightPlugin.unescape(
            MossPromptWeightPlugin.stripWeights(MossPromptWeightPlugin.escape("a (red hat:1.5) and (blue (dark:0.5) coat:2.0) \\(lit\\)"), terms)
        )
        assertEquals("a red hat and blue dark coat (lit)", stripped)
        assertEquals(3, terms.size)

        // 9. Cosmos Reference Latent temporal concat
        val cosmosModel = registry["ApplyCosmosReferenceLatent"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "ref_latent_1" to refLat))
        ).outputs[0] as DiffusionModel
        val cOut = cosmosModel.forward(Tensor.zeros(1, 4, 1, 16, 16), 0.5f, condPos, Device.CPU, isNegative = false)
        assertArrayEquals(longArrayOf(1, 4, 1, 16, 16), cOut.shape)
        assertEquals(2L, dummyModel.seenShapes.last()[2], "Underlying model should see T=2 (input + ref)")
        cOut.close()

        // 10. VAE-Utils TileModelPatch + VisualizeTiles + ScaleLatents
        val tiledModel = registry["VAEUtils_TileModelPatch"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "tile_h" to 10, "tile_w" to 10, "min_overlap_h" to 4, "min_overlap_w" to 4))
        ).outputs[0] as DiffusionModel
        val tOut = tiledModel.forward(Tensor.ones(1, 4, 16, 16), 0.5f, condPos, Device.CPU, isNegative = false)
        assertArrayEquals(longArrayOf(1, 4, 16, 16), tOut.shape)
        tOut.close()
        val visTiles = registry["VAEUtils_VisualizeTiles"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("length" to 21, "tile_size" to 13, "min_overlap" to 5, "drop_first" to 2))
        ).outputs[0] as ImageBatch
        assertEquals(21 * 8, visTiles.width)
        visTiles.tensor.close()

        // 11. Steudio Divide & Conquer + Combine Tiles
        val dacRes = registry["Divide and Conquer Algorithm"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("image" to testImg, "tile_width" to 64, "tile_height" to 64, "min_scale_factor" to 2.0, "tile_order" to "spiral"))
        )
        val dacImg = dacRes.outputs[0] as ImageBatch
        val dacData = dacRes.outputs[1]!!
        @Suppress("UNCHECKED_CAST")
        val selTiles = registry["Divide Image and Select Tile"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("image" to dacImg, "dac_data" to dacData, "tile_index" to 0))
        ).outputs[0] as List<ImageBatch>
        assertTrue(selTiles.isNotEmpty(), "tile_index=0 should return all tiles")
        val combined = registry["Combine Tiles"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("tiles" to selTiles, "dac_data" to dacData, "feather" to 8))
        ).outputs[0] as ImageBatch
        assertEquals(dacImg.width, combined.width)
        dacImg.tensor.close(); selTiles.forEach { it.tensor.close() }; combined.tensor.close()

        // 12. rgthree Context + Merge + Crop + Resize
        val ctx1 = registry["Context (rgthree)"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("model" to dummyModel, "seed" to 123L))
        ).outputs[0]!!
        val ctx2 = registry["Context (rgthree)"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("images" to testImg))
        ).outputs[0]!!
        val mergedOut = registry["Context Merge (rgthree)"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("ctx_01" to ctx1, "ctx_02" to ctx2))
        ).outputs
        assertSame(dummyModel, mergedOut[1])
        assertSame(testImg, mergedOut[7])
        assertEquals(123L, mergedOut[8])

        // 13. KJNodes + WAS + SamplingUtils + UtilsCollection
        val calcRes = registry["SimpleCalculatorKJ"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("a" to 6.0, "b" to 7.0, "op" to "mul"))
        ).outputs
        assertEquals(42.0, calcRes[0] as Double, 1e-6)
        val wildcard = registry["Text Wildcard"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("text" to "{a|b} {1|2}", "seed" to 5L))
        ).outputs[0] as String
        assertTrue(wildcard in setOf("a 1", "a 2", "b 1", "b 2"))
        val colors = registry["UC_ExtractPrevalentColors"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("image" to testImg, "num_colors" to 4))
        ).outputs
        assertTrue((colors[0] as String).startsWith("#"))
        (colors[1] as ImageBatch).tensor.close()
        val grown = registry["GrowMaskWithBlur"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("mask" to testMask, "expand" to 2, "blur_radius" to 2.0))
        ).outputs
        (grown[0] as Tensor).close(); (grown[1] as Tensor).close()
        val vignette = registry["Image Vignette Filter"]!!.execute(
            dummyCtx(), NodeInputs(mapOf("image" to testImg, "vignette" to 0.5))
        ).outputs[0] as ImageBatch
        vignette.tensor.close()

        refLat.samples.close()
        emptyLat.samples.close()
        testImg.tensor.close()
        testMask.close()
        mgr.close()
    }

    @Test
    fun `RES4LYF and res_multistep perform substep warmup, match analytical order, and invoke post-step hooks`() {
        val root = rootDir()
        val customDir = File(root, "custom_nodes")
        val registry = NodeRegistry()
        BuiltinNodes.registerAll(registry)
        val mgr = CustomNodeManager(registry, customDir)
        mgr.loadAll()

        try {
            val dummyModel = DummyFlowModel()
            val sigmasWithZero = floatArrayOf(1.0f, 0.75f, 0.5f, 0.25f, 0.1f, 0.0f)

            fun runAndCountNfes(samplerName: String): Pair<List<Int>, Int> {
                val perStepNfes = IntArray(sigmasWithZero.size - 1)
                var postStepCalls = 0
                val x0 = Tensor.ones(1, 2, 4, 4)
                val ctx = SamplerRunContext(
                    model = dummyModel,
                    x = x0,
                    sigmas = sigmasWithZero,
                    seed = 1L,
                    device = Device.CPU,
                    checkCancelled = {},
                    predictFn = { curX, _, stepIdx, _ ->
                        perStepNfes[stepIdx]++
                        curX * 0.5
                    },
                    emitStepFn = { _, _, _ -> },
                    postStepFn = { nextX, _, _, _, _ ->
                        postStepCalls++
                        nextX
                    },
                )
                val out = SamplerRegistry.get(samplerName).sample(ctx)
                out.close()
                x0.close()
                return perStepNfes.toList() to postStepCalls
            }

            // 1. Substep warmup NFE counts + post-step hook invocation
            assertEquals(listOf(2, 1, 1, 1, 1) to 5, runAndCountNfes("res_multistep"))
            assertEquals(listOf(2, 1, 1, 1, 1) to 5, runAndCountNfes("res_2m"))
            assertEquals(listOf(2, 1, 1, 1, 1) to 5, runAndCountNfes("deis_2m"))
            assertEquals(listOf(3, 3, 1, 1, 1) to 5, runAndCountNfes("res_3m"))
            assertEquals(listOf(3, 3, 1, 1, 1) to 5, runAndCountNfes("deis_3m"))
            assertEquals(listOf(2, 2, 2, 2, 1) to 5, runAndCountNfes("res_2s"))
            assertEquals(listOf(3, 3, 3, 3, 1) to 5, runAndCountNfes("res_3s"))
            for (name in listOf("res_5s", "rk4", "midpoint", "ipndm", "gradient_estimation")) {
                assertEquals(5, runAndCountNfes(name).second, "$name must invoke applyPostStep on every step")
            }

            // 2. Analytical order check on dx/dt = -x + x0(t), t = -ln(sigma), x(0) = 2.0
            //    Stop at sigma = 0.1 (t = ln(10)) so all steps integrate continuously without final sigma=0 snap.
            val sigmasNoZero = floatArrayOf(1.0f, 0.72f, 0.45f, 0.23f, 0.1f)
            val tEnd = -kotlin.math.ln(0.1)
            val xInitVal = 2.0

            fun solvePolynomialOde(samplerName: String, quadCoeff: Double): Double {
                val xInit = Tensor.fromFloatArray(floatArrayOf(xInitVal.toFloat()), 1L)
                val ctx = SamplerRunContext(
                    model = dummyModel,
                    x = xInit,
                    sigmas = sigmasNoZero,
                    seed = 1L,
                    device = Device.CPU,
                    checkCancelled = {},
                    predictFn = { _, sigma, _, _ ->
                        val t = -kotlin.math.ln(sigma.toDouble())
                        val v = 1.0 + 0.5 * t + quadCoeff * t * t
                        Tensor.fromFloatArray(floatArrayOf(v.toFloat()), 1L)
                    },
                    emitStepFn = { _, _, _ -> },
                )
                val out = SamplerRegistry.get(samplerName).sample(ctx)
                val res = out.toFloatArray()[0].toDouble()
                out.close()
                xInit.close()
                return res
            }

            // Exact solution for x0(t) = 1 + 0.5*t (2nd order -> exact for res_multistep, res_2s, res_2m, res_3s, res_3m)
            val exactLinear = xInitVal * kotlin.math.exp(-tEnd) +
                (1.0 - kotlin.math.exp(-tEnd)) +
                0.5 * (tEnd - 1.0 + kotlin.math.exp(-tEnd))
            for (name in listOf("res_multistep", "res_2s", "res_2m", "res_3s", "res_3m")) {
                val got = solvePolynomialOde(name, quadCoeff = 0.0)
                assertEquals(exactLinear, got, 1e-4, "$name should integrate linear x0(t) exactly")
            }

            // Exact solution for x0(t) = 1 + 0.5*t + 0.25*t^2 (3rd order -> exact for res_3s and res_3m)
            val exactQuad = exactLinear +
                0.25 * (tEnd * tEnd - 2.0 * tEnd + 2.0 - 2.0 * kotlin.math.exp(-tEnd))
            for (name in listOf("res_3s", "res_3m")) {
                val got = solvePolynomialOde(name, quadCoeff = 0.25)
                assertEquals(exactQuad, got, 1e-4, "$name should integrate quadratic x0(t) exactly")
            }
        } finally {
            mgr.close()
        }
    }
}
