package ai.quirkyui.models

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.core.ControlNetHint
import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test

class ModelPatcherParityTest {

    private class TinyTransformerDummyModel : DiffusionModel {
        override val name: String = "TinyTransformer"
        override val latentFormat: LatentFormat = LatentFormat.SDXL
        override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 3.0f)
        override val computeDtype: DType = DType.FLOAT32

        var lastSeenTransformerOpt: Any? = null
        var lastSeenAttnMeta: AttentionCallMeta? = null

        override fun prepareForInference(device: Device) {}

        override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor {
            lastSeenTransformerOpt = ModelOptionsContext.currentTransformerOptions["custom_flag"]
            var h = x.clone()
            for (b in 0 until 2) {
                h = TransformerBlockContext.onBoundary(b, 2, h)
            }
            AttentionContext.withMeta(AttentionCallMeta("double_block", 1, "block.1.attn1", isCrossAttention = false, ModelOptionsContext.currentTransformerOptions)) {
                lastSeenAttnMeta = AttentionContext.currentMeta
            }
            return h
        }

        override fun withSampling(newSampling: ModelSampling): DiffusionModel = this
    }

    @Test
    fun `modelOptions, transformerOptions, per-block patches, ControlNet hints, AttentionCallMeta, and CLIP and VAE wrappers work end-to-end`() {
        val base = TinyTransformerDummyModel()
        val patched = base
            .withModelOption("eta", 0.35)
            .withModelOption("s_noise", 1.15)
            .withTransformerOption("custom_flag", "enabled_v3")
            .withBlockPatch(ModelPatchType.BLOCK_BOUNDARY, blockIndex = 1) { ctx ->
                assertEquals("enabled_v3", ctx.transformerOptions["custom_flag"])
                ctx.hidden + 2.0
            }

        assertEquals(0.35, (patched.modelOptions["eta"] as Double), 1e-6)
        assertEquals(1.15, (patched.modelOptions["s_noise"] as Double), 1e-6)

        val condWithCtrl: Conditioning = listOf(
            ConditioningEntry(Tensor.zeros(1, 2, 4)).withControl(
                ControlNetHint(
                    name = "depth",
                    strength = 0.5f,
                    applyFn = { hidden, _, _, blockIdx ->
                        if (blockIdx == 0) Tensor.ones(*hidden.shape) else null
                    },
                )
            )
        )

        val x = Tensor.zeros(1, 4)
        val out = patched.forward(x, 0.5f, condWithCtrl, Device.CPU)
        // Block 0 adds ControlNet (+1.0 * 0.5 = +0.5); Block 1 adds blockPatch (+2.0) -> total 2.5
        val vals = out.toFloatArray()
        assertEquals(2.5f, vals[0], 1e-4f)
        assertEquals("enabled_v3", base.lastSeenTransformerOpt)
        assertEquals("double_block", base.lastSeenAttnMeta?.blockType)
        assertEquals(1, base.lastSeenAttnMeta?.blockIndex)

        // SamplerRunContext automatically inherits modelOptions, eta, sNoise
        val sCtx = SamplerRunContext(
            model = patched,
            x = x,
            sigmas = floatArrayOf(1.0f, 0.0f),
            seed = 1L,
            device = Device.CPU,
            checkCancelled = {},
            predictFn = { curX, _, _, _ -> curX.clone() },
            emitStepFn = { _, _, _ -> },
        )
        assertEquals(0.35, sCtx.eta, 1e-6)
        assertEquals(1.15, sCtx.sNoise, 1e-6)

        // TextEncoderModel & VaeModel wrappers
        val dummyClip = object : TextEncoderModel {
            override val name: String = "DummyClip"
            override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning =
                listOf(ConditioningEntry(Tensor.fromFloatArray(floatArrayOf(prompt.length.toFloat()), 1L)))
        }.withForwardWrapper { p, opts, next -> next("$p!", opts) }
        val encoded = dummyClip.encode("hi")
        assertEquals(3.0f, encoded[0].cond.toFloatArray()[0], 1e-5f)

        val dummyVae = object : VaeModel {
            override val name: String = "DummyVae"
            override fun decode(latent: Tensor): ImageBatch = ImageBatch(latent.clone())
            override fun encode(image: ImageBatch): Tensor = image.tensor.clone()
        }.withDecodeWrapper { lat, next ->
            val baseImg = next(lat)
            ImageBatch(baseImg.tensor + 1.0)
        }
        val dec = dummyVae.decode(x)
        assertEquals(1.0f, dec.tensor.toFloatArray()[0], 1e-5f)

        dec.tensor.close()
        encoded.forEach { it.cond.close() }
        condWithCtrl.forEach { it.cond.close() }
        out.close()
        x.close()
    }

    @Test
    fun `CudaGraphDiffusionModel captures and replays accurately while preserving attention backend and batched CFG`() {
        val device = if (TorchRuntime.cudaAvailable) Device.CUDA(0) else Device.CPU
        val weight = Tensor.fromFloatArray(floatArrayOf(0.5f, -0.25f, 0.75f, 1.25f), 1L, 4L).to(device)
        val base = object : DiffusionModel {
            override val name: String = "GraphTestModel"
            override val latentFormat: LatentFormat = LatentFormat.SDXL
            override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 3.0f)
            override val computeDtype: DType = DType.FLOAT32
            override val supportsBatchedCfg: Boolean = true
            override fun prepareForInference(device: Device) {}
            override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = tensorScope {
                val ts = CudaGraphCaptureContext.scalarTimestepOnGpu(x.size(0).toInt())
                    ?: Tensor.fromFloatArray(FloatArray(x.size(0).toInt()) { modelSampling.timestep(sigma) }, x.size(0), 1L).to(device)
                val c = cond.first().cond.to(device = device, dtype = DType.FLOAT32)
                x * weight + c * 0.1 + ts
            }
            override fun withSampling(newSampling: ModelSampling): DiffusionModel = this
        }

        val graphed = CudaGraphDiffusionModel(base)
        assertTrue(graphed.supportsBatchedCfg, "CudaGraphDiffusionModel must preserve supportsBatchedCfg")

        val x1 = Tensor.fromFloatArray(floatArrayOf(1f, 2f, 3f, 4f, -1f, -2f, -3f, -4f), 2L, 4L).to(device)
        val x2 = Tensor.fromFloatArray(floatArrayOf(2f, 0f, -1f, 3f, 0.5f, 1.5f, -0.5f, 2.5f), 2L, 4L).to(device)
        val x3 = Tensor.fromFloatArray(floatArrayOf(-3f, 4f, 1f, -2f, 2f, -1f, 3f, 0f), 2L, 4L).to(device)
        val c1 = listOf(ConditioningEntry(Tensor.ones(2L, 4L, device = device)))
        val c2 = listOf(ConditioningEntry(Tensor.ones(2L, 4L, device = device) * 3.0))
        val c3 = listOf(ConditioningEntry(Tensor.ones(2L, 4L, device = device) * -2.0))

        try {
            // Call 1: warmup; Call 2: capture; Call 3: replay with brand new x, sigma, and cond!
            val o1 = graphed.forward(x1, 0.9f, c1, device)
            val o2 = graphed.forward(x2, 0.6f, c2, device)
            val o3 = graphed.forward(x3, 0.3f, c3, device)

            val ref1 = base.forward(x1, 0.9f, c1, device)
            val ref2 = base.forward(x2, 0.6f, c2, device)
            val ref3 = base.forward(x3, 0.3f, c3, device)

            if (device.isCuda) {
                assertEquals(1, graphed.capturedGraphCount, "Expected CUDA graph to capture cleanly on CUDA")
            }
            assertArrayEquals(ref1.cpu().toFloatArray(), o1.cpu().toFloatArray(), 1e-4f)
            assertArrayEquals(ref2.cpu().toFloatArray(), o2.cpu().toFloatArray(), 1e-4f)
            assertArrayEquals(ref3.cpu().toFloatArray(), o3.cpu().toFloatArray(), 1e-4f)

            // Verify GPU-resident ResidualCacheDiffusionModel also preserves supportsBatchedCfg
            val cached = ResidualCacheDiffusionModel(base, thresh = 0.5, startPct = 0.0f, endPct = 1.0f, maxSkips = 2)
            assertTrue(cached.supportsBatchedCfg, "ResidualCacheDiffusionModel must preserve supportsBatchedCfg")
            val r1 = cached.forward(x1, 0.8f, c1, device)
            val r2 = cached.forward(x1, 0.75f, c1, device) // identical x -> cache hit!
            assertArrayEquals(r1.cpu().toFloatArray(), r2.cpu().toFloatArray(), 1e-4f)
            r1.close(); r2.close(); cached.clearCache()

            o1.close(); o2.close(); o3.close()
            ref1.close(); ref2.close(); ref3.close()
        } finally {
            graphed.clearGraphs()
            c1.forEach { it.cond.close() }
            c2.forEach { it.cond.close() }
            c3.forEach { it.cond.close() }
            x1.close(); x2.close(); x3.close(); weight.close()
        }
    }

    @Test
    fun `real GPU Anima CUDA Graph benchmark`() {
        if (System.getenv("QUIRKY_CUDAGRAPH_BENCH") != "1") return
        if (!TorchRuntime.cudaAvailable) return
        val unetFile = java.io.File(System.getProperty("user.home"), "ComfyUI/models/diffusion_models/anima-int8-convrot.safetensors")
        if (!unetFile.isFile) return

        val dev = Device.CUDA(0)
        val base = ai.quirkyui.models.anima.AnimaLoader.loadDiffusionModel(unetFile)
        base.prepareForInference(dev)

        val x = Tensor.randn(longArrayOf(2L, 16L, 1L, 144L, 112L), seed = 7L, dtype = DType.FLOAT32, device = Device.CPU).to(dev)
        val ctx = Tensor.randn(longArrayOf(2L, 128L, 1024L), seed = 9L, dtype = DType.BFLOAT16, device = Device.CPU).to(dev)
        val cond = listOf(ConditioningEntry(ctx, mapOf("anima_preprocessed" to true)))

        try {
            fun bench(label: String, m: DiffusionModel, sigmas: FloatArray): Pair<Double, Tensor> {
                repeat(2) { m.forward(x, 0.9f - it * 0.05f, cond, dev).close() }
                TorchRuntime.synchronize()
                val t0 = System.nanoTime()
                var last: Tensor? = null
                for (i in sigmas.indices) {
                    val out = m.forward(x, sigmas[i], cond, dev)
                    if (i == sigmas.lastIndex) last = out else out.close()
                }
                TorchRuntime.synchronize()
                val ms = (System.nanoTime() - t0) / 1_000_000.0 / sigmas.size
                println("BENCH %-34s : %.2f ms/step".format(label, ms))
                return ms to last!!
            }

            val sigmas = floatArrayOf(0.70f, 0.65f, 0.60f, 0.55f, 0.50f, 0.45f, 0.40f, 0.35f)
            val mAuto = base.withAttentionBackend(AttentionBackend.PYTORCH)
            val mFlash = base.withAttentionBackend(AttentionBackend.FLASH_SDP)
            val mCk = base.withAttentionBackend(AttentionBackend.COMFY_KITCHEN_INT8)

            // Test CUDAGraph FIRST, then Eager, then CUDAGraph again (eliminates thermal boost bias)
            val mCkGraph = CudaGraphDiffusionModel(mCk)
            val (_, refCkGraph1) = bench("COMFY_KITCHEN_INT8 CUDAGraph #1", mCkGraph, sigmas)
            val (_, refCkEager1) = bench("COMFY_KITCHEN_INT8 eager #1", mCk, sigmas)
            val (_, refCkEager2) = bench("COMFY_KITCHEN_INT8 eager #2", mCk, sigmas)
            val (_, refCkGraph2) = bench("COMFY_KITCHEN_INT8 CUDAGraph #2", mCkGraph, sigmas)
            mCkGraph.clearGraphs()

            val (_, refAuto1) = bench("PYTORCH (AUTO) eager #1", mAuto, sigmas)
            val (_, refAuto2) = bench("PYTORCH (AUTO) eager #2", mAuto, sigmas)
            val (_, refFlash) = bench("FLASH_SDP (old TorchCompile)", mFlash, sigmas)

            val diffAutoEager = tensorScope { (refAuto1.float32() - refAuto2.float32()).abs().mean().itemDouble() }
            val diffCkEager = tensorScope { (refCkEager1.float32() - refCkEager2.float32()).abs().mean().itemDouble() }
            val diffCkGraphVsEager = tensorScope { (refCkEager1.float32() - refCkGraph2.float32()).abs().mean().itemDouble() }
            val diffCkGraphVsGraph = tensorScope { (refCkGraph1.float32() - refCkGraph2.float32()).abs().mean().itemDouble() }
            println("DIFF autoEager1v2=%.6f | ckEager1v2=%.6f | ckEagerVsGraph=%.6f | ckGraph1v2=%.6f".format(
                diffAutoEager, diffCkEager, diffCkGraphVsEager, diffCkGraphVsGraph
            ))
            assertTrue(diffCkGraphVsEager < 1e-2, "CUDA graph vs eager diverged: $diffCkGraphVsEager")
            assertTrue(diffCkGraphVsGraph < 1e-2, "Repeated CUDA graph replay diverged: $diffCkGraphVsGraph")

            refAuto1.close(); refAuto2.close(); refFlash.close()
            refCkEager1.close(); refCkEager2.close(); refCkGraph1.close(); refCkGraph2.close()
        } finally {
            x.close()
            ctx.close()
            base.releaseWeights()
        }
    }
}
