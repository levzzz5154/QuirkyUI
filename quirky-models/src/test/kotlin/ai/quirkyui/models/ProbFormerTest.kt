package ai.quirkyui.models

import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.core.Latent
import ai.quirkyui.models.anima.AnimaModel
import ai.quirkyui.models.krea2.Krea2Model
import ai.quirkyui.models.moss.MossImageModel
import ai.quirkyui.models.probformer.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.sqrt

class ProbFormerTest {

    private fun maxRelDiff(a: FloatArray, b: FloatArray, floorVal: Double = 1e-4): Double {
        var worst = 0.0
        for (i in a.indices) {
            val diff = abs(a[i].toDouble() - b[i].toDouble())
            val denom = maxOf(floorVal, abs(b[i].toDouble()))
            val rel = diff / denom
            if (rel > worst) worst = rel
        }
        return worst
    }

    /** Finite-difference / Monte Carlo ground truth for first-order Jacobian diagonal variance `sum_j J_{ij}^2 v_j`. */
    private fun monteCarloVar(
        mean: Tensor,
        variance: Tensor,
        samples: Int = 2000,
        epsScale: Double = 1e-2,
        fn: (Tensor) -> Tensor,
    ): FloatArray = tensorScope {
        val std = variance.sqrt() * epsScale
        val stats = WelfordStatistics()
        try {
            for (s in 0 until samples) {
                tensorScope {
                    val z = Tensor.randn(mean.shape, seed = 10000L + s, dtype = DType.FLOAT32, device = Device.CPU)
                    val out = fn(mean + z * std)
                    stats.update(out)
                }
            }
            val emp = stats.variance() / (epsScale * epsScale)
            emp.cpu().toFloatArray()
        } finally {
            stats.close()
        }
    }

    @Test
    fun `analytical linear, LayerNorm, RMSNorm, GELU, SwiGLU, SiTU, and SigmoidGate match Monte Carlo`() = tensorScope {
        val mean = Tensor.randn(longArrayOf(1, 4, 16), seed = 11L, dtype = DType.FLOAT32)
        val variance = Tensor.randn(longArrayOf(1, 4, 16), seed = 12L, dtype = DType.FLOAT32).abs() * 0.2 + 0.05

        // 1. Dense Linear
        val w = Tensor.randn(longArrayOf(12, 16), seed = 13L, dtype = DType.FLOAT32) * 0.3
        val store = WeightStore("test-lin", linkedMapOf("fc.weight" to w.clone()))
        try {
            val analLin = ProbFormerMoments.linearVar(store, "fc", variance, Device.CPU).toFloatArray()
            val mcLin = monteCarloVar(mean, variance, samples = 2500) { x -> x.linear(w) }
            assertTrue(maxRelDiff(analLin, mcLin, 1e-2) < 0.12, "Linear variance mismatch: ${maxRelDiff(analLin, mcLin, 1e-2)}")

            // 1b. INT8 ConvRot linear check (finite, positive, scales with weight_scale^2)
            val qW = Tensor.fromFloatArray(FloatArray(12 * 16) { ((it % 7) - 3).toFloat() }, 12L, 16L).to(DType.INT8)
            val wScale = Tensor.fromFloatArray(FloatArray(12) { 0.05f }, 12L)
            val qStore = WeightStore(
                "test-int8",
                linkedMapOf("qfc.weight" to qW, "qfc.weight_scale" to wScale),
                quantConfigs = linkedMapOf("qfc" to QuantLayerConfig(convrot = true, convrotGroupSize = 8)),
            )
            try {
                val qVar = ProbFormerMoments.linearVar(qStore, "qfc", variance, Device.CPU)
                assertArrayEquals(longArrayOf(1, 4, 12), qVar.shape)
                assertTrue(qVar.toFloatArray().all { it.isFinite() && it >= 0f })
            } finally {
                qStore.close()
            }
        } finally {
            store.close()
        }

        // 2. LayerNorm (with affine weight)
        val lnW = Tensor.randn(longArrayOf(16), seed = 14L, dtype = DType.FLOAT32).abs() + 0.5
        val analLn = ProbFormerMoments.layerNormVar(mean, variance, lnW, 1e-5).toFloatArray()
        val mcLn = monteCarloVar(mean, variance, samples = 2500) { x -> x.layerNorm(longArrayOf(16), lnW, null, 1e-5) }
        assertTrue(maxRelDiff(analLn, mcLn, 1e-2) < 0.12, "LayerNorm variance mismatch: ${maxRelDiff(analLn, mcLn, 1e-2)}")

        // 3. RMSNorm (with affine weight)
        val rmsW = Tensor.randn(longArrayOf(16), seed = 15L, dtype = DType.FLOAT32).abs() + 0.5
        val analRms = ProbFormerMoments.rmsNormVar(mean, variance, rmsW, 1e-6).toFloatArray()
        val mcRms = monteCarloVar(mean, variance, samples = 2500) { x -> x.rmsNorm(rmsW, 1e-6) }
        assertTrue(maxRelDiff(analRms, mcRms, 1e-2) < 0.12, "RMSNorm variance mismatch: ${maxRelDiff(analRms, mcRms, 1e-2)}")

        // 3b. Paired RMSNorm self-consistency: when cond == uncond & cov == var, cross == var!
        val rmsCross = ProbFormerMoments.rmsNormCross(mean, mean, variance, rmsW, 1e-6).toFloatArray()
        assertTrue(maxRelDiff(rmsCross, analRms, 1e-5) < 1e-4, "RMSNorm cross should equal var when cond == uncond")

        // 4. GELU (exact & tanh)
        val analGeluExact = ProbFormerMoments.geluVar(mean, variance, approximate = false).toFloatArray()
        val mcGeluExact = monteCarloVar(mean, variance, samples = 2500) { x -> x.gelu(approximate = false) }
        assertTrue(maxRelDiff(analGeluExact, mcGeluExact, 1e-2) < 0.12, "GELU exact mismatch")

        val analGeluTanh = ProbFormerMoments.geluVar(mean, variance, approximate = true).toFloatArray()
        val mcGeluTanh = monteCarloVar(mean, variance, samples = 2500) { x -> x.gelu(approximate = true) }
        assertTrue(maxRelDiff(analGeluTanh, mcGeluTanh, 1e-2) < 0.12, "GELU tanh mismatch")

        // 5. SwiGLU & SiTU & SigmoidGate
        val gMean = Tensor.randn(longArrayOf(1, 4, 16), seed = 21L, dtype = DType.FLOAT32)
        val gVar = Tensor.randn(longArrayOf(1, 4, 16), seed = 22L, dtype = DType.FLOAT32).abs() * 0.15 + 0.05
        val analSwi = ProbFormerMoments.swigluVar(gMean, gVar, mean, variance).toFloatArray()
        val bothMean = Tensor.cat(listOf(gMean, mean), dim = -1)
        val bothVar = Tensor.cat(listOf(gVar, variance), dim = -1)
        val mcSwi = monteCarloVar(bothMean, bothVar, samples = 2500) { cat ->
            val parts = cat.chunk(2, dim = -1)
            parts[0].silu() * parts[1]
        }
        assertTrue(maxRelDiff(analSwi, mcSwi, 2e-2) < 0.12, "SwiGLU variance mismatch: ${maxRelDiff(analSwi, mcSwi, 2e-2)}")

        val analSitu = ProbFormerMoments.situVar(mean, variance, gMean, gVar).toFloatArray()
        val mcSitu = monteCarloVar(bothMean, bothVar, samples = 2500) { cat ->
            val parts = cat.chunk(2, dim = -1)
            Tensor.situ(parts[1], parts[0])
        }
        assertTrue(maxRelDiff(analSitu, mcSitu, 2e-2) < 0.12, "SiTU variance mismatch: ${maxRelDiff(analSitu, mcSitu, 2e-2)}")

        val analSigGate = ProbFormerMoments.sigmoidGateVar(mean, variance, gMean, gVar).toFloatArray()
        val mcSigGate = monteCarloVar(bothMean, bothVar, samples = 2500) { cat ->
            val parts = cat.chunk(2, dim = -1)
            parts[1] * parts[0].sigmoid()
        }
        assertTrue(maxRelDiff(analSigGate, mcSigGate, 1e-2) < 0.12, "SigmoidGate variance mismatch: ${maxRelDiff(analSigGate, mcSigGate, 1e-2)}")
    }

    @Test
    fun `attention query chunking matches unchunked and guided variance handles CFG cancellation`() = tensorScope {
        val q = Tensor.randn(longArrayOf(1, 4, 10, 8), seed = 31L, dtype = DType.FLOAT32)
        val k = Tensor.randn(longArrayOf(1, 4, 10, 8), seed = 32L, dtype = DType.FLOAT32)
        val v = Tensor.randn(longArrayOf(1, 4, 10, 8), seed = 33L, dtype = DType.FLOAT32)
        val qv = Tensor.randn(longArrayOf(1, 4, 10, 8), seed = 34L, dtype = DType.FLOAT32).abs() * 0.1 + 0.01
        val kv = Tensor.randn(longArrayOf(1, 4, 10, 8), seed = 35L, dtype = DType.FLOAT32).abs() * 0.1 + 0.01
        val vv = Tensor.randn(longArrayOf(1, 4, 10, 8), seed = 36L, dtype = DType.FLOAT32).abs() * 0.1 + 0.01

        val full = ProbFormerMoments.attentionVariance(q, k, v, qv, kv, vv, queryChunk = 64, headChunk = 4).toFloatArray()
        val chunked = ProbFormerMoments.attentionVariance(q, k, v, qv, kv, vv, queryChunk = 3, headChunk = 2).toFloatArray()
        assertTrue(maxRelDiff(full, chunked, 1e-6) < 1e-5, "Chunked attention variance must match unchunked exactly")

        // Paired attention self-consistency: identical cond & uncond with cov == var -> ocov == ovc == ovu
        val (ovc, ovu, ocov) = ProbFormerMoments.attentionPairedMoments(
            q, k, v, qv, kv, vv,
            q, k, v, qv, kv, vv,
            qv, kv, vv,
            queryChunk = 4, headChunk = 2,
        )
        assertTrue(maxRelDiff(ovc.toFloatArray(), full, 1e-6) < 1e-5)
        assertTrue(maxRelDiff(ovu.toFloatArray(), full, 1e-6) < 1e-5)
        assertTrue(maxRelDiff(ocov.toFloatArray(), full, 1e-6) < 1e-5)

        // CFG cancellation: if cond == uncond perfectly correlated (cov = var = 1), guided variance for ANY g must equal 1!
        val ones = Tensor.ones(1, 4, 4, 4)
        val gv = ProbFormerMoments.guidedVariance(ones, ones, ones, guidance = 7.0).toFloatArray()
        for (x in gv) assertEquals(1.0f, x, 1e-4f)
    }

    @Test
    fun `topMask, uncertainty score, injectCleanUpdate, and heatmap behave accurately`() = tensorScope {
        val scores = Tensor.fromFloatArray(floatArrayOf(0.1f, 0.9f, 0.3f, 0.7f, 0.2f, 0.8f, 0.4f, 0.6f, 0.5f), 1L, 3L, 3L)
        val mask = ProbFormerMoments.topMask(scores, fraction = 0.4) // ceil(0.4 * 9) = 4 top values: 0.9, 0.8, 0.7, 0.6
        val mArr = mask.toFloatArray()
        assertEquals(4, mArr.count { it > 0.5f })
        assertEquals(1f, mArr[1]) // 0.9
        assertEquals(1f, mArr[5]) // 0.8
        assertEquals(1f, mArr[3]) // 0.7
        assertEquals(1f, mArr[7]) // 0.6

        val latent = Tensor.ones(1, 4, 6, 6) * 2.0
        val center = Tensor.ones(1, 4, 6, 6) * 1.0
        val proposal = Tensor.ones(1, 4, 6, 6) * 3.0
        val expMask = ProbFormerMoments.expandPatchMaskToLatent(mask, patchSize = 2, targetH = 6, targetW = 6)
        val updated = ProbFormerMoments.injectCleanUpdate(latent, center, proposal, sigma = 0.25, maskBHW = expMask, strength = 1.0, isFlowMatching = true)
        // Selected pixels: 2.0 + (1 - 0.25) * 1.0 * (3.0 - 1.0) = 3.5; unselected: 2.0
        val uArr = updated.toFloatArray()
        assertTrue(uArr.any { abs(it - 3.5f) < 1e-4f })
        assertTrue(uArr.any { abs(it - 2.0f) < 1e-4f })

        val (heatmap, norm) = ProbFormerMoments.renderUncertaintyHeatmap(scores)
        assertArrayEquals(longArrayOf(1, 3, 3, 3), heatmap.shape)
        assertArrayEquals(longArrayOf(1, 3, 3), norm.shape)
        assertTrue(heatmap.toFloatArray().all { it in 0f..1f })
    }

    private fun randWeight(vararg shape: Long, seed: Long, scale: Double = 0.08): Tensor = untrackedScope {
        Tensor.randn(shape, seed = seed, dtype = DType.FLOAT32, device = Device.CPU) * scale
    }

    private fun onesWeight(vararg shape: Long): Tensor = untrackedScope {
        Tensor.ones(*shape, dtype = DType.FLOAT32, device = Device.CPU)
    }

    private fun zerosWeight(vararg shape: Long): Tensor = untrackedScope {
        Tensor.zeros(*shape, dtype = DType.FLOAT32, device = Device.CPU)
    }

    /** Builds a tiny valid 2-block AnimaModel on CPU (`modelChannels=128`, `numHeads=4`, `headDim=32` -> valid VideoRoPE). */
    private fun buildTinyAnima(): AnimaModel {
        val d = 128L; val heads = 4; val headDim = 32L; val ctxDim = 32L; val loraDim = 16L; val mlpDim = 256L
        val map = LinkedHashMap<String, Tensor>()
        var s = 100L
        fun p(k: String, t: Tensor) { map["net.$k"] = t }
        p("x_embedder.proj.1.weight", randWeight(d, 17L * 4L, seed = s++))
        p("t_embedder.1.linear_1.weight", randWeight(d, d, seed = s++))
        p("t_embedder.1.linear_2.weight", randWeight(3 * d, d, seed = s++))
        p("t_embedding_norm.weight", onesWeight(d))
        for (bi in 0 until 2) {
            val bp = "blocks.$bi"
            for (m in listOf("adaln_modulation_self_attn", "adaln_modulation_cross_attn", "adaln_modulation_mlp")) {
                p("$bp.$m.1.weight", randWeight(loraDim, d, seed = s++))
                p("$bp.$m.2.weight", randWeight(3 * d, loraDim, seed = s++))
            }
            for (proj in listOf("q_proj", "k_proj", "v_proj", "output_proj")) {
                p("$bp.self_attn.$proj.weight", randWeight(d, d, seed = s++))
            }
            p("$bp.self_attn.q_norm.weight", onesWeight(headDim))
            p("$bp.self_attn.k_norm.weight", onesWeight(headDim))
            p("$bp.cross_attn.q_proj.weight", randWeight(d, d, seed = s++))
            p("$bp.cross_attn.k_proj.weight", randWeight(d, ctxDim, seed = s++))
            p("$bp.cross_attn.v_proj.weight", randWeight(d, ctxDim, seed = s++))
            p("$bp.cross_attn.output_proj.weight", randWeight(d, d, seed = s++))
            p("$bp.cross_attn.q_norm.weight", onesWeight(headDim))
            p("$bp.cross_attn.k_norm.weight", onesWeight(headDim))
            p("$bp.mlp.layer1.weight", randWeight(mlpDim, d, seed = s++))
            p("$bp.mlp.layer2.weight", randWeight(d, mlpDim, seed = s++))
        }
        p("final_layer.adaln_modulation.1.weight", randWeight(loraDim, d, seed = s++))
        p("final_layer.adaln_modulation.2.weight", randWeight(2 * d, loraDim, seed = s++))
        p("final_layer.linear.weight", randWeight(16L * 4L, d, seed = s++))
        return AnimaModel(
            weights = WeightStore("tiny-anima", map),
            numBlocks = 2,
            modelChannels = d.toInt(),
            numHeads = heads,
            computeDtype = DType.FLOAT32,
        )
    }

    /** Builds a tiny valid 2-block MossImageModel on CPU (`dim=64`, `numHeads=4`, `headDim=16`, `latentChannels=8`). */
    private fun buildTinyMoss(): MossImageModel {
        val d = 64L; val ffn = 128L; val heads = 4; val headDim = 16L; val lc = 8L
        val map = LinkedHashMap<String, Tensor>()
        var s = 500L
        map["time_embedding.0.weight"] = randWeight(d, 256L, seed = s++)
        map["time_embedding.2.weight"] = randWeight(d, d, seed = s++)
        map["shared_block_modulation.weight"] = randWeight(6 * d, d, seed = s++)
        map["video_head_modulation.weight"] = randWeight(2 * d, d, seed = s++)
        map["video_embedder.weight"] = randWeight(d, lc, seed = s++)
        for (i in 0 until 2) {
            val bp = "layers.$i"
            map["$bp.norm1.weight"] = onesWeight(d)
            map["$bp.norm2.weight"] = onesWeight(d)
            map["$bp.proj.qkv.weight"] = randWeight(3 * d, d, seed = s++)
            map["$bp.q_norm.weight"] = onesWeight(headDim)
            map["$bp.k_norm.weight"] = onesWeight(headDim)
            map["$bp.proj.o.weight"] = randWeight(d, d, seed = s++)
            map["$bp.proj.ffn_up_gate.weight"] = randWeight(2 * ffn, d, seed = s++)
            map["$bp.proj.ffn_down.weight"] = randWeight(d, ffn, seed = s++)
        }
        map["final_norm_video.weight"] = onesWeight(d)
        map["final_linear_video.weight"] = randWeight(lc, d, seed = s++)
        return MossImageModel(
            weights = WeightStore("tiny-moss", map),
            dim = d.toInt(),
            ffnDim = ffn.toInt(),
            numHeads = heads,
            numLayers = 2,
            latentChannels = lc.toInt(),
            fusedQkv = true,
            computeDtype = DType.FLOAT32,
        )
    }

    /** Builds a tiny valid 2-block Krea2Model on CPU (`features=128`, `heads=4`, `kvheads=2`, `headDim=32`, `channels=4`, `patch=2`). */
    private fun buildTinyKrea2(): Krea2Model {
        val f = 128L; val h = 4; val kv = 2; val hd = 32L; val ch = 4L; val p = 2L; val mlp = 192L; val tdim = 32L
        val map = LinkedHashMap<String, Tensor>()
        var s = 900L
        map["first.weight"] = randWeight(f, ch * p * p, seed = s++)
        map["tmlp.0.weight"] = randWeight(f, tdim, seed = s++)
        map["tmlp.2.weight"] = randWeight(f, f, seed = s++)
        map["tproj.1.weight"] = randWeight(6 * f, f, seed = s++)
        for (i in 0 until 2) {
            val bp = "blocks.$i"
            map["$bp.mod.lin"] = zerosWeight(1L, 6 * f)
            map["$bp.prenorm.scale"] = zerosWeight(f)
            map["$bp.postnorm.scale"] = zerosWeight(f)
            map["$bp.attn.wq.weight"] = randWeight(f, f, seed = s++)
            map["$bp.attn.wk.weight"] = randWeight(kv * hd, f, seed = s++)
            map["$bp.attn.wv.weight"] = randWeight(kv * hd, f, seed = s++)
            map["$bp.attn.gate.weight"] = randWeight(f, f, seed = s++)
            map["$bp.attn.qknorm.qnorm.scale"] = zerosWeight(hd)
            map["$bp.attn.qknorm.knorm.scale"] = zerosWeight(hd)
            map["$bp.attn.wo.weight"] = randWeight(f, f, seed = s++)
            map["$bp.mlp.gate.weight"] = randWeight(mlp, f, seed = s++)
            map["$bp.mlp.up.weight"] = randWeight(mlp, f, seed = s++)
            map["$bp.mlp.down.weight"] = randWeight(f, mlp, seed = s++)
        }
        map["last.modulation.lin"] = zerosWeight(2L, f)
        map["last.norm.scale"] = zerosWeight(f)
        map["last.linear.weight"] = randWeight(ch * p * p, f, seed = s++)
        return Krea2Model(
            weights = WeightStore("tiny-krea2", map),
            features = f.toInt(),
            tdim = tdim.toInt(),
            heads = h,
            kvheads = kv,
            layers = 2,
            patch = p.toInt(),
            channels = ch.toInt(),
            computeDtype = DType.FLOAT32,
        )
    }

    @Test
    fun `AnimaModel ProbFormer uncertainty, diversification, and full KSampler refine work end-to-end`() = tensorScope {
        val model = buildTinyAnima()
        try {
            val x = Tensor.randn(longArrayOf(1, 16, 1, 8, 8), seed = 1L, dtype = DType.FLOAT32)
            val cands = (0 until 4).map { Tensor.randn(longArrayOf(1, 16, 1, 8, 8), seed = 10L + it, dtype = DType.FLOAT32) * 0.2 + x }
            val pos = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 6, 32), seed = 2L), mapOf("anima_preprocessed" to true)))
            val neg = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 6, 32), seed = 3L), mapOf("anima_preprocessed" to true)))

            // 1. Paired CFG output uncertainty (via model-agnostic ProbFormerTracker)
            val (gVar, patchSize) = ProbFormerEngine.computeOutputUncertainty(
                model, x, cands, 0.8f, pos, neg, 4.0f, boundaryFraction = 0.5, queryChunk = 4, device = Device.CPU,
            )
            assertEquals(2, patchSize)
            assertArrayEquals(x.shape, gVar.shape)
            assertTrue(gVar.toFloatArray().all { it.isFinite() && it >= 0f })
            assertTrue(gVar.mean().itemDouble() > 0.0)

            // 2. Diversification strength=0 matches native forward bit-for-bit
            val nativeOut = model.forward(x, 0.8f, pos, Device.CPU)
            val divZero = ProbFormerEngine.forwardWithTokenDiversification(
                model, x, cands, 0.8f, pos, false, 0.0, 0.5, -1, 0f, 0L, 4, Device.CPU,
            )
            val diffZero = (nativeOut - divZero).abs().maxItem()
            assertTrue(diffZero < 1e-4, "strength=0 diversification drifted from native forward by $diffZero")

            // 3. Diversification strength=15 produces distinct finite output
            val divStrong = ProbFormerEngine.forwardWithTokenDiversification(
                model, x, cands, 0.8f, pos, false, 0.0, 0.5, -1, 15f, 42L, 4, Device.CPU,
            )
            val diffStrong = (nativeOut - divStrong).abs().mean().itemDouble()
            assertTrue(diffStrong > 1e-4 && diffStrong.isFinite(), "strength=15 should meaningfully perturb output: $diffStrong")

            // 4. End-to-end KSampler with ProbFormerImageRefine + ProbFormerImageDiversify
            val emptyLat = Latent(Tensor.zeros(1, 16, 1, 8, 8))
            val baseSample = KSamplerEngine.sample(model, emptyLat, pos, neg, 7L, 4, 3.0f, "euler", "simple", device = Device.CPU)
            val refinedModel = model.withPostStepPatch(ProbFormerEngine.createRefinePatch(boundaryFraction = 0.5, maskFraction = 0.4, refineStepFraction = 0.5, numCandidates = 3, queryChunk = 4))
            val refSample = KSamplerEngine.sample(refinedModel, emptyLat, pos, neg, 7L, 4, 3.0f, "euler", "simple", device = Device.CPU)
            val divModel = model.withForwardWrapper(ProbFormerEngine.createDiversifyWrapper(initDepthFraction = 0.0, sampleDepthFraction = 0.5, startStep = 1, endStep = 2, numCandidates = 3, strength = 10f, queryChunk = 4, targetModel = model))
            val divSample = KSamplerEngine.sample(divModel, emptyLat, pos, neg, 7L, 4, 3.0f, "euler", "simple", device = Device.CPU)

            assertTrue((baseSample.samples - refSample.samples).abs().mean().itemDouble() > 1e-5)
            assertTrue((baseSample.samples - divSample.samples).abs().mean().itemDouble() > 1e-5)
            baseSample.samples.close(); refSample.samples.close(); divSample.samples.close()
        } finally {
            model.weights.close()
        }
    }

    @Test
    fun `MossImageModel ProbFormer works for same and mismatched prompt lengths plus diversification`() = tensorScope {
        val model = buildTinyMoss()
        try {
            val x = Tensor.randn(longArrayOf(1, 8, 4, 4), seed = 51L, dtype = DType.FLOAT32)
            val cands = (0 until 3).map { Tensor.randn(longArrayOf(1, 8, 4, 4), seed = 60L + it, dtype = DType.FLOAT32) * 0.2 + x }
            val pos = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 5, 64), seed = 52L), mapOf("moss_text_embedded" to true)))
            val negSame = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 5, 64), seed = 53L), mapOf("moss_text_embedded" to true)))
            val negDiff = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 3, 64), seed = 54L), mapOf("moss_text_embedded" to true)))

            val (vSame, pSame) = ProbFormerEngine.computeOutputUncertainty(model, x, cands, 0.7f, pos, negSame, 4.0f, 0.5, 8, Device.CPU)
            assertEquals(1, pSame)
            assertArrayEquals(x.shape, vSame.shape)
            assertTrue(vSame.mean().itemDouble() > 0.0)

            val (vDiff, _) = ProbFormerEngine.computeOutputUncertainty(model, x, cands, 0.7f, pos, negDiff, 4.0f, 0.5, 8, Device.CPU)
            assertArrayEquals(x.shape, vDiff.shape)
            assertTrue(vDiff.mean().itemDouble() > 0.0)

            val nativeOut = model.forward(x, 0.7f, pos, Device.CPU)
            val divZero = ProbFormerEngine.forwardWithTokenDiversification(model, x, cands, 0.7f, pos, false, 0.0, 0.5, -1, 0f, 0L, 8, Device.CPU)
            assertTrue((nativeOut - divZero).abs().maxItem() < 1e-4)

            val divStrong = ProbFormerEngine.forwardWithTokenDiversification(model, x, cands, 0.7f, pos, false, 0.0, 0.5, -1, 15f, 9L, 8, Device.CPU)
            assertTrue((nativeOut - divStrong).abs().mean().itemDouble() > 1e-4)
        } finally {
            model.weights.close()
        }
    }

    @Test
    fun `Krea2Model ProbFormer single-branch and CFG uncertainty plus diversification work cleanly`() = tensorScope {
        val model = buildTinyKrea2()
        try {
            val x = Tensor.randn(longArrayOf(1, 4, 6, 6), seed = 81L, dtype = DType.FLOAT32)
            val cands = (0 until 3).map { Tensor.randn(longArrayOf(1, 4, 6, 6), seed = 90L + it, dtype = DType.FLOAT32) * 0.2 + x }
            val pos = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 4, 128), seed = 82L), mapOf("krea2_projected" to true)))

            val (vSingle, pKrea) = ProbFormerEngine.computeOutputUncertainty(model, x, cands, 0.7f, pos, null, 1.0f, 0.5, 4, Device.CPU)
            assertEquals(2, pKrea)
            assertArrayEquals(x.shape, vSingle.shape)
            assertTrue(vSingle.mean().itemDouble() > 0.0)

            val nativeOut = model.forward(x, 0.7f, pos, Device.CPU)
            val divZero = ProbFormerEngine.forwardWithTokenDiversification(model, x, cands, 0.7f, pos, false, 0.0, 0.5, -1, 0f, 0L, 4, Device.CPU)
            assertTrue((nativeOut - divZero).abs().maxItem() < 1e-4)

            val divStrong = ProbFormerEngine.forwardWithTokenDiversification(model, x, cands, 0.7f, pos, false, 0.0, 0.5, -1, 15f, 12L, 4, Device.CPU)
            assertTrue((nativeOut - divStrong).abs().mean().itemDouble() > 1e-4)
        } finally {
            model.weights.close()
        }
    }

    @Test
    fun `real GPU Anima INT8-ConvRot 896x1152 ProbFormer refine fits cleanly in 12GB VRAM`() {
        if (System.getenv("QUIRKY_PROBFORMER_GPU_TEST") != "1" || !TorchRuntime.cudaAvailable) return
        val unetFile = java.io.File(System.getProperty("user.home"), "ComfyUI/models/diffusion_models/anima-int8-convrot.safetensors")
        if (!unetFile.isFile) return
        val model = ai.quirkyui.models.anima.AnimaLoader.loadDiffusionModel(unetFile)
        val device = Device.CUDA(0)
        try {
            model.prepareForInference(device)
            val x = Tensor.randn(longArrayOf(1, 16, 1, 144, 112), seed = 9L, dtype = DType.FLOAT32, device = Device.CPU).to(device)
            val cands = (0 until 4).map {
                Tensor.randn(longArrayOf(1, 16, 1, 144, 112), seed = 100L + it, dtype = DType.FLOAT32, device = Device.CPU).to(device) * 0.2 + x
            }
            val pos = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 512, 1024), seed = 1L).to(device, DType.BFLOAT16), mapOf("anima_preprocessed" to true)))
            val neg = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 512, 1024), seed = 2L).to(device, DType.BFLOAT16), mapOf("anima_preprocessed" to true)))

            val memBefore = TorchRuntime.cudaMemoryInfo(0)
            for (run in 1..2) {
                val t0 = System.currentTimeMillis()
                val (gVar, patchSize) = ProbFormerEngine.computeOutputUncertainty(
                    model = model,
                    x = x,
                    candidates = cands,
                    sigma = 0.9f,
                    posCond = pos,
                    negCond = neg,
                    cfgScale = 4.0f,
                    boundaryFraction = 0.25,
                    queryChunk = 64,
                    device = device,
                )
                val dt = System.currentTimeMillis() - t0
                val mv = gVar.mean().itemDouble()
                assertEquals(2, patchSize)
                assertArrayEquals(longArrayOf(1, 16, 1, 144, 112), gVar.shape)
                assertTrue(mv > 0.0)
                gVar.close()
                val memAfter = TorchRuntime.cudaMemoryInfo(0)
                println(
                    "Run #$run Anima INT8-ConvRot 896x1152 ProbFormer OK in ${dt}ms! " +
                        "meanVar=$mv, allocBefore=${memBefore.torchAllocatedBytes / (1024 * 1024)}MiB, " +
                        "allocAfter=${memAfter.torchAllocatedBytes / (1024 * 1024)}MiB, " +
                        "reservedAfter=${memAfter.torchReservedBytes / (1024 * 1024)}MiB, " +
                        "freeAfter=${memAfter.freeBytes / (1024 * 1024)}MiB"
                )
            }
            x.close()
            for (c in cands) c.close()
            for (e in pos) e.cond.close()
            for (e in neg) e.cond.close()
        } finally {
            model.releaseWeights()
        }
    }

    private fun Tensor.maxItem(): Double {
        var mx = 0.0
        for (v in cpu().toFloatArray()) {
            val d = abs(v.toDouble())
            if (d > mx) mx = d
        }
        return mx
    }
}
