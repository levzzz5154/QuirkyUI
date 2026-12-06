package ai.quirkyui.models.probformer

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min

/**
 * Zero-stack-trace control-flow exception used to abort prefix candidate passes immediately
 * once the target Transformer block boundary has been captured.
 */
private class PrefixCaptureStop : RuntimeException(null, null, false, false)

/**
 * Model-agnostic ProbFormer engine ("Probabilistic Transformers for Generative Models", arXiv:2612.05810)
 * matching `Hleephilip/ProbFormer_public`:
 * - **Image Refinement** (`img_refine.py`, Eq. 8-13)
 * - **Image Diversification** (`img_diversify.py`, Eq. 14)
 * - **Uncertainty Map Visualization** (Fig. 3 & Appendix C.1)
 *
 * Works automatically on any Transformer [DiffusionModel] that emits [TransformerBlockContext.onBoundary]
 * (Anima, MOSS-Image, Krea 2, Microraptor, or future/plugin models) via [ProbFormerTracker]
 * dual-tensor analytical moment propagation — with zero duplicated model code!
 */
object ProbFormerEngine {
    private val logger = LoggerFactory.getLogger(ProbFormerEngine::class.java)

    fun isFlowMatching(sampling: ModelSampling): Boolean =
        sampling is ModelSamplingDiscreteFlow || sampling is ModelSamplingFlux

    private data class PrefixCaptureResult(
        val captured: Tensor?,
        val totalBlocks: Int,
        val boundaryBlock: Int,
        val patchSize: Int,
        val fullOutput: Tensor?,
    )

    /**
     * Runs [model].forward(...) until `completedBlocks >= floor(boundaryFraction * totalBlocks)`,
     * captures a clone of `hidden`, and aborts immediately via [PrefixCaptureStop].
     * If the model never invokes [TransformerBlockContext.onBoundary], runs to completion and returns [fullOutput].
     */
    private fun capturePrefix(
        model: DiffusionModel,
        x: Tensor,
        sigma: Float,
        cond: Conditioning,
        isNegative: Boolean,
        boundaryFraction: Double,
        device: Device,
    ): PrefixCaptureResult {
        var captured: Tensor? = null
        var seenTotal = 0
        var chosenBoundary = 0
        var seenPatch = 1
        val hook = TransformerBlockHook { completed, total, hidden, _, _, patchSize ->
            if (seenTotal == 0) {
                seenTotal = total
                chosenBoundary = floor(boundaryFraction * total).toInt().coerceIn(0, total)
                seenPatch = patchSize
            }
            if (completed >= chosenBoundary) {
                captured = untrackedScope { hidden.clone() }
                throw PrefixCaptureStop()
            }
            hidden
        }
        val fullOut: Tensor? = try {
            TransformerBlockContext.withHook(hook) {
                untrackedScope { model.forward(x, sigma, cond, device, isNegative = isNegative) }
            }
        } catch (_: PrefixCaptureStop) {
            null
        }
        return PrefixCaptureResult(captured, seenTotal, chosenBoundary, seenPatch, fullOut)
    }

    /**
     * Model-agnostic analytical output velocity uncertainty computation (Eq. 10, 15-40).
     * Automatically uses paired CFG `B = 2` cross-covariance propagation whenever safe & batchable,
     * single-branch propagation otherwise, and empirical output-space variance for non-Transformer models.
     *
     * Returns `(guidedVariance [B, C, (T), H, W], patchSize)`.
     */
    fun computeOutputUncertainty(
        model: DiffusionModel,
        x: Tensor,
        candidates: List<Tensor>,
        sigma: Float,
        posCond: Conditioning,
        negCond: Conditioning?,
        cfgScale: Float,
        boundaryFraction: Double,
        queryChunk: Int = 64,
        device: Device,
    ): Pair<Tensor, Int> = tensorScope {
        val baseModel = model.unwrapBaseModel()
        if (device.isCuda) TorchRuntime.emptyCache()
        val hasBatchVram = !device.isCuda || runCatching {
            TorchRuntime.cudaMemoryInfo(device.index).effectiveFreeBytes > 2_000_000_000L
        }.getOrDefault(true)
        val canBatchCfg = negCond != null &&
            hasBatchVram &&
            baseModel.supportsBatchedCfg &&
            x.size(0) == 1L &&
            posCond.size == 1 && negCond.size == 1 &&
            posCond[0].cond.shape.contentEquals(negCond[0].cond.shape) &&
            posCond[0].metadata["control"] == null && negCond[0].metadata["control"] == null &&
            posCond[0].metadata["area"] == null && negCond[0].metadata["area"] == null

        if (canBatchCfg) {
            val batchedCond = listOf(
                ConditioningEntry(
                    cond = Tensor.cat(
                        listOf(
                            posCond[0].cond.to(device = device, dtype = baseModel.computeDtype),
                            negCond!![0].cond.to(device = device, dtype = baseModel.computeDtype),
                        ),
                        dim = 0,
                    ),
                    metadata = posCond[0].metadata,
                )
            )
            var totalBlocks = 0
            var boundaryBlock = 0
            var patchSize = 1
            val stats = PairedWelfordStatistics()
            val fallbackOutputs = ArrayList<Tensor>()
            try {
                for (cand in candidates) {
                    val cand2 = Tensor.cat(listOf(cand, cand), dim = 0)
                    val res = capturePrefix(baseModel, cand2, sigma, batchedCond, false, boundaryFraction, device)
                    if (res.captured != null) {
                        totalBlocks = res.totalBlocks
                        boundaryBlock = res.boundaryBlock
                        patchSize = res.patchSize
                        try {
                            tensorScope {
                                val parts = res.captured.chunk(2, dim = 0)
                                stats.update(parts[0], parts[1])
                            }
                        } finally {
                            res.captured.close()
                        }
                    } else if (res.fullOutput != null) {
                        fallbackOutputs.add(res.fullOutput)
                    }
                }

                if (totalBlocks == 0) {
                    // Non-Transformer fallback: use the full outputs already collected!
                    for (o in fallbackOutputs) {
                        tensorScope {
                            val parts = o.chunk(2, dim = 0)
                            stats.update(parts[0], parts[1])
                        }
                        o.close()
                    }
                    fallbackOutputs.clear()
                    val (vc, vu, cov) = stats.moments()
                    val gv = ProbFormerMoments.guidedVariance(vc, vu, cov, cfgScale.toDouble())
                    keep(gv)
                    return@tensorScope gv to 1
                }

                val (vc0, vu0, cov0) = stats.moments()
                val v0 = Tensor.cat(listOf(vc0, vu0), dim = 0)
                val x2 = Tensor.cat(listOf(x, x), dim = 0)
                if (device.isCuda) TorchRuntime.emptyCache()

                val tracker = ProbFormerTracker(queryChunk = queryChunk)
                var injected = false
                val hook = TransformerBlockHook { completed, _, hidden, _, _, _ ->
                    if (!injected && completed >= boundaryBlock) {
                        injected = true
                        tracker.attach(hidden, v0, cov0)
                        tracker.enabled = true
                    }
                    hidden
                }
                try {
                    val out2 = TensorDispatchContext.withListener(tracker) {
                        TransformerBlockContext.withHook(hook) {
                            baseModel.forward(x2, sigma, batchedCond, device, isNegative = false)
                        }
                    }
                    val vOut = tracker.getVariance(out2)
                        ?: error("ProbFormerTracker lost output variance on '${baseModel.name}'")
                    val covOut = tracker.getCrossCov(out2)
                        ?: Tensor.zeros(1L, *vOut.shape.copyOfRange(1, vOut.shape.size), dtype = DType.FLOAT32, device = device)
                    val gv = ProbFormerMoments.guidedVariance(
                        vOut.slice(0, 0, 1),
                        vOut.slice(0, 1, 2),
                        covOut,
                        cfgScale.toDouble(),
                    )
                    ProbFormerMoments.assertFinite(gv, "${baseModel.name} ProbFormer paired guided variance")
                    keep(gv)
                    return@tensorScope gv to patchSize
                } finally {
                    tracker.close()
                }
            } finally {
                stats.close()
                for (o in fallbackOutputs) if (!o.isClosed) o.close()
            }
        }

        // Single-branch path (CFG == 1, mismatched prompt lengths, or models without batched CFG like Microraptor)
        val (posVar, patchSize) = computeSingleBranchVariance(
            baseModel, x, candidates, sigma, posCond, isNegative = false, boundaryFraction, queryChunk, device,
        )
        val finalVar = if (negCond != null) {
            val (negVar, _) = computeSingleBranchVariance(
                baseModel, x, candidates, sigma, negCond, isNegative = true, boundaryFraction, queryChunk, device,
            )
            val zeroCov = Tensor.zeros(*posVar.shape, dtype = DType.FLOAT32, device = device)
            ProbFormerMoments.guidedVariance(posVar, negVar, zeroCov, cfgScale.toDouble())
        } else {
            posVar
        }
        ProbFormerMoments.assertFinite(finalVar, "${baseModel.name} ProbFormer variance")
        keep(finalVar)
        finalVar to patchSize
    }

    private fun computeSingleBranchVariance(
        model: DiffusionModel,
        x: Tensor,
        candidates: List<Tensor>,
        sigma: Float,
        cond: Conditioning,
        isNegative: Boolean,
        boundaryFraction: Double,
        queryChunk: Int,
        device: Device,
    ): Pair<Tensor, Int> = tensorScope {
        var totalBlocks = 0
        var boundaryBlock = 0
        var patchSize = 1
        val stats = WelfordStatistics()
        val fallbackOutputs = ArrayList<Tensor>()
        try {
            for (cand in candidates) {
                val res = capturePrefix(model, cand, sigma, cond, isNegative, boundaryFraction, device)
                if (res.captured != null) {
                    totalBlocks = res.totalBlocks
                    boundaryBlock = res.boundaryBlock
                    patchSize = res.patchSize
                    try {
                        stats.update(res.captured)
                    } finally {
                        res.captured.close()
                    }
                } else if (res.fullOutput != null) {
                    fallbackOutputs.add(res.fullOutput)
                }
            }

            if (totalBlocks == 0) {
                logger.debug(
                    "Model '{}' emitted no Transformer block boundaries; using output-space empirical candidate variance",
                    model.name,
                )
                for (o in fallbackOutputs) {
                    stats.update(o)
                    o.close()
                }
                fallbackOutputs.clear()
                val emp = stats.variance()
                keep(emp)
                return@tensorScope emp to 1
            }

            val v0 = stats.variance()
            if (device.isCuda) TorchRuntime.emptyCache()
            val tracker = ProbFormerTracker(queryChunk = queryChunk)
            var injected = false
            val hook = TransformerBlockHook { completed, _, hidden, _, _, _ ->
                if (!injected && completed >= boundaryBlock) {
                    injected = true
                    tracker.attach(hidden, v0, null)
                    tracker.enabled = true
                }
                hidden
            }
            try {
                val out = TensorDispatchContext.withListener(tracker) {
                    TransformerBlockContext.withHook(hook) {
                        model.forward(x, sigma, cond, device, isNegative = isNegative)
                    }
                }
                val vOut = tracker.getVariance(out)
                    ?: error("ProbFormerTracker lost output variance on '${model.name}'")
                keep(vOut)
                vOut to patchSize
            } finally {
                tracker.close()
            }
        } finally {
            stats.close()
            for (o in fallbackOutputs) if (!o.isClosed) o.close()
        }
    }

    /**
     * Model-agnostic ProbFormer Token Diversification (Algorithm 2 / Eq. 14).
     * Captures candidate variance at `initDepthFraction`, propagates moments analytically to `sampleBlock`,
     * perturbs only the image token slice `[tokenStart..tokenEnd)`, and lets the model's native forward
     * finish the remaining blocks deterministically!
     */
    fun forwardWithTokenDiversification(
        model: DiffusionModel,
        x: Tensor,
        candidates: List<Tensor>,
        sigma: Float,
        cond: Conditioning,
        isNegative: Boolean,
        initDepthFraction: Double,
        sampleDepthFraction: Double,
        sampleBlockOverride: Int = -1,
        strength: Float,
        tokenSeed: Long,
        queryChunk: Int = 64,
        device: Device,
    ): Tensor = tensorScope {
        val baseModel = model.unwrapBaseModel()
        var totalBlocks = 0
        var initBlock = 0
        val stats = WelfordStatistics()
        try {
            for (cand in candidates) {
                val res = capturePrefix(baseModel, cand, sigma, cond, isNegative, initDepthFraction, device)
                if (res.captured != null) {
                    totalBlocks = res.totalBlocks
                    initBlock = res.boundaryBlock
                    try {
                        stats.update(res.captured)
                    } finally {
                        res.captured.close()
                    }
                } else {
                    res.fullOutput?.close()
                }
            }
            if (totalBlocks == 0) {
                throw UnsupportedOperationException(
                    "ProbFormerImageDiversify requires a Transformer model with block boundaries " +
                        "(Anima, MOSS-Image, Krea 2, or Microraptor); '${baseModel.name}' emitted none."
                )
            }
            val effInit = initBlock.coerceIn(0, totalBlocks - 1)
            val sampleBlock = if (sampleBlockOverride >= 0) {
                sampleBlockOverride.coerceIn(effInit, totalBlocks - 1)
            } else {
                floor(sampleDepthFraction * totalBlocks).toInt().coerceIn(effInit, totalBlocks - 1)
            }

            val v0 = stats.variance()
            if (device.isCuda) TorchRuntime.emptyCache()
            val tracker = ProbFormerTracker(queryChunk = queryChunk)
            var injected = false
            var perturbed = false

            val hook = TransformerBlockHook { completed, _, hidden, tokenStart, tokenEnd, _ ->
                if (!injected && completed >= effInit) {
                    injected = true
                    tracker.attach(hidden, v0, null)
                    tracker.enabled = true
                }
                if (!perturbed && completed >= sampleBlock + 1) {
                    perturbed = true
                    val vFull = tracker.getVariance(hidden)
                    tracker.enabled = false
                    tracker.clearAll()
                    if (vFull != null) {
                        val updated = TensorDispatchContext.withoutListener {
                            perturbImageTokens(hidden, vFull, tokenStart, tokenEnd, strength.toDouble(), tokenSeed, device)
                        }
                        vFull.close()
                        return@TransformerBlockHook updated
                    }
                }
                hidden
            }

            try {
                TensorDispatchContext.withListener(tracker) {
                    TransformerBlockContext.withHook(hook) {
                        baseModel.forward(x, sigma, cond, device, isNegative = isNegative)
                    }
                }
            } finally {
                tracker.close()
            }
        } finally {
            stats.close()
        }
    }

    private fun perturbImageTokens(
        hidden: Tensor,
        variance: Tensor,
        tokenStart: Long,
        tokenEnd: Long,
        strength: Double,
        tokenSeed: Long,
        device: Device,
    ): Tensor = tensorScope {
        val totalLen = if (hidden.ndim >= 2) hidden.size(1) else 0L
        val sliceImageOnly = hidden.ndim == 3 && tokenEnd > tokenStart && (tokenStart > 0L || tokenEnd < totalLen)
        if (!sliceImageOnly) {
            ProbFormerMoments.assertFinite(variance, "ProbFormer diversified token variance")
            if (strength == 0.0) return@tensorScope hidden.clone()
            val eps = ProbFormerNoise.sampleNoise(variance.shape, tokenSeed, device, DType.FLOAT32)
            return@tensorScope (hidden.float32() + variance.sqrt() * eps * strength).to(dtype = hidden.dtype)
        }
        val imgMean = hidden.slice(1, tokenStart, tokenEnd)
        val imgVar = variance.slice(1, tokenStart, tokenEnd)
        ProbFormerMoments.assertFinite(imgVar, "ProbFormer diversified image token variance")
        if (strength == 0.0) return@tensorScope hidden.clone()
        val eps = ProbFormerNoise.sampleNoise(imgVar.shape, tokenSeed, device, DType.FLOAT32)
        val imgPerturbed = (imgMean.float32() + imgVar.sqrt() * eps * strength).to(dtype = hidden.dtype)
        val parts = ArrayList<Tensor>(3)
        if (tokenStart > 0L) parts.add(hidden.slice(1, 0, tokenStart))
        parts.add(imgPerturbed)
        if (tokenEnd < totalLen) parts.add(hidden.slice(1, tokenEnd, totalLen))
        if (parts.size == 1) parts[0] else Tensor.cat(parts, dim = 1)
    }

    // ==================== High-Level ComfyUI / QuirkyUI Node Patches ====================

    /**
     * Creates a `MODEL` post-step patch implementing ProbFormer Image Refinement (Eq. 8-13).
     */
    fun createRefinePatch(
        boundaryFraction: Double = 0.25,
        maskFraction: Double = 0.4,
        refineStepFraction: Double = 0.1,
        numCandidates: Int = 4,
        strength: Double = 1.0,
        resolution: String = "patch",
        queryChunk: Int = 64,
    ): PostStepPatch {
        require(boundaryFraction in 0.0..<1.0) { "boundary_fraction must be in [0, 1), got $boundaryFraction" }
        require(maskFraction > 0.0 && maskFraction <= 1.0) { "mask_fraction must be in (0, 1], got $maskFraction" }
        require(numCandidates >= 2) { "num_candidates must be >= 2, got $numCandidates" }

        return { ctx ->
            val maxStep = min(ceil(refineStepFraction * ctx.totalSteps).toInt(), ctx.totalSteps - 1)
            if (ctx.stepIndex >= maxStep || ctx.sigmaNext <= 1e-6f || strength <= 0.0) {
                ctx.latent
            } else {
                refineStep(ctx, boundaryFraction, maskFraction, numCandidates, strength, resolution, queryChunk)
            }
        }
    }

    private fun refineStep(
        ctx: PostStepPatchContext,
        boundaryFraction: Double,
        maskFraction: Double,
        numCandidates: Int,
        strength: Double,
        resolution: String,
        queryChunk: Int,
    ): Tensor = tensorScope {
        val latent = ctx.latent
        val sigma = ctx.sigmaNext
        val sampling = ctx.model.modelSampling
        val isFlow = isFlowMatching(sampling)

        // 1. Clean latent estimate x̂_0 (Eq. 8)
        val center = ctx.predictDenoisedFn(latent, sigma, ctx.stepIndex + 1, ctx.totalSteps).float32()

        // 2. Construct K perturbed candidates around x̂_0 (Eq. 9)
        val candidates = ArrayList<Tensor>(numCandidates)
        for (k in 0 until numCandidates) {
            val cSeed = ProbFormerNoise.auxiliarySeed(ctx.seed, ctx.stepIndex, 0, "statistics", k)
            val eps = ProbFormerNoise.sampleNoise(latent.shape, cSeed, ctx.device, DType.FLOAT32)
            val cand = sampling.noiseScaling(sigma, eps, center, maxDenoise = false).to(dtype = latent.dtype)
            candidates.add(cand)
        }

        // 3. Model-agnostic analytical moment propagation
        val modelIn = sampling.calculateInput(sigma, latent)
        val modelCands = candidates.map { sampling.calculateInput(sigma, it) }
        val (guidedVar, patchSize) = computeOutputUncertainty(
            model = ctx.model,
            x = modelIn,
            candidates = modelCands,
            sigma = sigma,
            posCond = ctx.positive,
            negCond = ctx.negative,
            cfgScale = ctx.cfgScale,
            boundaryFraction = boundaryFraction,
            queryChunk = queryChunk,
            device = ctx.device,
        )

        // 4. Spatial uncertainty score + top-k binary mask (Eq. 11-12)
        val score = ProbFormerMoments.outputUncertaintyScore(guidedVar, patchSize, resolution)
        val patchMask = ProbFormerMoments.topMask(score, maskFraction)
        val latentMask = ProbFormerMoments.expandPatchMaskToLatent(
            patchMask = patchMask,
            patchSize = patchSize,
            targetH = latent.size(-2),
            targetW = latent.size(-1),
        )

        // 5. Independent correction proposal x̃_sigma -> x̂_0^ref (Eq. 13)
        val corrSeed = ProbFormerNoise.auxiliarySeed(ctx.seed, ctx.stepIndex, 0, "correction", 0)
        val corrEps = ProbFormerNoise.sampleNoise(latent.shape, corrSeed, ctx.device, DType.FLOAT32)
        val noisyProposal = sampling.noiseScaling(sigma, corrEps, center, maxDenoise = false).to(dtype = latent.dtype)
        val proposal = ctx.predictDenoisedFn(noisyProposal, sigma, ctx.stepIndex + 1, ctx.totalSteps).float32()

        // 6. Masked clean-component update (Eq. 13)
        ProbFormerMoments.injectCleanUpdate(
            latent = latent,
            center = center,
            proposal = proposal,
            sigma = sigma.toDouble(),
            maskBHW = latentMask,
            strength = strength,
            isFlowMatching = isFlow,
        )
    }

    /**
     * Creates a `MODEL` forward wrapper implementing ProbFormer Image Diversification (Eq. 14).
     */
    fun createDiversifyWrapper(
        initDepthFraction: Double = 0.1,
        sampleDepthFraction: Double = 0.5,
        sampleBlockOverride: Int = -1,
        startStep: Int = 1,
        endStep: Int = 3,
        numCandidates: Int = 4,
        strength: Float = 15.0f,
        tokenSeed: Long = 0L,
        candidateSeed: Long = 0L,
        mixSamplerSeed: Boolean = false,
        applyToUncond: Boolean = false,
        queryChunk: Int = 64,
        targetModel: DiffusionModel,
    ): ForwardWrapper {
        require(initDepthFraction in 0.0..<1.0) { "init_depth_fraction must be in [0, 1)" }
        require(sampleDepthFraction in 0.0..<1.0) { "sample_depth_fraction must be in [0, 1)" }
        require(numCandidates >= 2) { "num_candidates must be >= 2" }

        val reentrant = ThreadLocal.withInitial { false }

        return wrapper@{ x, sigma, cond, device, isNegative, next ->
            if (reentrant.get()) {
                return@wrapper next(x, sigma, cond, device, isNegative)
            }
            val stepState = SamplingStepContext.current
            if (stepState == null ||
                stepState.stepIndex < startStep ||
                stepState.stepIndex > endStep ||
                strength <= 0f ||
                (isNegative && !applyToUncond)
            ) {
                return@wrapper next(x, sigma, cond, device, isNegative)
            }

            reentrant.set(true)
            try {
                tensorScope {
                    val sampling = targetModel.modelSampling
                    val nativePred = next(x, sigma, cond, device, isNegative).float32()
                    val center = sampling.calculateDenoised(sigma, nativePred, x.float32())

                    val candidates = ArrayList<Tensor>(numCandidates)
                    for (k in 0 until numCandidates) {
                        val cSeed = ProbFormerNoise.auxiliarySeed(
                            candidateSeed xor stepState.seed,
                            stepState.stepIndex,
                            if (isNegative) 1 else 0,
                            "diversity-statistics",
                            k,
                        )
                        val eps = ProbFormerNoise.sampleNoise(x.shape, cSeed, device, DType.FLOAT32)
                        val cand = sampling.noiseScaling(sigma, eps, center, maxDenoise = false).to(dtype = x.dtype)
                        candidates.add(cand)
                    }

                    val baseTokSeed = if (mixSamplerSeed) tokenSeed xor stepState.seed else tokenSeed
                    val effTokenSeed = if (stepState.stepIndex == startStep) {
                        baseTokSeed
                    } else {
                        ProbFormerNoise.auxiliarySeed(baseTokSeed, stepState.stepIndex, 0, "diversity-token", 0)
                    }

                    forwardWithTokenDiversification(
                        model = targetModel,
                        x = x,
                        candidates = candidates,
                        sigma = sigma,
                        cond = cond,
                        isNegative = isNegative,
                        initDepthFraction = initDepthFraction,
                        sampleDepthFraction = sampleDepthFraction,
                        sampleBlockOverride = sampleBlockOverride,
                        strength = strength,
                        tokenSeed = effTokenSeed,
                        queryChunk = queryChunk,
                        device = device,
                    )
                }
            } finally {
                reentrant.set(false)
            }
        }
    }

    /**
     * Standalone uncertainty map computation (Fig. 3 & Appendix C.1) for inspection / mask workflows.
     */
    fun computeUncertaintyVisualization(
        model: DiffusionModel,
        latentSamples: Tensor,
        positive: Conditioning,
        negative: Conditioning?,
        stepPercent: Float,
        cfgScale: Float,
        seed: Long,
        boundaryFraction: Double,
        maskFraction: Double,
        numCandidates: Int,
        resolution: String,
        queryChunk: Int,
        device: Device,
    ): Triple<Tensor, Tensor, Tensor> {
        model.prepareForInference(device)
        val posReady = model.prepareConditioning(positive, device)
        val hasCfg = negative != null && abs(cfgScale - 1.0f) >= 1e-4f
        val negReady = if (hasCfg) model.prepareConditioning(negative!!, device) else null

        val inputCondSet = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Tensor, Boolean>()).apply {
            for (e in positive) add(e.cond)
            if (negative != null) for (e in negative) add(e.cond)
        }
        val ownedPrepared = ArrayList<Tensor>()
        for (e in posReady) if (e.cond !in inputCondSet) ownedPrepared.add(e.cond)
        if (negReady != null) for (e in negReady) if (e.cond !in inputCondSet) ownedPrepared.add(e.cond)

        val sampling = model.modelSampling
        val sigma = sampling.percentToSigma(stepPercent).coerceIn(1e-4f, 1.0f)

        return try {
            untrackedScope {
                tensorScope {
                    val fixed = model.latentFormat.fixEmptyLatent(latentSamples)
                    val latentProc = model.latentFormat.processIn(fixed.float32().to(device))
                    val initNoise = ProbFormerNoise.sampleNoise(latentProc.shape, seed, device, DType.FLOAT32)
                    val noisy = sampling.noiseScaling(sigma, initNoise, latentProc, maxDenoise = false)

                    val modelIn = sampling.calculateInput(sigma, noisy)
                    val posOut = model.forward(modelIn, sigma, posReady, device, isNegative = false).float32()
                    val posDen = sampling.calculateDenoised(sigma, posOut, noisy)
                    val center = if (negReady != null) {
                        val negOut = model.forward(modelIn, sigma, negReady, device, isNegative = true).float32()
                        val negDen = sampling.calculateDenoised(sigma, negOut, noisy)
                        negDen + (posDen - negDen) * cfgScale.toDouble()
                    } else {
                        posDen
                    }

                    val candidates = ArrayList<Tensor>(numCandidates)
                    for (k in 0 until numCandidates) {
                        val cSeed = ProbFormerNoise.auxiliarySeed(seed, 0, 0, "statistics", k)
                        val eps = ProbFormerNoise.sampleNoise(noisy.shape, cSeed, device, DType.FLOAT32)
                        candidates.add(sampling.noiseScaling(sigma, eps, center, maxDenoise = false))
                    }

                    val (guidedVar, patchSize) = computeOutputUncertainty(
                        model = model,
                        x = modelIn,
                        candidates = candidates.map { sampling.calculateInput(sigma, it) },
                        sigma = sigma,
                        posCond = posReady,
                        negCond = negReady,
                        cfgScale = cfgScale,
                        boundaryFraction = boundaryFraction,
                        queryChunk = queryChunk,
                        device = device,
                    )

                    val score = ProbFormerMoments.outputUncertaintyScore(guidedVar, patchSize, resolution)
                    val patchMask = ProbFormerMoments.topMask(score, maskFraction)
                    val latentMask = ProbFormerMoments.expandPatchMaskToLatent(
                        patchMask, patchSize, noisy.size(-2), noisy.size(-1),
                    )
                    val scoreLatent = if (score.size(1) != noisy.size(-2) || score.size(2) != noisy.size(-1)) {
                        score.unsqueeze(1).interpolate2d(noisy.size(-2), noisy.size(-1), mode = "nearest").squeeze(1)
                    } else score

                    val (heatmap, normScore) = ProbFormerMoments.renderUncertaintyHeatmap(scoreLatent)
                    Triple(heatmap.cpu(), latentMask.cpu(), normScore.cpu())
                }
            }
        } finally {
            for (t in ownedPrepared) if (!t.isClosed) t.close()
        }
    }
}
