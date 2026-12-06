package ai.quirkyui.models.samplers

import ai.quirkyui.core.Conditioning
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.util.concurrent.ConcurrentHashMap

/**
 * Thread-local static GPU timestep carrier active only during [CudaGraphDiffusionModel] warmup & capture.
 * Allows DiT models (`AnimaModel`, `MossImageModel`, `Krea2Model`, etc.) to read the scalar timestep
 * directly from a static GPU tensor (updated via `fillScalarInPlace` before replay) with zero
 * pageable host→GPU `cudaMemcpy` during CUDA Graph capture.
 */
object CudaGraphCaptureContext {
    private val timestepLocal = ThreadLocal<Tensor?>()

    /** Returns an expanded `[rows, 1]` FP32 GPU timestep tensor (optionally scaled by [scale]) if capturing, else null. */
    fun scalarTimestepOnGpu(rows: Int, scale: Double = 1.0): Tensor? {
        val base = timestepLocal.get() ?: return null
        val expanded = base.expand(rows.toLong(), 1L)
        return if (scale == 1.0) expanded else expanded * scale
    }

    internal inline fun <T> withTimestepTensor(t: Tensor?, block: () -> T): T {
        val prev = timestepLocal.get()
        timestepLocal.set(t)
        return try {
            block()
        } finally {
            timestepLocal.set(prev)
        }
    }
}

/**
 * Native LibTorch CUDA Graph wrapper for any GPU-resident [DiffusionModel].
 *
 * - **Preserves** the model's attention backend (`comfy kitchen attention` INT8, cuDNN SDPA, Flash SDPA, AUTO)
 *   and `supportsBatchedCfg` (`B=2` pos+neg in a single graph replay!).
 * - **Zero wasted steps:** call #1 for a `(shape, dtype, condShape, isNegative, attnBackend)` key warms up
 *   the capture stream and returns step 1's real output; call #2 captures the CUDA graph and returns step 2's
 *   real output; calls #3..N replay the entire transformer in a single CUDA driver call!
 * - **Safe automatic fallback:** transparently runs eager `delegate.forward(...)` whenever device is CPU,
 *   weights are streaming via `aimdo` VBAR, dynamic hooks (`TensorDispatchContext`, `TransformerBlockContext`,
 *   `AttentionContext.currentHook`, `ModelOptionsContext`) are active, or capture fails on an incompatible model.
 */
class CudaGraphDiffusionModel(
    val delegate: DiffusionModel,
) : DiffusionModel {
    private val logger = LoggerFactory.getLogger(CudaGraphDiffusionModel::class.java)

    private data class GraphKey(
        val xShape: List<Long>,
        val xDtype: DType,
        val condShape: List<Long>,
        val condDtype: DType,
        val condCount: Int,
        val isNegative: Boolean,
        val backend: AttentionBackend,
        val deviceIndex: Int,
    )

    private class CapturedEntry(
        val graphHandle: Long,
        val staticX: Tensor,
        val staticCond: Tensor,
        val staticTimestep: Tensor, // [1, 1] FLOAT32 on GPU
    ) : AutoCloseable {
        @Volatile var warmedUp: Boolean = false
        @Volatile var captured: Boolean = false
        @Volatile var failed: Boolean = false
        var staticOut: Tensor? = null

        override fun close() {
            staticOut?.let { if (!it.isClosed) it.close() }
            staticOut = null
            if (!staticX.isClosed) staticX.close()
            if (!staticCond.isClosed) staticCond.close()
            if (!staticTimestep.isClosed) staticTimestep.close()
            if (graphHandle != 0L) NativeTorch.cudaGraphDestroy(graphHandle)
        }
    }

    private val graphLock = Any()
    private val entries = ConcurrentHashMap<GraphKey, CapturedEntry>()
    private val failedKeys = ConcurrentHashMap.newKeySet<GraphKey>()

    init {
        delegate.weightStore?.onReleaseDeviceResources { clearGraphs() }
    }

    fun clearGraphs() = synchronized(graphLock) {
        for (e in entries.values) {
            runCatching { e.close() }
        }
        entries.clear()
        failedKeys.clear()
    }

    /** Diagnostics for tests & logging. */
    val capturedGraphCount: Int get() = entries.values.count { it.captured }

    override val name: String get() = "${delegate.name}+CUDAGraph"
    override val latentFormat: LatentFormat get() = delegate.latentFormat
    override val modelSampling: ModelSampling get() = delegate.modelSampling
    override val computeDtype: DType get() = delegate.computeDtype
    override val cfgRescaleMultiplier: Float get() = delegate.cfgRescaleMultiplier
    override val cfgPatch: CfgPatch? get() = delegate.cfgPatch
    override val postCfgPatches: List<PostCfgPatch> get() = delegate.postCfgPatches
    override val postStepPatches: List<PostStepPatch> get() = delegate.postStepPatches
    override val blockPatches: List<BlockPatchEntry> get() = delegate.blockPatches
    override val modelOptions: Map<String, Any?> get() = delegate.modelOptions
    override val weightStore: WeightStore? get() = delegate.weightStore
    override val supportsBatchedCfg: Boolean get() = delegate.supportsBatchedCfg

    override fun prepareForInference(device: Device) = delegate.prepareForInference(device)

    override fun prepareConditioning(cond: Conditioning, device: Device): Conditioning =
        delegate.prepareConditioning(cond, device)

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor =
        forward(x, sigma, cond, device, isNegative = false)

    private fun canUseCudaGraph(cond: Conditioning, device: Device): Boolean {
        if (!device.isCuda || !TorchRuntime.cudaAvailable) return false
        if (cond.size != 1) return false
        if (cond.first().controls.isNotEmpty()) return false
        if (TensorDispatchContext.hasActiveListeners) return false
        if (TransformerBlockContext.hasActiveHook) return false
        if (AttentionContext.currentHook != null) return false
        val ws = delegate.weightStore
        if (ws != null && ws.isStreamingActive) return false
        return true
    }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor {
        if (!canUseCudaGraph(cond, device)) {
            return delegate.forward(x, sigma, cond, device, isNegative)
        }

        val condEntry = cond.first()
        val condOnDev = untrackedScope {
            if (condEntry.cond.device == device && condEntry.cond.dtype == computeDtype) {
                null
            } else {
                condEntry.cond.to(device = device, dtype = computeDtype)
            }
        }
        val condSrc = condOnDev ?: condEntry.cond

        val effectiveBackend = (delegate as? AttentionBackendDiffusionModel)?.attentionBackend ?: AttentionContext.current
        val key = GraphKey(
            xShape = x.shape.toList(),
            xDtype = x.dtype,
            condShape = condSrc.shape.toList(),
            condDtype = condSrc.dtype,
            condCount = cond.size,
            isNegative = isNegative,
            backend = effectiveBackend,
            deviceIndex = device.index,
        )

        if (key in failedKeys) {
            condOnDev?.close()
            return delegate.forward(x, sigma, cond, device, isNegative)
        }

        try {
            synchronized(graphLock) {
                var entry = entries[key]
                val tVal = modelSampling.timestep(sigma).toDouble()

                // Fast path: graph already captured -> copy inputs in place + single driver replay()!
                if (entry != null && entry.captured && entry.staticOut != null) {
                    val xDev = if (x.device == device) null else untrackedScope { x.to(device) }
                    try {
                        entry.staticX.copyFromInPlace(xDev ?: x)
                        entry.staticCond.copyFromInPlace(condSrc)
                        entry.staticTimestep.fillScalarInPlace(tVal)
                        NativeTorch.cudaGraphReplay(entry.graphHandle)
                        return entry.staticOut!!.clone()
                    } finally {
                        xDev?.close()
                    }
                }

                // Allocate static GPU buffers + graph handle on first sight of this shape key
                if (entry == null) {
                    val handle = NativeTorch.cudaGraphCreate()
                    if (handle == 0L) {
                        failedKeys.add(key)
                        return delegate.forward(x, sigma, cond, device, isNegative)
                    }
                    entry = untrackedScope {
                        val sx = (if (x.device == device) x.clone() else x.to(device))
                        val sc = condSrc.clone()
                        val st = Tensor.zeros(1L, 1L, dtype = DType.FLOAT32, device = device)
                        CapturedEntry(handle, sx, sc, st)
                    }
                    entries[key] = entry
                }

                val xDev = if (x.device == device) null else untrackedScope { x.to(device) }
                try {
                    entry.staticX.copyFromInPlace(xDev ?: x)
                    entry.staticCond.copyFromInPlace(condSrc)
                    entry.staticTimestep.fillScalarInPlace(tVal)
                } finally {
                    xDev?.close()
                }
                val staticCondList = listOf(condEntry.copy(cond = entry.staticCond))

                // Call #1: Warmup on capture stream (allocates cuBLAS/cuDNN/CUTLASS workspaces & RoPE caches; returns real output!)
                if (!entry.warmedUp) {
                    NativeTorch.cudaGraphWarmupBegin(entry.graphHandle)
                    val warmOut = try {
                        CudaGraphCaptureContext.withTimestepTensor(entry.staticTimestep) {
                            delegate.forward(entry.staticX, sigma, staticCondList, device, isNegative)
                        }
                    } finally {
                        NativeTorch.cudaGraphWarmupEnd(entry.graphHandle)
                    }
                    entry.warmedUp = true
                    return warmOut
                }

                // Call #2: Capture full forward pass into CUDA Graph and return staticOut.clone()!
                val capturedOut = try {
                    NativeTorch.cudaGraphCaptureBegin(entry.graphHandle)
                    val out = untrackedScope {
                        CudaGraphCaptureContext.withTimestepTensor(entry.staticTimestep) {
                            delegate.forward(entry.staticX, sigma, staticCondList, device, isNegative)
                        }
                    }
                    NativeTorch.cudaGraphCaptureEnd(entry.graphHandle)
                    out
                } catch (e: Throwable) {
                    NativeTorch.cudaGraphCaptureAbort(entry.graphHandle)
                    logger.warn("CUDA Graph capture unavailable for {} ({}): falling back to eager forward", delegate.name, e.message)
                    entries.remove(key)?.let { runCatching { it.close() } }
                    failedKeys.add(key)
                    return delegate.forward(x, sigma, cond, device, isNegative)
                }

                entry.staticOut = capturedOut
                entry.captured = true
                // Capture only records kernels without executing them — replay once so this step produces real output!
                NativeTorch.cudaGraphReplay(entry.graphHandle)
                logger.info(
                    "Captured CUDA Graph for {} (x={}, cond={}, backend={})",
                    delegate.name, key.xShape, key.condShape, key.backend.name,
                )
                return capturedOut.clone()
            }
        } finally {
            condOnDev?.close()
        }
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        CudaGraphDiffusionModel(delegate.withSampling(newSampling))

    override fun withAttentionBackend(backend: AttentionBackend): DiffusionModel =
        CudaGraphDiffusionModel(delegate.withAttentionBackend(backend))

    override fun withCfgRescale(multiplier: Float): DiffusionModel =
        CudaGraphDiffusionModel(delegate.withCfgRescale(multiplier))

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel? =
        delegate.withWeightStore(newWeights, suffix)?.let { CudaGraphDiffusionModel(it) }

    override fun unwrapBaseModel(): DiffusionModel = delegate.unwrapBaseModel()
}

/**
 * GPU-resident TeaCache / FirstBlockCache residual accelerator that preserves `supportsBatchedCfg`
 * (keeping `B=2` batched CFG intact instead of splitting into 2× `B=1` passes) and avoids CPU sync copies!
 */
class ResidualCacheDiffusionModel(
    val delegate: DiffusionModel,
    val thresh: Double,
    val startPct: Float,
    val endPct: Float,
    val maxSkips: Int,
) : DiffusionModel {
    private class CacheSlot {
        var prevX: Tensor? = null
        var prevResidual: Tensor? = null
        var prevSigma: Float = Float.POSITIVE_INFINITY
        var accumDiff: Double = 0.0
        var consecutiveSkips: Int = 0

        fun clear() {
            prevX?.let { if (!it.isClosed) it.close() }
            prevResidual?.let { if (!it.isClosed) it.close() }
            prevX = null
            prevResidual = null
            prevSigma = Float.POSITIVE_INFINITY
            accumDiff = 0.0
            consecutiveSkips = 0
        }
    }

    private val slots = ConcurrentHashMap<Boolean, CacheSlot>()

    init {
        delegate.weightStore?.onReleaseDeviceResources { clearCache() }
    }

    fun clearCache() {
        for (slot in slots.values) slot.clear()
        slots.clear()
    }

    override val name: String get() = "${delegate.name}+TeaCache"
    override val latentFormat: LatentFormat get() = delegate.latentFormat
    override val modelSampling: ModelSampling get() = delegate.modelSampling
    override val computeDtype: DType get() = delegate.computeDtype
    override val cfgRescaleMultiplier: Float get() = delegate.cfgRescaleMultiplier
    override val cfgPatch: CfgPatch? get() = delegate.cfgPatch
    override val postCfgPatches: List<PostCfgPatch> get() = delegate.postCfgPatches
    override val postStepPatches: List<PostStepPatch> get() = delegate.postStepPatches
    override val blockPatches: List<BlockPatchEntry> get() = delegate.blockPatches
    override val modelOptions: Map<String, Any?> get() = delegate.modelOptions
    override val weightStore: WeightStore? get() = delegate.weightStore
    override val supportsBatchedCfg: Boolean get() = delegate.supportsBatchedCfg

    override fun prepareForInference(device: Device) = delegate.prepareForInference(device)
    override fun prepareConditioning(cond: Conditioning, device: Device): Conditioning =
        delegate.prepareConditioning(cond, device)

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor =
        forward(x, sigma, cond, device, isNegative = false)

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor {
        if (thresh <= 0.0 || maxSkips <= 0) {
            return delegate.forward(x, sigma, cond, device, isNegative)
        }
        val slot = slots.computeIfAbsent(isNegative) { CacheSlot() }
        if (slot.prevX != null && (sigma > slot.prevSigma + 1e-5f || !slot.prevX!!.shape.contentEquals(x.shape) || slot.prevX!!.device != device)) {
            slot.clear()
        }

        val sMin = delegate.modelSampling.sigmaMin
        val sMax = delegate.modelSampling.sigmaMax.coerceAtLeast(sMin + 1e-6f)
        val progress = (1f - ((sigma - sMin) / (sMax - sMin))).coerceIn(0f, 1f)
        val inWindow = progress in startPct..endPct
        val prevX = slot.prevX
        val prevRes = slot.prevResidual

        if (inWindow && prevX != null && prevRes != null && !prevX.isClosed && !prevRes.isClosed && slot.consecutiveSkips < maxSkips) {
            val relDiff = tensorScope {
                val xF = x.float32()
                val pF = prevX.float32()
                val num = (xF - pF).abs().mean().itemDouble()
                val den = pF.abs().mean().itemDouble().coerceAtLeast(1e-6)
                num / den
            }
            slot.accumDiff += relDiff
            if (slot.accumDiff < thresh) {
                slot.consecutiveSkips++
                slot.prevSigma = sigma
                return untrackedScope {
                    tensorScope {
                        (x.to(dtype = prevRes.dtype) + prevRes).to(dtype = x.dtype).detachFromScope()
                    }
                }
            }
        }

        val out = delegate.forward(x, sigma, cond, device, isNegative)
        slot.prevX?.let { if (!it.isClosed) it.close() }
        slot.prevResidual?.let { if (!it.isClosed) it.close() }
        // Keep tiny latent residual on GPU in computeDtype (zero GPU->CPU sync stall!)
        val cacheDtype = if (device.isCuda) computeDtype else DType.FLOAT32
        slot.prevX = untrackedScope { x.to(device = device, dtype = cacheDtype) }
        slot.prevResidual = untrackedScope {
            tensorScope {
                (out.to(device = device, dtype = cacheDtype) - x.to(device = device, dtype = cacheDtype)).detachFromScope()
            }
        }
        slot.prevSigma = sigma
        slot.accumDiff = 0.0
        slot.consecutiveSkips = 0
        return out
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        ResidualCacheDiffusionModel(delegate.withSampling(newSampling), thresh, startPct, endPct, maxSkips)

    override fun withAttentionBackend(backend: AttentionBackend): DiffusionModel =
        ResidualCacheDiffusionModel(delegate.withAttentionBackend(backend), thresh, startPct, endPct, maxSkips)

    override fun withCfgRescale(multiplier: Float): DiffusionModel =
        ResidualCacheDiffusionModel(delegate.withCfgRescale(multiplier), thresh, startPct, endPct, maxSkips)

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel? =
        delegate.withWeightStore(newWeights, suffix)?.let { ResidualCacheDiffusionModel(it, thresh, startPct, endPct, maxSkips) }

    override fun unwrapBaseModel(): DiffusionModel = delegate.unwrapBaseModel()
}
