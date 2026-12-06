package ai.quirkyui.models.probformer

import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*
import java.nio.ByteBuffer
import java.security.MessageDigest
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Single-branch probabilistic token state `h̃ ~ N(mean, Diag(variance))` (ProbFormer Eq. 1).
 * [mean] is always kept at the model's native compute dtype (re-anchored per block);
 * [variance] is always kept in FP32 and non-negative.
 */
data class MomentState(
    val mean: Tensor,
    val variance: Tensor,
) {
    fun keepIn(scope: TensorScope): MomentState {
        scope.keep(mean)
        scope.keep(variance)
        return this
    }

    fun releaseIn(scope: TensorScope) {
        scope.release(mean)
        scope.release(variance)
    }

    fun close() {
        if (!mean.isClosed) mean.close()
        if (!variance.isClosed) variance.close()
    }
}

/**
 * Paired CFG probabilistic token state retaining coordinate-wise cross-covariance `crossCov`
 * between conditional and unconditional branches (ProbFormer Appendix A, Eq. 36-40).
 */
data class PairedMomentState(
    val condMean: Tensor,
    val condVar: Tensor,
    val uncondMean: Tensor,
    val uncondVar: Tensor,
    val crossCov: Tensor,
) {
    fun keepIn(scope: TensorScope): PairedMomentState {
        scope.keep(condMean)
        scope.keep(condVar)
        scope.keep(uncondMean)
        scope.keep(uncondVar)
        scope.keep(crossCov)
        return this
    }

    fun releaseIn(scope: TensorScope) {
        scope.release(condMean)
        scope.release(condVar)
        scope.release(uncondMean)
        scope.release(uncondVar)
        scope.release(crossCov)
    }

    fun close() {
        if (!condMean.isClosed) condMean.close()
        if (!condVar.isClosed) condVar.close()
        if (!uncondMean.isClosed) uncondMean.close()
        if (!uncondVar.isClosed) uncondVar.close()
        if (!crossCov.isClosed) crossCov.close()
    }
}

/**
 * Deterministic SHA-256 keyed auxiliary RNG matching `probformer/moments/noise.py`.
 * Uses a dedicated CPU generator so auxiliary candidates never mutate the sampler's main RNG.
 */
object ProbFormerNoise {
    fun auxiliarySeed(seed: Long, step: Int, inner: Int, kind: String, index: Int = 0): Long {
        val key = "probformer-v1:$seed:$step:$inner:$kind:$index"
        val digest = MessageDigest.getInstance("SHA-256").digest(key.toByteArray(Charsets.UTF_8))
        val raw = ByteBuffer.wrap(digest, 0, 8).long
        return raw and Long.MAX_VALUE
    }

    fun sampleNoise(shape: LongArray, seed: Long, device: Device, dtype: DType = DType.FLOAT32): Tensor = tensorScope {
        Tensor.randn(shape, seed = seed, dtype = DType.FLOAT32, device = Device.CPU)
            .to(device = device, dtype = dtype)
    }
}

/**
 * Single-branch online Welford variance accumulator across `K` candidates (ProbFormer Eq. 10).
 */
class WelfordStatistics : AutoCloseable {
    var count: Int = 0
        private set
    private var mean: Tensor? = null
    private var m2: Tensor? = null

    fun update(value: Tensor) {
        val v = untrackedScope { value.float32() }
        count += 1
        val curMean = mean
        if (curMean == null) {
            mean = v
            m2 = untrackedScope { Tensor.zeros(*v.shape, dtype = DType.FLOAT32, device = v.device) }
            return
        }
        val (nextMean, nextM2) = untrackedScope {
            tensorScope {
                val delta = v - curMean
                val nm = curMean + delta / count.toDouble()
                val residual = v - nm
                val nm2 = m2!! + delta * residual
                nm to nm2
            }
        }
        v.close()
        curMean.close()
        m2!!.close()
        mean = nextMean
        m2 = nextM2
    }

    fun variance(): Tensor {
        require(count >= 2) { "ProbFormer requires at least 2 candidates, got $count" }
        val result = tensorScope {
            ProbFormerMoments.clampVar(m2!! / (count - 1).toDouble())
        }
        ProbFormerMoments.assertFinite(result, "ProbFormer candidate variance")
        return result
    }

    override fun close() {
        mean?.let { if (!it.isClosed) it.close() }
        m2?.let { if (!it.isClosed) it.close() }
        mean = null
        m2 = null
    }
}

/**
 * Paired CFG online Welford variance + cross-covariance accumulator (ProbFormer Eq. 37).
 * Expects separate `(cond, uncond)` candidate tensors of identical shape `[1, ...]`.
 */
class PairedWelfordStatistics : AutoCloseable {
    var count: Int = 0
        private set
    private var meanC: Tensor? = null
    private var meanU: Tensor? = null
    private var m2C: Tensor? = null
    private var m2U: Tensor? = null
    private var coM2: Tensor? = null

    fun update(cond: Tensor, uncond: Tensor) {
        val c = untrackedScope { cond.float32() }
        val u = untrackedScope { uncond.float32() }
        count += 1
        val mc = meanC
        if (mc == null) {
            meanC = c
            meanU = u
            m2C = untrackedScope { Tensor.zeros(*c.shape, dtype = DType.FLOAT32, device = c.device) }
            m2U = untrackedScope { Tensor.zeros(*u.shape, dtype = DType.FLOAT32, device = u.device) }
            coM2 = untrackedScope { Tensor.zeros(*c.shape, dtype = DType.FLOAT32, device = c.device) }
            return
        }
        val mu = meanU!!
        val results = untrackedScope {
            tensorScope {
                val dc = c - mc
                val du = u - mu
                val nmc = mc + dc / count.toDouble()
                val nmu = mu + du / count.toDouble()
                val rc = c - nmc
                val ru = u - nmu
                val nm2c = m2C!! + dc * rc
                val nm2u = m2U!! + du * ru
                val nco = coM2!! + (dc * ru + du * rc) * 0.5
                listOf(nmc, nmu, nm2c, nm2u, nco)
            }
        }
        c.close(); u.close()
        mc.close(); mu.close()
        m2C!!.close(); m2U!!.close(); coM2!!.close()
        meanC = results[0]
        meanU = results[1]
        m2C = results[2]
        m2U = results[3]
        coM2 = results[4]
    }

    /** Returns `(condVar, uncondVar, crossCov)` in FP32, tracked by the caller's current [TensorScope]. */
    fun moments(): Triple<Tensor, Tensor, Tensor> {
        require(count >= 2) { "ProbFormer requires at least 2 candidates, got $count" }
        val inv = 1.0 / (count - 1).toDouble()
        val (vc, vu, cov) = tensorScope {
            val vCond = ProbFormerMoments.clampVar(m2C!! * inv)
            val vUnc = ProbFormerMoments.clampVar(m2U!! * inv)
            val c = ProbFormerMoments.clampCov(coM2!! * inv, vCond, vUnc)
            Triple(vCond, vUnc, c)
        }
        ProbFormerMoments.assertFinite(vc, "ProbFormer cond candidate variance")
        ProbFormerMoments.assertFinite(vu, "ProbFormer uncond candidate variance")
        return Triple(vc, vu, cov)
    }

    override fun close() {
        meanC?.let { if (!it.isClosed) it.close() }
        meanU?.let { if (!it.isClosed) it.close() }
        m2C?.let { if (!it.isClosed) it.close() }
        m2U?.let { if (!it.isClosed) it.close() }
        coM2?.let { if (!it.isClosed) it.close() }
        meanC = null; meanU = null; m2C = null; m2U = null; coM2 = null
    }
}

/**
 * First-order analytical diagonal moment propagation rules for ProbFormer
 * ("Probabilistic Transformers for Generative Models", arXiv:2612.05810, Appendix A).
 *
 * Supports:
 * - Dense BF16/FP16/FP32, INT8 W8A8, INT8 ConvRot (exact Hadamard group-mean closure),
 *   FP8 E4M3FN/E5M2, GGUF quantized weights, and runtime LoRA adapters via tiled `W^2` matmuls
 * - LayerNorm, RMSNorm (weighted, affine-free, and zero-centered `1 + scale`), AdaLN / AdaRMSNorm
 * - GELU (exact erf & tanh approx), SiLU, Sigmoid, SwiGLU, SiTU, and Sigmoid-Gated products
 * - Split-half RoPE (Anima / MOSS / Microraptor) & adjacent-pair RoPE (Flux / Krea 2)
 * - Query-chunked & head-chunked self-attention, joint attention, GQA, and cross-attention
 * - Paired CFG covariance propagation & guided variance cancellation (Eq. 40)
 * - Patch/latent uncertainty scoring, top-k masking, Eq. 13 clean updates, and Appendix C.1 heatmaps
 */
object ProbFormerMoments {
    private const val DEFAULT_TILE_BYTES = 16L * 1024L * 1024L // 16 MiB row tile cap
    private const val CHUNK_ELEM_LIMIT = 4_000_000L // ~16 MiB in FP32 per token chunk
    private val SQRT_2_OVER_PI = sqrt(2.0 / PI)
    private val INV_SQRT_2PI = 1.0 / sqrt(2.0 * PI)
    private val INV_SQRT_2 = 1.0 / sqrt(2.0)

    fun assertFinite(tensor: Tensor, label: String) {
        val sum = tensorScope { tensor.float32().abs().sum().itemDouble() }
        if (!sum.isFinite()) {
            throw ArithmeticException("Non-finite tensor detected in $label")
        }
    }

    /** Clamps variance to non-negative FP32 (`_var` in `diagonal.py`). */
    fun clampVar(value: Tensor): Tensor = tensorScope {
        value.float32().clamp(min = 0.0)
    }

    /**
     * Exact Cauchy-Schwarz clamping `clamp(cov, -bound, +bound)` where `bound = sqrt(va) * sqrt(vb)`,
     * computed elementwise on GPU using `0.5 * (|c + b| - |c - b|)`.
     * Automatically row-chunks tensors exceeding [CHUNK_ELEM_LIMIT] elements to cap peak VRAM.
     */
    fun clampCov(value: Tensor, va: Tensor, vb: Tensor): Tensor = tensorScope {
        val total = value.numel
        if (total <= CHUNK_ELEM_LIMIT) {
            val c = value.float32()
            val bound = va.float32().clamp(min = 0.0).sqrt() * vb.float32().clamp(min = 0.0).sqrt()
            return@tensorScope ((c + bound).abs() - (c - bound).abs()) * 0.5
        }
        val origShape = value.shape
        val cFlat = value.reshape(total)
        val vaFlat = va.reshape(total)
        val vbFlat = vb.reshape(total)
        val parts = ArrayList<Tensor>()
        var start = 0L
        while (start < total) {
            val stop = min(total, start + CHUNK_ELEM_LIMIT)
            val part = tensorScope {
                val c = cFlat.slice(0, start, stop).float32()
                val bound = vaFlat.slice(0, start, stop).float32().clamp(min = 0.0).sqrt() *
                    vbFlat.slice(0, start, stop).float32().clamp(min = 0.0).sqrt()
                ((c + bound).abs() - (c - bound).abs()) * 0.5
            }
            parts.add(part)
            start = stop
        }
        Tensor.cat(parts, dim = 0).reshape(*origShape)
    }

    /**
     * Exact orthogonal Hadamard variance transform: for ConvRot block size `g`,
     * every entry of `H_g` satisfies `H_{ij}^2 = 1/g`, so `H_g^{\odot 2} v` equals
     * the per-group channel mean replicated across each group of size `g`.
     */
    fun groupMeanLastDim(tensor: Tensor, groupSize: Int): Tensor = tensorScope {
        val width = tensor.size(-1).toInt()
        if (groupSize <= 1 || width < groupSize || width % groupSize != 0) {
            return@tensorScope tensor.float32()
        }
        val origShape = tensor.shape
        val totalRows = tensor.numel / width.toLong()
        val chunkRows = max(1L, CHUNK_ELEM_LIMIT / width.toLong())
        if (totalRows <= chunkRows) {
            val prefixDims = LongArray(origShape.size + 1)
            for (i in 0 until origShape.size - 1) prefixDims[i] = origShape[i]
            prefixDims[origShape.size - 1] = (width / groupSize).toLong()
            prefixDims[origShape.size] = groupSize.toLong()
            val reshaped = tensor.float32().reshape(*prefixDims)
            val meaned = reshaped.mean(longArrayOf(origShape.size.toLong()), keepDim = true)
            return@tensorScope meaned.expand(*prefixDims).contiguous().reshape(*origShape)
        }
        val flat = tensor.reshape(totalRows, width.toLong())
        val groups = (width / groupSize).toLong()
        val parts = ArrayList<Tensor>()
        var r = 0L
        while (r < totalRows) {
            val stop = min(totalRows, r + chunkRows)
            val rows = stop - r
            val part = tensorScope {
                val sl = flat.slice(0, r, stop).float32().reshape(rows, groups, groupSize.toLong())
                sl.mean(longArrayOf(2L), keepDim = true).expand(rows, groups, groupSize.toLong()).contiguous().reshape(rows, width.toLong())
            }
            parts.add(part)
            r = stop
        }
        Tensor.cat(parts, dim = 0).reshape(*origShape)
    }

    // ==================== Linear Propagation (Tiled W^2 for Dense / INT8 / ConvRot / FP8 / GGUF / LoRA) ====================

    /**
     * Applies `x @ (W^2)^T` in bounded row tiles for one or more FP32 inputs (e.g. `[v]` or `[vc, vu, cov]`).
     * Computing each `W^2` tile once and reusing it across all inputs gives a ~3x speedup for paired CFG!
     */
    private fun linearSqWeightBatch(
        weights: WeightStore,
        layerPrefix: String,
        inputs: List<Tensor>,
        device: Device,
        tileBytes: Long = DEFAULT_TILE_BYTES,
    ): List<Tensor> = tensorScope {
        val wKey = "$layerPrefix.weight"
        val w = weights[wKey]
        val ggufSpec = weights.ggufQuantSpecs[wKey]

        val outFeatures: Long
        val inFeatures: Long
        val fullDequantW: Tensor?
        val isInt8: Boolean
        val useConvrot: Boolean
        val convrotGroup: Int
        val wScale: Tensor?

        if (ggufSpec != null && w.dtype == DType.UINT8 && ggufSpec.logicalShape.size == 2) {
            outFeatures = ggufSpec.logicalShape[0]
            inFeatures = ggufSpec.logicalShape[1]
            val wDev = if (w.device == device) w else w.to(device = device)
            fullDequantW = Tensor.ggufDequantize(wDev, ggufSpec.ggmlTypeId, ggufSpec.logicalShape, DType.FLOAT32)
            isInt8 = false
            useConvrot = false
            convrotGroup = 0
            wScale = null
        } else if (w.dtype == DType.INT8) {
            outFeatures = w.size(0)
            inFeatures = w.size(1)
            fullDequantW = null
            isInt8 = true
            val qCfg = weights.quantConfigs[layerPrefix]
            useConvrot = qCfg?.convrot ?: true
            convrotGroup = qCfg?.convrotGroupSize ?: 256
            wScale = weights.opt("$layerPrefix.weight_scale")
                ?: error("Missing '$layerPrefix.weight_scale' for INT8 weight '$wKey'")
        } else if (w.dtype == DType.FLOAT8_E4M3FN || w.dtype == DType.FLOAT8_E5M2) {
            outFeatures = w.size(0)
            inFeatures = w.size(1)
            fullDequantW = null
            isInt8 = false
            useConvrot = false
            convrotGroup = 0
            wScale = weights.opt("$layerPrefix.weight_scale") ?: weights.opt("$layerPrefix.scale_weight")
        } else {
            outFeatures = w.size(0)
            inFeatures = w.size(1)
            fullDequantW = null
            isInt8 = false
            useConvrot = false
            convrotGroup = 0
            wScale = null
        }

        val wScaleDev = wScale?.let { if (it.device == device && it.dtype == DType.FLOAT32) it else it.to(device = device, dtype = DType.FLOAT32) }
        val wScaleRow = if (wScaleDev != null && wScaleDev.numel == outFeatures) wScaleDev.reshape(outFeatures, 1L) else wScaleDev

        val origShape = inputs[0].shape
        val outShape = origShape.copyOf().also { it[it.lastIndex] = outFeatures }
        val totalRows = inputs[0].numel / inFeatures
        val rowChunk = max(1L, CHUNK_ELEM_LIMIT / max(inFeatures, outFeatures))
        val tileRows = max(1L, tileBytes / max(1L, inFeatures * 4L))

        val flatInputs = inputs.map { it.reshape(totalRows, inFeatures) }
        val rowOuts = List(inputs.size) { ArrayList<Tensor>() }

        var rStart = 0L
        while (rStart < totalRows) {
            val rStop = min(totalRows, rStart + rowChunk)
            val chunkRes = tensorScope {
                val effChunk = flatInputs.map { inp ->
                    val sl = inp.slice(0, rStart, rStop)
                    val f32 = if (sl.dtype == DType.FLOAT32 && sl.device == device) sl else sl.to(device = device, dtype = DType.FLOAT32)
                    if (isInt8 && useConvrot && convrotGroup > 0) groupMeanLastDim(f32, convrotGroup) else f32
                }
                val accChunks = List(effChunk.size) { ArrayList<Tensor>() }
                var start = 0L
                while (start < outFeatures) {
                    val stop = min(outFeatures, start + tileRows)
                    val tileOuts = tensorScope {
                        val wTile: Tensor = if (fullDequantW != null) {
                            fullDequantW.slice(0, start, stop)
                        } else {
                            val raw = w.slice(0, start, stop).to(device = device, dtype = DType.FLOAT32)
                            if (wScaleRow != null) {
                                val sTile = if (wScaleRow.numel == 1L) wScaleRow else wScaleRow.slice(0, start, stop)
                                raw * sTile
                            } else raw
                        }
                        val wSq = wTile * wTile
                        effChunk.map { inp -> inp.linear(wSq) }
                    }
                    for (i in tileOuts.indices) accChunks[i].add(tileOuts[i])
                    start = stop
                }
                accChunks.map { chunks ->
                    if (chunks.size == 1) chunks[0] else Tensor.cat(chunks, dim = -1)
                }
            }
            for (i in chunkRes.indices) rowOuts[i].add(chunkRes[i])
            rStart = rStop
        }

        val baseResults = rowOuts.map { chunks ->
            (if (chunks.size == 1) chunks[0] else Tensor.cat(chunks, dim = 0)).reshape(*outShape)
        }.toMutableList()

        // Optional runtime LoRA/LyCORIS adapters (independent branch closure)
        val adapters = weights.loraAdapters[layerPrefix]
        if (!adapters.isNullOrEmpty()) {
            val rawInputs = inputs.map { inp ->
                if (inp.dtype == DType.FLOAT32 && inp.device == device) inp else inp.to(device = device, dtype = DType.FLOAT32)
            }
            for (adapter in adapters) {
                val s2 = adapter.scale.toDouble() * adapter.scale.toDouble()
                when {
                    adapter.down != null && adapter.up != null -> {
                        val dSq = adapter.down.to(device = device, dtype = DType.FLOAT32).let { it * it }
                        val uSq = adapter.up.to(device = device, dtype = DType.FLOAT32).let { it * it }
                        for (i in rawInputs.indices) {
                            val delta = rawInputs[i].linear(dSq).linear(uSq) * s2
                            baseResults[i] = baseResults[i] + delta
                        }
                    }
                    adapter.deltaWeight != null -> {
                        val dwSq = adapter.deltaWeight.to(device = device, dtype = DType.FLOAT32).let { it * it }
                        for (i in rawInputs.indices) {
                            val delta = rawInputs[i].linear(dwSq) * s2
                            baseResults[i] = baseResults[i] + delta
                        }
                    }
                }
            }
        }

        baseResults
    }

    /**
     * Fused low-VRAM row-chunked `inputAct` (`0=none, 1=exact GELU, 2=SiLU, 3=SiTU split-halves`) +
     * `WeightStore.linear` moment propagation. Avoids materializing full-resolution 4x-MLP FP32
     * activation-gain and ConvRot group-mean buffers simultaneously!
     */
    fun linearWithInputActSingle(
        weights: WeightStore,
        layerPrefix: String,
        mean: Tensor,
        variance: Tensor,
        device: Device,
        inputAct: Int,
        tileBytes: Long = DEFAULT_TILE_BYTES,
    ): Tensor = tensorScope {
        if (inputAct == 0) {
            return@tensorScope linearVar(weights, layerPrefix, variance, device, tileBytes)
        }
        val rawInWidth = mean.size(-1)
        val totalRows = mean.numel / rawInWidth
        val chunkRows = max(1L, CHUNK_ELEM_LIMIT / max(rawInWidth, 1L))
        val flatM = mean.reshape(totalRows, rawInWidth)
        val flatV = variance.reshape(totalRows, rawInWidth)
        val parts = ArrayList<Tensor>()
        var r = 0L
        var outWidth = 0L
        while (r < totalRows) {
            val stop = min(totalRows, r + chunkRows)
            val outPart = tensorScope {
                val mSl = flatM.slice(0, r, stop)
                val vSl = flatV.slice(0, r, stop)
                val vAct = when (inputAct) {
                    1 -> geluVar(mSl, vSl, approximate = false)
                    2 -> {
                        val g = siluGain(mSl)
                        clampVar((g * g) * vSl.float32())
                    }
                    3 -> {
                        val mh = mSl.chunk(2, dim = -1); val vh = vSl.chunk(2, dim = -1)
                        situVar(mh[0], vh[0], mh[1], vh[1])
                    }
                    else -> vSl
                }
                linearVar(weights, layerPrefix, vAct, device, tileBytes)
            }
            outWidth = outPart.size(-1)
            parts.add(outPart)
            r = stop
        }
        val outShape = mean.shape.copyOf().also { it[it.lastIndex] = outWidth }
        (if (parts.size == 1) parts[0] else Tensor.cat(parts, dim = 0)).reshape(*outShape)
    }

    /** Paired CFG version of [linearWithInputActSingle]. */
    fun linearWithInputActPaired(
        weights: WeightStore,
        layerPrefix: String,
        condMean: Tensor,
        uncondMean: Tensor,
        condVar: Tensor,
        uncondVar: Tensor,
        crossCov: Tensor,
        device: Device,
        inputAct: Int,
        tileBytes: Long = DEFAULT_TILE_BYTES,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        if (inputAct == 0) {
            return@tensorScope linearPairedMoments(weights, layerPrefix, condVar, uncondVar, crossCov, device, tileBytes)
        }
        val rawInWidth = condMean.size(-1)
        val totalRows = condMean.numel / rawInWidth
        val chunkRows = max(1L, CHUNK_ELEM_LIMIT / max(rawInWidth, 1L))
        val fMC = condMean.reshape(totalRows, rawInWidth)
        val fMU = uncondMean.reshape(totalRows, rawInWidth)
        val fVC = condVar.reshape(totalRows, rawInWidth)
        val fVU = uncondVar.reshape(totalRows, rawInWidth)
        val fCov = crossCov.reshape(totalRows, rawInWidth)
        val cParts = ArrayList<Tensor>(); val uParts = ArrayList<Tensor>(); val xParts = ArrayList<Tensor>()
        var r = 0L
        var outWidth = 0L
        while (r < totalRows) {
            val stop = min(totalRows, r + chunkRows)
            val (oC, oU, oX) = tensorScope {
                val mc = fMC.slice(0, r, stop); val mu = fMU.slice(0, r, stop)
                val vc = fVC.slice(0, r, stop); val vu = fVU.slice(0, r, stop)
                val cv = fCov.slice(0, r, stop)
                val (aC, aU, aX) = when (inputAct) {
                    1 -> geluPairedMoments(mc, vc, mu, vu, cv, approximate = false)
                    2 -> {
                        val gc = siluGain(mc); val gu = siluGain(mu)
                        val nvc = clampVar((gc * gc) * vc.float32())
                        val nvu = clampVar((gu * gu) * vu.float32())
                        Triple(nvc, nvu, clampCov(gc * gu * cv.float32(), nvc, nvu))
                    }
                    3 -> {
                        val mhc = mc.chunk(2, dim = -1); val mhu = mu.chunk(2, dim = -1)
                        val vhc = vc.chunk(2, dim = -1); val vhu = vu.chunk(2, dim = -1)
                        val chc = cv.chunk(2, dim = -1)
                        situPairedMoments(mhc[0], vhc[0], mhc[1], vhc[1], mhu[0], vhu[0], mhu[1], vhu[1], chc[0], chc[1])
                    }
                    else -> Triple(vc, vu, cv)
                }
                linearPairedMoments(weights, layerPrefix, aC, aU, aX, device, tileBytes)
            }
            outWidth = oC.size(-1)
            cParts.add(oC); uParts.add(oU); xParts.add(oX)
            r = stop
        }
        val outShape = condMean.shape.copyOf().also { it[it.lastIndex] = outWidth }
        Triple(
            (if (cParts.size == 1) cParts[0] else Tensor.cat(cParts, dim = 0)).reshape(*outShape),
            (if (uParts.size == 1) uParts[0] else Tensor.cat(uParts, dim = 0)).reshape(*outShape),
            (if (xParts.size == 1) xParts[0] else Tensor.cat(xParts, dim = 0)).reshape(*outShape),
        )
    }

    /** Single-branch linear variance propagation `u_out = W^{\odot 2} u_in` (Eq. 15). */
    fun linearVar(
        weights: WeightStore,
        layerPrefix: String,
        variance: Tensor,
        device: Device,
        tileBytes: Long = DEFAULT_TILE_BYTES,
    ): Tensor = tensorScope {
        clampVar(linearSqWeightBatch(weights, layerPrefix, listOf(variance), device, tileBytes)[0])
    }

    /** Single-branch linear variance propagation for a raw weight tensor `[out, in]`. */
    fun linearVarRaw(
        weight: Tensor,
        variance: Tensor,
        device: Device,
        tileBytes: Long = DEFAULT_TILE_BYTES,
    ): Tensor = tensorScope {
        val outFeatures = weight.size(0)
        val inFeatures = weight.size(1)
        val v32 = if (variance.dtype == DType.FLOAT32 && variance.device == device) variance else variance.to(device = device, dtype = DType.FLOAT32)
        val tileRows = max(1L, tileBytes / max(1L, inFeatures * 4L))
        val chunks = ArrayList<Tensor>()
        var start = 0L
        while (start < outFeatures) {
            val stop = min(outFeatures, start + tileRows)
            val part = tensorScope {
                val wTile = weight.slice(0, start, stop).to(device = device, dtype = DType.FLOAT32)
                v32.linear(wTile * wTile)
            }
            chunks.add(part)
            start = stop
        }
        clampVar(if (chunks.size == 1) chunks[0] else Tensor.cat(chunks, dim = -1))
    }

    /** Paired CFG linear variance & cross-covariance propagation (Eq. 15 & 38). */
    fun linearPairedMoments(
        weights: WeightStore,
        layerPrefix: String,
        condVar: Tensor,
        uncondVar: Tensor,
        crossCov: Tensor,
        device: Device,
        tileBytes: Long = DEFAULT_TILE_BYTES,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val res = linearSqWeightBatch(weights, layerPrefix, listOf(condVar, uncondVar, crossCov), device, tileBytes)
        val vc = clampVar(res[0])
        val vu = clampVar(res[1])
        val cov = clampCov(res[2], vc, vu)
        Triple(vc, vu, cov)
    }

    /** Paired CFG linear variance & cross-covariance propagation for a raw weight tensor `[out, in]`. */
    fun linearPairedMomentsRaw(
        weight: Tensor,
        condVar: Tensor,
        uncondVar: Tensor,
        crossCov: Tensor,
        device: Device,
        tileBytes: Long = DEFAULT_TILE_BYTES,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val outFeatures = weight.size(0)
        val inFeatures = weight.size(1)
        val vcIn = condVar.to(device = device, dtype = DType.FLOAT32)
        val vuIn = uncondVar.to(device = device, dtype = DType.FLOAT32)
        val cIn = crossCov.to(device = device, dtype = DType.FLOAT32)
        val tileRows = max(1L, tileBytes / max(1L, inFeatures * 4L))
        val cChunks = ArrayList<Tensor>()
        val uChunks = ArrayList<Tensor>()
        val xChunks = ArrayList<Tensor>()
        var start = 0L
        while (start < outFeatures) {
            val stop = min(outFeatures, start + tileRows)
            val (pC, pU, pX) = tensorScope {
                val wTile = weight.slice(0, start, stop).to(device = device, dtype = DType.FLOAT32)
                val wSq = wTile * wTile
                Triple(vcIn.linear(wSq), vuIn.linear(wSq), cIn.linear(wSq))
            }
            cChunks.add(pC); uChunks.add(pU); xChunks.add(pX)
            start = stop
        }
        val vc = clampVar(if (cChunks.size == 1) cChunks[0] else Tensor.cat(cChunks, dim = -1))
        val vu = clampVar(if (uChunks.size == 1) uChunks[0] else Tensor.cat(uChunks, dim = -1))
        val cov = clampCov(if (xChunks.size == 1) xChunks[0] else Tensor.cat(xChunks, dim = -1), vc, vu)
        Triple(vc, vu, cov)
    }

    // ==================== Normalization Propagation (LayerNorm & RMSNorm) ====================

    private fun lnStats(mean: Tensor, eps: Double): Pair<Tensor, Tensor> = tensorScope {
        val m32 = mean.float32()
        val centered = m32 - m32.mean(longArrayOf(-1L), keepDim = true)
        val q = (centered * centered).mean(longArrayOf(-1L), keepDim = true) + eps
        (centered * q.rsqrt()) to q
    }

    /** Exact closed-form O(D) LayerNorm variance propagation (Appendix A, Eq. 22-23, `_ln_var`). */
    fun layerNormVar(mean: Tensor, variance: Tensor, weight: Tensor? = null, eps: Double = 1e-6): Tensor = tensorScope {
        val (x, q) = lnStats(mean, eps)
        val d = mean.size(-1).toDouble()
        val v = variance.float32()
        val xSq = x * x
        val s0 = v.sum(longArrayOf(-1L), keepDim = true)
        val s1 = (v * x).sum(longArrayOf(-1L), keepDim = true)
        val s2 = (v * xSq).sum(longArrayOf(-1L), keepDim = true)
        var out = v * (((xSq + 1.0) * (-2.0 / d)) + 1.0) + (s0 + (x * s1) * 2.0 + xSq * s2) / (d * d)
        if (weight != null) {
            val w32 = weight.to(device = v.device, dtype = DType.FLOAT32)
            out = out * (w32 * w32)
        }
        clampVar(out / q)
    }

    /** Exact closed-form O(D) LayerNorm paired cross-covariance propagation (`_ln_cross`). */
    fun layerNormCross(
        condMean: Tensor,
        uncondMean: Tensor,
        covariance: Tensor,
        weight: Tensor? = null,
        eps: Double = 1e-6,
    ): Tensor = tensorScope {
        val (a, qa) = lnStats(condMean, eps)
        val (b, qb) = lnStats(uncondMean, eps)
        val d = condMean.size(-1).toDouble()
        val c = covariance.float32()
        val aSq = a * a
        val bSq = b * b
        val ab = a * b
        val s0 = c.sum(longArrayOf(-1L), keepDim = true)
        val sa = (c * a).sum(longArrayOf(-1L), keepDim = true)
        val sb = (c * b).sum(longArrayOf(-1L), keepDim = true)
        val sab = (c * ab).sum(longArrayOf(-1L), keepDim = true)
        var out = c * (((aSq + bSq + 2.0) * (-1.0 / d)) + 1.0) + (s0 + a * sa + b * sb + ab * sab) / (d * d)
        if (weight != null) {
            val w32 = weight.to(device = c.device, dtype = DType.FLOAT32)
            out = out * (w32 * w32)
        }
        out / (qa * qb).sqrt()
    }

    /** Paired LayerNorm moment propagation returning `(condVar, uncondVar, crossCov)`. */
    fun layerNormPairedMoments(
        condMean: Tensor,
        condVar: Tensor,
        uncondMean: Tensor,
        uncondVar: Tensor,
        crossCov: Tensor,
        weight: Tensor? = null,
        eps: Double = 1e-6,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val vc = layerNormVar(condMean, condVar, weight, eps)
        val vu = layerNormVar(uncondMean, uncondVar, weight, eps)
        val cov = clampCov(layerNormCross(condMean, uncondMean, crossCov, weight, eps), vc, vu)
        Triple(vc, vu, cov)
    }

    /**
     * Exact closed-form O(D) RMSNorm variance propagation (Appendix A, Eq. 25-26, `rms_variance`).
     * [weight] is the effective multiplicative scale (for Krea 2, pass `scale + 1.0`).
     */
    fun rmsNormVar(mean: Tensor, variance: Tensor, weight: Tensor? = null, eps: Double = 1e-6): Tensor = tensorScope {
        val x = mean.float32()
        val v = variance.float32()
        val d = x.size(-1).toDouble()
        val xSq = x * x
        val r2 = xSq.mean(longArrayOf(-1L), keepDim = true) + eps
        val s = (xSq * v).sum(longArrayOf(-1L), keepDim = true)
        var res = v - (xSq * v) * (2.0 / d) / r2 + (xSq * s) / ((r2 * r2) * (d * d))
        res = clampVar(res / r2)
        if (weight != null) {
            val w32 = weight.to(device = v.device, dtype = DType.FLOAT32)
            res = res * (w32 * w32)
        }
        res
    }

    /**
     * Exact closed-form O(D) RMSNorm paired cross-covariance propagation (derived from Eq. 25 & 38):
     * `c_out = (gamma^2 / sqrt(r2c * r2u)) * (c * (1 - (a^2 + b^2)/D) + (a * b * sum(a * b * c)) / D^2)`
     * where `a = x_c / sqrt(r2c)`, `b = x_u / sqrt(r2u)`.
     */
    fun rmsNormCross(
        condMean: Tensor,
        uncondMean: Tensor,
        covariance: Tensor,
        weight: Tensor? = null,
        eps: Double = 1e-6,
    ): Tensor = tensorScope {
        val xc = condMean.float32()
        val xu = uncondMean.float32()
        val c = covariance.float32()
        val d = xc.size(-1).toDouble()
        val r2c = (xc * xc).mean(longArrayOf(-1L), keepDim = true) + eps
        val r2u = (xu * xu).mean(longArrayOf(-1L), keepDim = true) + eps
        val a = xc * r2c.rsqrt()
        val b = xu * r2u.rsqrt()
        val aSq = a * a
        val bSq = b * b
        val ab = a * b
        val sab = (ab * c).sum(longArrayOf(-1L), keepDim = true)
        var res = c * (((aSq + bSq) * (-1.0 / d)) + 1.0) + (ab * sab) / (d * d)
        if (weight != null) {
            val w32 = weight.to(device = c.device, dtype = DType.FLOAT32)
            res = res * (w32 * w32)
        }
        res / (r2c * r2u).sqrt()
    }

    /** Paired RMSNorm moment propagation returning `(condVar, uncondVar, crossCov)`. */
    fun rmsNormPairedMoments(
        condMean: Tensor,
        condVar: Tensor,
        uncondMean: Tensor,
        uncondVar: Tensor,
        crossCov: Tensor,
        weight: Tensor? = null,
        eps: Double = 1e-6,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val vc = rmsNormVar(condMean, condVar, weight, eps)
        val vu = rmsNormVar(uncondMean, uncondVar, weight, eps)
        val cov = clampCov(rmsNormCross(condMean, uncondMean, crossCov, weight, eps), vc, vu)
        Triple(vc, vu, cov)
    }

    // ==================== Affine & Residual Propagation ====================

    fun affineVar(variance: Tensor, scale: Tensor): Tensor = tensorScope {
        val s = scale.float32()
        clampVar(variance.float32() * (s * s))
    }

    fun affinePairedMoments(
        condVar: Tensor,
        uncondVar: Tensor,
        crossCov: Tensor,
        scaleCond: Tensor,
        scaleUncond: Tensor = scaleCond,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val sc = scaleCond.float32()
        val su = scaleUncond.float32()
        val vc = clampVar(condVar.float32() * (sc * sc))
        val vu = clampVar(uncondVar.float32() * (su * su))
        val cov = clampCov(crossCov.float32() * sc * su, vc, vu)
        Triple(vc, vu, cov)
    }

    fun residualVar(leftVar: Tensor, rightVar: Tensor): Tensor = tensorScope {
        clampVar(leftVar.float32() + rightVar.float32())
    }

    fun residualPairedMoments(
        leftCondVar: Tensor,
        leftUncondVar: Tensor,
        leftCrossCov: Tensor,
        rightCondVar: Tensor,
        rightUncondVar: Tensor,
        rightCrossCov: Tensor,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val vc = clampVar(leftCondVar.float32() + rightCondVar.float32())
        val vu = clampVar(leftUncondVar.float32() + rightUncondVar.float32())
        val cov = clampCov(leftCrossCov.float32() + rightCrossCov.float32(), vc, vu)
        Triple(vc, vu, cov)
    }

    // ==================== Elementwise & Gated Nonlinearities (Eq. 16-18) ====================

    /** Exact derivative `gelu'(x)` for both exact (`approximate = false`) and tanh (`approximate = true`). */
    fun geluGain(x: Tensor, approximate: Boolean = false): Tensor = tensorScope {
        val x32 = x.float32()
        if (approximate) {
            val xSq = x32 * x32
            val inner = (x32 + (xSq * x32) * 0.044715) * SQRT_2_OVER_PI
            val t = inner.tanh()
            val oneMinusT2 = (t * t) * -1.0 + 1.0
            (t + 1.0) * 0.5 + x32 * oneMinusT2 * (0.5 * SQRT_2_OVER_PI) * (xSq * 0.134145 + 1.0)
        } else {
            val pdf = ((x32 * x32) * -0.5).exp() * INV_SQRT_2PI
            val cdf = ((x32 * INV_SQRT_2).erf() + 1.0) * 0.5
            cdf + x32 * pdf
        }
    }

    fun geluVar(mean: Tensor, variance: Tensor, approximate: Boolean = false): Tensor = tensorScope {
        val g = geluGain(mean, approximate)
        clampVar((g * g) * variance.float32())
    }

    fun geluPairedMoments(
        condMean: Tensor,
        condVar: Tensor,
        uncondMean: Tensor,
        uncondVar: Tensor,
        crossCov: Tensor,
        approximate: Boolean = false,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val gc = geluGain(condMean, approximate)
        val gu = geluGain(uncondMean, approximate)
        val vc = clampVar((gc * gc) * condVar.float32())
        val vu = clampVar((gu * gu) * uncondVar.float32())
        val cov = clampCov(gc * gu * crossCov.float32(), vc, vu)
        Triple(vc, vu, cov)
    }

    /** Exact derivative `silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))`. */
    fun siluGain(x: Tensor): Tensor = tensorScope {
        val x32 = x.float32()
        val s = x32.sigmoid()
        s * (x32 * (s * -1.0 + 1.0) + 1.0)
    }

    /** Exact derivative `sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))`. */
    fun sigmoidGain(x: Tensor): Tensor = tensorScope {
        val s = x.float32().sigmoid()
        s * (s * -1.0 + 1.0)
    }

    /**
     * SwiGLU gated product `y = silu(gate) * up` (Krea 2 & Microraptor, Eq. 17-18):
     * `A = silu'(gate) * up`, `B = silu(gate)`, `u_y = A^2 u_gate + B^2 u_up`.
     */
    fun swigluVar(gateMean: Tensor, gateVar: Tensor, upMean: Tensor, upVar: Tensor): Tensor = tensorScope {
        val g32 = gateMean.float32()
        val u32 = upMean.float32()
        val a = siluGain(g32) * u32
        val b = g32.silu()
        clampVar((a * a) * gateVar.float32() + (b * b) * upVar.float32())
    }

    fun swigluPairedMoments(
        gMeanC: Tensor, gVarC: Tensor, uMeanC: Tensor, uVarC: Tensor,
        gMeanU: Tensor, gVarU: Tensor, uMeanU: Tensor, uVarU: Tensor,
        gCov: Tensor, uCov: Tensor,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val gc32 = gMeanC.float32(); val uc32 = uMeanC.float32()
        val gu32 = gMeanU.float32(); val uu32 = uMeanU.float32()
        val ac = siluGain(gc32) * uc32; val bc = gc32.silu()
        val au = siluGain(gu32) * uu32; val bu = gu32.silu()
        val vc = clampVar((ac * ac) * gVarC.float32() + (bc * bc) * uVarC.float32())
        val vu = clampVar((au * au) * gVarU.float32() + (bu * bu) * uVarU.float32())
        val cov = clampCov(ac * au * gCov.float32() + bc * bu * uCov.float32(), vc, vu)
        Triple(vc, vu, cov)
    }

    /**
     * MOSS-Image SiTU gated product `y = f_g(gate) * f_h(hidden)` where:
     * `f_g(g) = 4 * tanh(g/4) * sigmoid(g)` and `f_h(h) = 25 * tanh(h/25)`.
     */
    private fun situFactors(hiddenMean: Tensor, gateMean: Tensor): Pair<Tensor, Tensor> = tensorScope {
        val h32 = hiddenMean.float32()
        val g32 = gateMean.float32()
        val th = (h32 / 25.0).tanh()
        val fh = th * 25.0
        val fhPrime = (th * th) * -1.0 + 1.0

        val tg = (g32 / 4.0).tanh()
        val sig = g32.sigmoid()
        val fg = (tg * 4.0) * sig
        val fgPrime = ((tg * tg) * -1.0 + 1.0) * sig + fg * (sig * -1.0 + 1.0)

        // (A_hidden = fg * fh', A_gate = fg' * fh)
        (fg * fhPrime) to (fgPrime * fh)
    }

    fun situVar(hiddenMean: Tensor, hiddenVar: Tensor, gateMean: Tensor, gateVar: Tensor): Tensor = tensorScope {
        val (ah, ag) = situFactors(hiddenMean, gateMean)
        clampVar((ah * ah) * hiddenVar.float32() + (ag * ag) * gateVar.float32())
    }

    fun situPairedMoments(
        hMeanC: Tensor, hVarC: Tensor, gMeanC: Tensor, gVarC: Tensor,
        hMeanU: Tensor, hVarU: Tensor, gMeanU: Tensor, gVarU: Tensor,
        hCov: Tensor, gCov: Tensor,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val (ahC, agC) = situFactors(hMeanC, gMeanC)
        val (ahU, agU) = situFactors(hMeanU, gMeanU)
        val vc = clampVar((ahC * ahC) * hVarC.float32() + (agC * agC) * gVarC.float32())
        val vu = clampVar((ahU * ahU) * hVarU.float32() + (agU * agU) * gVarU.float32())
        val cov = clampCov(ahC * ahU * hCov.float32() + agC * agU * gCov.float32(), vc, vu)
        Triple(vc, vu, cov)
    }

    /**
     * Sigmoid-gated attention product `y = attn * sigmoid(gate)` (Krea 2, Eq. 17-18).
     */
    fun sigmoidGateVar(attnMean: Tensor, attnVar: Tensor, gateMean: Tensor, gateVar: Tensor): Tensor = tensorScope {
        val s = gateMean.float32().sigmoid()
        val aGate = s * (s * -1.0 + 1.0) * attnMean.float32()
        clampVar((s * s) * attnVar.float32() + (aGate * aGate) * gateVar.float32())
    }

    fun sigmoidGatePairedMoments(
        aMeanC: Tensor, aVarC: Tensor, gMeanC: Tensor, gVarC: Tensor,
        aMeanU: Tensor, aVarU: Tensor, gMeanU: Tensor, gVarU: Tensor,
        aCov: Tensor, gCov: Tensor,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val sc = gMeanC.float32().sigmoid()
        val su = gMeanU.float32().sigmoid()
        val agc = sc * (sc * -1.0 + 1.0) * aMeanC.float32()
        val agu = su * (su * -1.0 + 1.0) * aMeanU.float32()
        val vc = clampVar((sc * sc) * aVarC.float32() + (agc * agc) * gVarC.float32())
        val vu = clampVar((su * su) * aVarU.float32() + (agu * agu) * gVarU.float32())
        val cov = clampCov(sc * su * aCov.float32() + agc * agu * gCov.float32(), vc, vu)
        Triple(vc, vu, cov)
    }

    // ==================== RoPE Variance / Covariance Propagation ====================

    /**
     * Split-half RoPE variance/covariance propagation matching `Tensor.applyRopeSplitHalf`:
     * `out0 = x0 * f00 + x1 * f01`, `out1 = x0 * f10 + x1 * f11` ->
     * `v0' = v0 * f00^2 + v1 * f01^2`, `v1' = v0 * f10^2 + v1 * f11^2`.
     * Works identically for variance (`clampNonNeg = true`) and cross-covariance (`clampNonNeg = false`).
     */
    fun ropeSplitHalf(tensor: Tensor, freqsCis: Tensor, clampNonNeg: Boolean = true): Tensor = tensorScope {
        val v = tensor.float32()
        val f = if (freqsCis.device == v.device && freqsCis.dtype == DType.FLOAT32) freqsCis else freqsCis.to(device = v.device, dtype = DType.FLOAT32)
        val half = v.size(-1) / 2L
        val v0 = v.slice(-1, 0, half)
        val v1 = v.slice(-1, half, half * 2L)
        val f00 = f.select(-2, 0).select(-1, 0)
        val f01 = f.select(-2, 0).select(-1, 1)
        val f10 = f.select(-2, 1).select(-1, 0)
        val f11 = f.select(-2, 1).select(-1, 1)
        val out0 = v0 * (f00 * f00) + v1 * (f01 * f01)
        val out1 = v0 * (f10 * f10) + v1 * (f11 * f11)
        val cat = Tensor.cat(listOf(out0, out1), dim = -1)
        if (clampNonNeg) clampVar(cat) else cat
    }

    /**
     * Adjacent-pair Flux/Krea2 RoPE variance/covariance propagation (`rope_variance` in `flux.py`):
     * `x` shape `[B, H, L, D]`, `cos/sin` shape `[1, 1, L, D/2]`.
     */
    fun ropeAdjacent(tensor: Tensor, cos: Tensor, sin: Tensor, clampNonNeg: Boolean = true): Tensor = tensorScope {
        val b = tensor.size(0); val h = tensor.size(1); val l = tensor.size(2); val d = tensor.size(3)
        val v32 = tensor.float32().reshape(b, h, l, d / 2L, 2L)
        val v0 = v32.select(-1, 0)
        val v1 = v32.select(-1, 1)
        val c2 = cos.float32().let { it * it }
        val s2 = sin.float32().let { it * it }
        val out0 = v0 * c2 + v1 * s2
        val out1 = v0 * s2 + v1 * c2
        val stacked = Tensor.stack(listOf(out0, out1), dim = -1).reshape(b, h, l, d)
        if (clampNonNeg) clampVar(stacked) else stacked
    }

    // ==================== Query-Chunked Attention Moment Propagation (Eq. 28-33) ====================

    fun softmaxVar(attention: Tensor, logitVar: Tensor): Tensor = tensorScope {
        val aSq = attention * attention
        val total = (aSq * logitVar).sum(longArrayOf(-1L), keepDim = true)
        clampVar(aSq * (total + (attention * -2.0 + 1.0) * logitVar))
    }

    fun softmaxCov(ac: Tensor, au: Tensor, logitCov: Tensor): Tensor = tensorScope {
        val acu = ac * au
        val total = (acu * logitCov).sum(longArrayOf(-1L), keepDim = true)
        acu * (total + ((ac + au) * -1.0 + 1.0) * logitCov)
    }

    /**
     * Single-branch query-chunked & head-chunked attention variance propagation (`attention_variance` in `flux.py`).
     * Supports both self/joint attention (`kv != null, vv != null`) and cross-attention (`kv == null, vv == null`),
     * plus optional additive [attnMask] `[B, 1 or H, 1 or Lq, Lk]`.
     * All inputs have shape `[B, H, L, D]`. Returns output variance `[B, H, Lq, Dv]` in FP32.
     */
    fun attentionVariance(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        qv: Tensor,
        kv: Tensor? = null,
        vv: Tensor? = null,
        attnMask: Tensor? = null,
        queryChunk: Int = 64,
        headChunk: Int = 4,
    ): Tensor = tensorScope {
        val numHeads = q.size(1)
        val qLen = q.size(2)
        val headDim = q.size(3)
        val scale = 1.0 / sqrt(headDim.toDouble())
        val scaleSq = scale * scale
        val effHeadChunk = if (qLen > 2048L) min(headChunk, 2) else headChunk

        val headParts = ArrayList<Tensor>()
        var hStart = 0L
        while (hStart < numHeads) {
            val hStop = min(numHeads, hStart + effHeadChunk.toLong())
            val hOut = tensorScope {
                val kh = k.slice(1, hStart, hStop).float32()
                val khT = kh.transpose(-1, -2)
                val khSqT = (kh * kh).transpose(-1, -2)
                val vh = v.slice(1, hStart, hStop).float32()
                val vhSq = vh * vh
                val kvhT = kv?.slice(1, hStart, hStop)?.float32()?.transpose(-1, -2)
                val vvh = vv?.slice(1, hStart, hStop)?.float32()
                val mh = attnMask?.let { (if (it.size(1) == 1L) it else it.slice(1, hStart, hStop)).float32() }

                val qParts = ArrayList<Tensor>()
                var qStart = 0L
                while (qStart < qLen) {
                    val qStop = min(qLen, qStart + queryChunk.toLong())
                    val chunkOut = tensorScope {
                        val qq = q.slice(1, hStart, hStop).slice(2, qStart, qStop).float32()
                        val qvq = qv.slice(1, hStart, hStop).slice(2, qStart, qStop).float32()
                        var logits = qq.matmul(khT) * scale
                        if (mh != null) {
                            val mq = if (mh.size(2) == 1L) mh else mh.slice(2, qStart, qStop)
                            logits = logits + mq
                        }
                        val prob = logits.softmax(dim = -1)
                        var zVar = qvq.matmul(khSqT)
                        if (kvhT != null) {
                            zVar = zVar + (qq * qq).matmul(kvhT)
                        }
                        val pv = softmaxVar(prob, zVar * scaleSq)
                        var out = pv.matmul(vhSq)
                        if (vvh != null) {
                            out = out + (prob * prob).matmul(vvh)
                        }
                        clampVar(out)
                    }
                    qParts.add(chunkOut)
                    qStart = qStop
                }
                if (qParts.size == 1) qParts[0] else Tensor.cat(qParts, dim = 2)
            }
            headParts.add(hOut)
            hStart = hStop
        }
        if (headParts.size == 1) headParts[0] else Tensor.cat(headParts, dim = 1)
    }

    /**
     * Paired CFG query-chunked & head-chunked attention moment propagation (`attention_moments_eager` in `diagonal.py`).
     * Supports:
     * - Self/joint attention (`kvc, kvu, kcov, vvc, vvu, vcov` provided)
     * - Cross-attention with deterministic text K/V (`kvc = kvu = kcov = vvc = vvu = vcov = null`)
     * - Different key sequence lengths between cond and uncond (computes exact `ovc, ovu` on full lengths,
     *   and tracks `ocov` over the shared prefix `0 until sharedCrossCovKeys` if > 0, else 0!)
     *
     * Returns `(ovc, ovu, ocov)` each `[B, H, Lq, Dv]` in FP32.
     */
    fun attentionPairedMoments(
        qc: Tensor, kc: Tensor, vc: Tensor, qvc: Tensor, kvc: Tensor?, vvc: Tensor?,
        qu: Tensor, ku: Tensor, vu: Tensor, qvu: Tensor, kvu: Tensor?, vvu: Tensor?,
        qcov: Tensor, kcov: Tensor?, vcov: Tensor?,
        attnMaskC: Tensor? = null,
        attnMaskU: Tensor? = null,
        sharedCrossCovKeys: Long = -1L,
        queryChunk: Int = 64,
        headChunk: Int = 4,
    ): Triple<Tensor, Tensor, Tensor> = tensorScope {
        val numHeads = qc.size(1)
        val qLen = qc.size(2)
        val headDim = qc.size(3)
        val scale = 1.0 / sqrt(headDim.toDouble())
        val scaleSq = scale * scale
        val effHeadChunk = if (qLen > 2048L) min(headChunk, 2) else headChunk

        val sameKeyLen = kc.size(2) == ku.size(2)
        val covKeyLen = when {
            sameKeyLen -> kc.size(2)
            sharedCrossCovKeys > 0L -> min(sharedCrossCovKeys, min(kc.size(2), ku.size(2)))
            else -> 0L
        }

        val headC = ArrayList<Tensor>()
        val headU = ArrayList<Tensor>()
        val headX = ArrayList<Tensor>()

        var hStart = 0L
        while (hStart < numHeads) {
            val hStop = min(numHeads, hStart + effHeadChunk.toLong())
            val (hOutC, hOutU, hOutX) = tensorScope {
                val kch = kc.slice(1, hStart, hStop).float32()
                val kuh = ku.slice(1, hStart, hStop).float32()
                val kchT = kch.transpose(-1, -2)
                val kuhT = kuh.transpose(-1, -2)
                val kchSqT = (kch * kch).transpose(-1, -2)
                val kuhSqT = (kuh * kuh).transpose(-1, -2)

                val vch = vc.slice(1, hStart, hStop).float32()
                val vuh = vu.slice(1, hStart, hStop).float32()
                val vchSq = vch * vch
                val vuhSq = vuh * vuh

                val kvchT = kvc?.slice(1, hStart, hStop)?.float32()?.transpose(-1, -2)
                val kvuhT = kvu?.slice(1, hStart, hStop)?.float32()?.transpose(-1, -2)
                val vvch = vvc?.slice(1, hStart, hStop)?.float32()
                val vvuh = vvu?.slice(1, hStart, hStop)?.float32()

                val kProdT = if (covKeyLen > 0L) {
                    val kcSub = if (sameKeyLen) kch else kch.slice(2, 0, covKeyLen)
                    val kuSub = if (sameKeyLen) kuh else kuh.slice(2, 0, covKeyLen)
                    (kcSub * kuSub).transpose(-1, -2)
                } else null
                val vProd = if (covKeyLen > 0L) {
                    val vcSub = if (sameKeyLen) vch else vch.slice(2, 0, covKeyLen)
                    val vuSub = if (sameKeyLen) vuh else vuh.slice(2, 0, covKeyLen)
                    vcSub * vuSub
                } else null
                val kcovhT = if (covKeyLen > 0L && kcov != null) {
                    val sub = if (kcov.size(2) == covKeyLen) kcov else kcov.slice(2, 0, covKeyLen)
                    sub.slice(1, hStart, hStop).float32().transpose(-1, -2)
                } else null
                val vcovh = if (covKeyLen > 0L && vcov != null) {
                    val sub = if (vcov.size(2) == covKeyLen) vcov else vcov.slice(2, 0, covKeyLen)
                    sub.slice(1, hStart, hStop).float32()
                } else null

                val mch = attnMaskC?.let { (if (it.size(1) == 1L) it else it.slice(1, hStart, hStop)).float32() }
                val muh = attnMaskU?.let { (if (it.size(1) == 1L) it else it.slice(1, hStart, hStop)).float32() }

                val qPartsC = ArrayList<Tensor>()
                val qPartsU = ArrayList<Tensor>()
                val qPartsX = ArrayList<Tensor>()

                var qStart = 0L
                while (qStart < qLen) {
                    val qStop = min(qLen, qStart + queryChunk.toLong())
                    val (cChunk, uChunk, xChunk) = tensorScope {
                        val qqc = qc.slice(1, hStart, hStop).slice(2, qStart, qStop).float32()
                        val qqu = qu.slice(1, hStart, hStop).slice(2, qStart, qStop).float32()
                        val qvqc = qvc.slice(1, hStart, hStop).slice(2, qStart, qStop).float32()
                        val qvqu = qvu.slice(1, hStart, hStop).slice(2, qStart, qStop).float32()
                        val qcovq = qcov.slice(1, hStart, hStop).slice(2, qStart, qStop).float32()

                        var lc = qqc.matmul(kchT) * scale
                        var lu = qqu.matmul(kuhT) * scale
                        if (mch != null) lc = lc + (if (mch.size(2) == 1L) mch else mch.slice(2, qStart, qStop))
                        if (muh != null) lu = lu + (if (muh.size(2) == 1L) muh else muh.slice(2, qStart, qStop))

                        val ac = lc.softmax(dim = -1)
                        val au = lu.softmax(dim = -1)

                        var zvc = qvqc.matmul(kchSqT)
                        if (kvchT != null) zvc = zvc + (qqc * qqc).matmul(kvchT)
                        var zvu = qvqu.matmul(kuhSqT)
                        if (kvuhT != null) zvu = zvu + (qqu * qqu).matmul(kvuhT)

                        val avc = softmaxVar(ac, zvc * scaleSq)
                        val avu = softmaxVar(au, zvu * scaleSq)

                        var outC = avc.matmul(vchSq)
                        if (vvch != null) outC = outC + (ac * ac).matmul(vvch)
                        var outU = avu.matmul(vuhSq)
                        if (vvuh != null) outU = outU + (au * au).matmul(vvuh)

                        val vcClamped = clampVar(outC)
                        val vuClamped = clampVar(outU)

                        val xClamped = if (covKeyLen > 0L && kProdT != null && vProd != null) {
                            val acSub = if (sameKeyLen) ac else ac.slice(-1, 0, covKeyLen)
                            val auSub = if (sameKeyLen) au else au.slice(-1, 0, covKeyLen)
                            var zcov = qcovq.matmul(kProdT)
                            if (kcovhT != null) zcov = zcov + (qqc * qqu).matmul(kcovhT)
                            val acov = softmaxCov(acSub, auSub, zcov * scaleSq)
                            var outX = acov.matmul(vProd)
                            if (vcovh != null) outX = outX + (acSub * auSub).matmul(vcovh)
                            clampCov(outX, vcClamped, vuClamped)
                        } else {
                            Tensor.zeros(*vcClamped.shape, dtype = DType.FLOAT32, device = vcClamped.device)
                        }

                        Triple(vcClamped, vuClamped, xClamped)
                    }
                    qPartsC.add(cChunk); qPartsU.add(uChunk); qPartsX.add(xChunk)
                    qStart = qStop
                }

                Triple(
                    if (qPartsC.size == 1) qPartsC[0] else Tensor.cat(qPartsC, dim = 2),
                    if (qPartsU.size == 1) qPartsU[0] else Tensor.cat(qPartsU, dim = 2),
                    if (qPartsX.size == 1) qPartsX[0] else Tensor.cat(qPartsX, dim = 2),
                )
            }
            headC.add(hOutC); headU.add(hOutU); headX.add(hOutX)
            hStart = hStop
        }

        Triple(
            if (headC.size == 1) headC[0] else Tensor.cat(headC, dim = 1),
            if (headU.size == 1) headU[0] else Tensor.cat(headU, dim = 1),
            if (headX.size == 1) headX[0] else Tensor.cat(headX, dim = 1),
        )
    }

    // ==================== CFG Guided Variance, Scoring, Top-K Mask & Refinement Update ====================

    /**
     * Exact paired CFG output variance (ProbFormer Eq. 40, `guided_variance` in `sd3.py`):
     * `u_cfg = g^2 * u_c + (1 - g)^2 * u_u + 2 * g * (1 - g) * cov`.
     */
    fun guidedVariance(condVar: Tensor, uncondVar: Tensor, crossCov: Tensor, guidance: Double): Tensor = tensorScope {
        val vc = clampVar(condVar)
        val vu = clampVar(uncondVar)
        val cov = clampCov(crossCov, vc, vu)
        val g2 = guidance * guidance
        val oneMinusG = 1.0 - guidance
        val om2 = oneMinusG * oneMinusG
        val crossCoeff = 2.0 * guidance * oneMinusG
        clampVar(vc * g2 + vu * om2 + cov * crossCoeff)
    }

    /**
     * Spatial uncertainty score (Eq. 11, `output_uncertainty_score` in `img_refine.py`).
     * Input [variance] may be 4D `[B, C, H, W]` or 5D `[B, C, T, H, W]`.
     * Returns `[B, H_score, W_score]` (or `[B, T, H_score, W_score]` if 5D with `T > 1`, squeezed to 3D `[B, H_score, W_score]` for `T == 1`).
     */
    fun outputUncertaintyScore(variance: Tensor, patchSize: Int, resolution: String = "patch"): Tensor = tensorScope {
        val v4d = if (variance.ndim == 5) {
            // Average over temporal frames if T > 1, or squeeze T == 1
            if (variance.size(2) == 1L) variance.select(2, 0) else variance.mean(longArrayOf(2L), keepDim = false)
        } else variance
        val sensitivity = clampVar(v4d).sqrt().mean(longArrayOf(1L), keepDim = true) // [B, 1, H, W]
        when (resolution.lowercase()) {
            "patch" -> {
                val p = max(1, patchSize)
                if (p > 1 && sensitivity.size(2) >= p && sensitivity.size(3) >= p) {
                    sensitivity.avgPool2d(p, p).squeeze(1)
                } else {
                    sensitivity.squeeze(1)
                }
            }
            "latent" -> sensitivity.squeeze(1)
            else -> throw IllegalArgumentException("Unknown ProbFormer mask resolution: '$resolution' (expected 'patch' or 'latent')")
        }
    }

    /**
     * Selects the top `ceil(fraction * H * W)` spatial elements per batch item (Eq. 12, `top_mask`).
     * Uses stable descending ordering on CPU (score is tiny, e.g. 64x64 = 16 KB).
     * Returns binary FP32 mask of identical shape `[B, H, W]` on [score]'s device.
     */
    fun topMask(score: Tensor, fraction: Double): Tensor = tensorScope {
        require(score.ndim == 3 && fraction > 0.0 && fraction <= 1.0) {
            "Expected [B, H, W] score and fraction in (0, 1], got shape=${score.shape.contentToString()}, fraction=$fraction"
        }
        val b = score.size(0).toInt()
        val h = score.size(1).toInt()
        val w = score.size(2).toInt()
        val hw = h * w
        val k = ceil(fraction * hw).toInt().coerceIn(1, hw)
        val arr = score.float32().cpu().toFloatArray()
        for (v in arr) {
            if (!v.isFinite()) throw ArithmeticException("Non-finite ProbFormer spatial uncertainty score")
        }
        val maskArr = FloatArray(b * hw)
        val indices = Array(hw) { it }
        for (bi in 0 until b) {
            val base = bi * hw
            indices.sortWith { a, c ->
                val cmp = arr[base + c].compareTo(arr[base + a]) // descending
                if (cmp != 0) cmp else a.compareTo(c) // stable
            }
            for (rank in 0 until k) {
                maskArr[base + indices[rank]] = 1.0f
            }
        }
        Tensor.fromFloatArray(maskArr, b.toLong(), h.toLong(), w.toLong()).to(device = score.device)
    }

    /**
     * Expands a `[B, H_p, W_p]` patch mask back to target latent height/width `[B, H, W]`.
     */
    fun expandPatchMaskToLatent(patchMask: Tensor, patchSize: Int, targetH: Long, targetW: Long): Tensor = tensorScope {
        val p = max(1, patchSize).toLong()
        var m = if (p > 1L && (patchMask.size(1) != targetH || patchMask.size(2) != targetW)) {
            patchMask.repeatInterleave(p, dim = 1).repeatInterleave(p, dim = 2)
        } else {
            patchMask
        }
        if (m.size(1) != targetH || m.size(2) != targetW) {
            m = m.unsqueeze(1).interpolate2d(targetH, targetW, mode = "nearest").squeeze(1)
        }
        m
    }

    /**
     * Masked clean-component latent refinement update (Eq. 13, `inject_clean_update`):
     * - For Flow Matching (`x_sigma = (1 - sigma) * x0 + sigma * eps`):
     *   `x'_sigma = x_sigma + (1 - sigma) * strength * mask * (proposal - center)`
     * - For EDM / Discrete (`x_sigma = x0 + sigma * eps`):
     *   `x'_sigma = x_sigma + strength * mask * (proposal - center)`
     */
    fun injectCleanUpdate(
        latent: Tensor,
        center: Tensor,
        proposal: Tensor,
        sigma: Double,
        maskBHW: Tensor,
        strength: Double,
        isFlowMatching: Boolean = true,
    ): Tensor = tensorScope {
        val cleanWeight = if (isFlowMatching) (1.0 - sigma) * strength else strength
        val maskBroadcast = if (latent.ndim == 5) {
            maskBHW.unsqueeze(1).unsqueeze(2) // [B, 1, 1, H, W]
        } else {
            maskBHW.unsqueeze(1) // [B, 1, H, W]
        }
        val update = maskBroadcast.float32() * (proposal.float32() - center.float32()) * cleanWeight
        (latent.float32() + update).to(dtype = latent.dtype)
    }

    /**
     * Appendix C.1 uncertainty visualization: independently normalizes score to `[0, 1]`,
     * applies `log(1 + 10 * s) / log(11)`, and renders an RGB `[B, H, W, 3]` inferno heatmap tensor in `[0, 1]`.
     */
    fun renderUncertaintyHeatmap(scoreBHW: Tensor): Pair<Tensor, Tensor> = tensorScope {
        val b = scoreBHW.size(0).toInt()
        val h = scoreBHW.size(1).toInt()
        val w = scoreBHW.size(2).toInt()
        val hw = h * w
        val raw = scoreBHW.float32().cpu().toFloatArray()
        val normArr = FloatArray(b * hw)
        val rgbArr = FloatArray(b * hw * 3)
        val invLog11 = 1.0 / ln(11.0)

        for (bi in 0 until b) {
            val base = bi * hw
            var mn = Float.POSITIVE_INFINITY
            var mx = Float.NEGATIVE_INFINITY
            for (i in 0 until hw) {
                val v = raw[base + i]
                if (v.isFinite()) {
                    if (v < mn) mn = v
                    if (v > mx) mx = v
                }
            }
            val span = (mx - mn).toDouble()
            for (i in 0 until hw) {
                val v = raw[base + i]
                val s = if (!v.isFinite() || span <= 1e-12) 0.0 else ((v - mn) / span).coerceIn(0.0, 1.0)
                val mapped = (ln(1.0 + 10.0 * s) * invLog11).coerceIn(0.0, 1.0)
                normArr[base + i] = mapped.toFloat()
                val (r, g, bl) = infernoColor(mapped)
                val px = (base + i) * 3
                rgbArr[px] = r
                rgbArr[px + 1] = g
                rgbArr[px + 2] = bl
            }
        }
        val img = Tensor.fromFloatArray(rgbArr, b.toLong(), h.toLong(), w.toLong(), 3L)
        val normMask = Tensor.fromFloatArray(normArr, b.toLong(), h.toLong(), w.toLong())
        img to normMask
    }

    /** 6-stop perceptual inferno colormap for crisp uncertainty heatmaps (matching Fig. 3 of the paper). */
    private fun infernoColor(t: Double): Triple<Float, Float, Float> {
        val stops = arrayOf(
            floatArrayOf(0.001f, 0.000f, 0.014f), // 0.00 black-indigo
            floatArrayOf(0.258f, 0.039f, 0.406f), // 0.20 deep violet
            floatArrayOf(0.578f, 0.148f, 0.404f), // 0.40 magenta-plum
            floatArrayOf(0.865f, 0.317f, 0.226f), // 0.60 crimson-orange
            floatArrayOf(0.988f, 0.645f, 0.040f), // 0.80 amber-gold
            floatArrayOf(0.988f, 0.998f, 0.645f), // 1.00 pale yellow
        )
        val scaled = t.coerceIn(0.0, 1.0) * (stops.size - 1)
        val idx = scaled.toInt().coerceIn(0, stops.size - 2)
        val frac = (scaled - idx).toFloat()
        val a = stops[idx]
        val b = stops[idx + 1]
        return Triple(
            a[0] + (b[0] - a[0]) * frac,
            a[1] + (b[1] - a[1]) * frac,
            a[2] + (b[2] - a[2]) * frac,
        )
    }
}
