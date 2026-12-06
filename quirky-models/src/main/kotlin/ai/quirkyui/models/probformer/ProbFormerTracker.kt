package ai.quirkyui.models.probformer

import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*
import java.util.IdentityHashMap
import kotlin.math.abs

/**
 * Companion analytical uncertainty state attached to a live model [Tensor] during a
 * ProbFormer forward pass.
 *
 * - Single-branch mode (`crossCov == null`): [variance] has the exact same shape as the tensor.
 * - Paired CFG mode (`crossCov != null`): the tensor has batch dim `B = 2` (`[cond, uncond]`),
 *   [variance] has shape `[2, ...]`, and [crossCov] has shape `[1, ...]`.
 */
internal class DualMoment(
    val variance: Tensor,
    val crossCov: Tensor? = null,
) : AutoCloseable {
    override fun close() {
        if (!variance.isClosed) variance.close()
        crossCov?.let { if (!it.isClosed) it.close() }
    }
}

/**
 * Model-agnostic PyTorch-`__torch_dispatch__`-style analytical moment propagator for ProbFormer.
 *
 * Instead of duplicating model architectures, this listener attaches [DualMoment] companions
 * to tensors as a model runs its native `forward()` pass. Every op automatically propagates
 * first-order diagonal variance (and paired CFG cross-covariance when `B = 2`), while native
 * activations are inherently 100% bit-exact at every layer.
 *
 * Companion tensors share the exact RAII lifetime of their host tensors via [onTensorClosed],
 * keeping peak VRAM overhead constant `O(1)` across arbitrary transformer depths.
 */
internal class ProbFormerTracker(
    private val queryChunk: Int = 64,
    private val headChunk: Int = 4,
) : TensorDispatchListener, AutoCloseable {

    private val moments = IdentityHashMap<Tensor, DualMoment>()
    var enabled: Boolean = false

    fun attach(tensor: Tensor, variance: Tensor, crossCov: Tensor? = null) {
        TensorDispatchContext.withoutListener {
            val ownedV = untrackedScope { variance.float32() }
            val ownedC = crossCov?.let { untrackedScope { it.float32() } }
            setMoment(tensor, DualMoment(ownedV, ownedC))
        }
    }

    fun getVariance(tensor: Tensor): Tensor? {
        val m = moments[tensor] ?: return null
        return TensorDispatchContext.withoutListener { m.variance.float32() }
    }

    fun getCrossCov(tensor: Tensor): Tensor? {
        val m = moments[tensor]?.crossCov ?: return null
        return TensorDispatchContext.withoutListener { m.float32() }
    }

    fun clearAll() {
        TensorDispatchContext.withoutListener {
            val all = moments.values.toList()
            moments.clear()
            for (m in all) m.close()
        }
    }

    override fun close() = clearAll()

    private fun setMoment(tensor: Tensor, moment: DualMoment) {
        val prev = moments.put(tensor, moment)
        if (prev != null && prev !== moment) {
            prev.close()
        }
    }

    override fun onTensorClosed(tensor: Tensor) {
        val prev = moments.remove(tensor) ?: return
        TensorDispatchContext.withoutListener { prev.close() }
    }

    private inline fun propagate(crossinline block: () -> Unit) {
        if (!enabled) return
        TensorDispatchContext.withoutListener { block() }
    }

    private fun isPaired(m: DualMoment, tensor: Tensor): Boolean =
        m.crossCov != null && tensor.ndim >= 1 && tensor.size(0) == 2L && m.variance.size(0) == 2L

    private fun split2(t: Tensor): Pair<Tensor, Tensor> {
        val c = t.slice(0, 0, 1)
        val u = t.slice(0, 1, 2)
        return c to u
    }

    private fun splitBroadcast2(t: Tensor): Pair<Tensor, Tensor> {
        return if (t.ndim >= 1 && t.size(0) == 2L) split2(t) else (t to t)
    }

    private fun f32(t: Tensor): Tensor = if (t.dtype == DType.FLOAT32) t else t.float32()

    private fun compactStorage(t: Tensor): Tensor {
        // Large CUDA resting tensors (e.g. 4x-MLP [2, 4032, 8192]) use BF16 storage (identical 8-bit exponent range
        // as FP32, half the VRAM), while all propagation math runs in FP32 inside small row chunks.
        return if (t.device.isCuda && t.numel > 8_000_000L && t.dtype == DType.FLOAT32) {
            t.bfloat16()
        } else {
            t.clone()
        }
    }

    private fun combine2(vc: Tensor, vu: Tensor, cov: Tensor): DualMoment = untrackedScope {
        val vCat = Tensor.cat(listOf(vc, vu), dim = 0)
        val vStored = if (vCat.device.isCuda && vCat.numel > 8_000_000L && vCat.dtype == DType.FLOAT32) {
            vCat.bfloat16().also { vCat.close() }
        } else vCat
        DualMoment(vStored, compactStorage(cov))
    }

    private fun single(v: Tensor): DualMoment = untrackedScope { DualMoment(compactStorage(v), null) }

    private fun normDim(dim: Long, ndim: Int): Long = if (dim < 0) dim + ndim else dim

    private fun reshapeCovDims(dims: LongArray, cov: Tensor): LongArray? {
        if (dims.isEmpty()) return null
        if (dims[0] == 2L && cov.size(0) == 1L) {
            return dims.copyOf().also { it[0] = 1L }
        }
        if (dims[0] == 1L || dims[0] == -1L) return dims
        return null
    }

    // ==================== Conversion & Shape / View Ops ====================

    override fun onTo(input: Tensor, output: Tensor, device: Device?, dtype: DType?) = propagate {
        val m = moments[input] ?: return@propagate
        val targetDev = device ?: m.variance.device
        val nextM = untrackedScope {
            val v = if (m.variance.device == targetDev) m.variance.clone() else m.variance.to(device = targetDev, dtype = DType.FLOAT32)
            val c = m.crossCov?.let { if (it.device == targetDev) it.clone() else it.to(device = targetDev, dtype = DType.FLOAT32) }
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onClone(input: Tensor, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        setMoment(output, untrackedScope { DualMoment(m.variance.clone(), m.crossCov?.clone()) })
    }

    override fun onContiguous(input: Tensor, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        setMoment(output, untrackedScope { DualMoment(m.variance.contiguous(), m.crossCov?.contiguous()) })
    }

    override fun onReshape(input: Tensor, output: Tensor, dims: LongArray) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = untrackedScope {
            val v = m.variance.reshape(*dims)
            val c = m.crossCov?.let { cov ->
                reshapeCovDims(dims, cov)?.let { cd -> runCatching { cov.reshape(*cd) }.getOrNull() }
            }
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onPermute(input: Tensor, output: Tensor, dims: LongArray) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = untrackedScope {
            val v = m.variance.permute(*dims)
            val c = if (m.crossCov != null && dims.isNotEmpty() && dims[0] == 0L) m.crossCov.permute(*dims) else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onTranspose(input: Tensor, output: Tensor, dim0: Long, dim1: Long) = propagate {
        val m = moments[input] ?: return@propagate
        val nd = input.ndim
        val d0 = normDim(dim0, nd); val d1 = normDim(dim1, nd)
        val nextM = untrackedScope {
            val v = m.variance.transpose(dim0, dim1)
            val c = if (m.crossCov != null && d0 != 0L && d1 != 0L) m.crossCov.transpose(dim0, dim1) else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onUnsqueeze(input: Tensor, output: Tensor, dim: Long) = propagate {
        val m = moments[input] ?: return@propagate
        val d = normDim(dim, input.ndim + 1)
        val nextM = untrackedScope {
            val v = m.variance.unsqueeze(dim)
            val c = if (m.crossCov != null && d != 0L) m.crossCov.unsqueeze(dim) else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onSqueeze(input: Tensor, output: Tensor, dim: Long?) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = untrackedScope {
            val v = if (dim == null) m.variance.squeeze() else m.variance.squeeze(dim)
            val c = if (m.crossCov != null) {
                if (dim != null) {
                    val d = normDim(dim, input.ndim)
                    if (d != 0L) m.crossCov.squeeze(dim) else null
                } else {
                    val target = output.shape
                    if (target.isNotEmpty() && target[0] == 2L) {
                        val cShape = target.copyOf().also { it[0] = 1L }
                        runCatching { m.crossCov.reshape(*cShape) }.getOrNull()
                    } else null
                }
            } else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onExpand(input: Tensor, output: Tensor, dims: LongArray) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = untrackedScope {
            val v = m.variance.expand(*dims)
            val c = m.crossCov?.let { cov ->
                reshapeCovDims(dims, cov)?.let { cd -> runCatching { cov.expand(*cd) }.getOrNull() }
            }
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onRepeat(input: Tensor, output: Tensor, repeats: LongArray) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = untrackedScope {
            val v = m.variance.repeat(*repeats)
            val c = if (m.crossCov != null && repeats.isNotEmpty() && repeats[0] == 1L) m.crossCov.repeat(*repeats) else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onRepeatInterleave(input: Tensor, output: Tensor, repeats: Long, dim: Long) = propagate {
        val m = moments[input] ?: return@propagate
        val d = normDim(dim, input.ndim)
        val nextM = untrackedScope {
            val v = m.variance.repeatInterleave(repeats, dim)
            val c = if (m.crossCov != null && d != 0L) m.crossCov.repeatInterleave(repeats, dim) else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onSlice(input: Tensor, output: Tensor, dim: Long, start: Long, end: Long, step: Long) = propagate {
        val m = moments[input] ?: return@propagate
        val d = normDim(dim, input.ndim)
        val nextM = untrackedScope {
            val v = m.variance.slice(dim, start, end, step)
            val c = if (m.crossCov != null && d != 0L) m.crossCov.slice(dim, start, end, step) else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onSelect(input: Tensor, output: Tensor, dim: Long, index: Long) = propagate {
        val m = moments[input] ?: return@propagate
        val d = normDim(dim, input.ndim)
        val nextM = untrackedScope {
            val v = m.variance.select(dim, index)
            val c = if (m.crossCov != null && d != 0L) m.crossCov.select(dim, index) else null
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onChunk(input: Tensor, outputs: List<Tensor>, chunks: Int, dim: Long) = propagate {
        val m = moments[input] ?: return@propagate
        val d = normDim(dim, input.ndim)
        val vChunks = untrackedScope { m.variance.chunk(chunks, dim) }
        val cChunks = if (m.crossCov != null && d != 0L) untrackedScope { m.crossCov.chunk(chunks, dim) } else null
        for (i in outputs.indices) {
            setMoment(outputs[i], DualMoment(vChunks[i], cChunks?.get(i)))
        }
    }

    override fun onPad(input: Tensor, output: Tensor, pads: LongArray, mode: String, value: Double) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = untrackedScope {
            val v = m.variance.pad(pads, "constant", 0.0)
            val c = m.crossCov?.pad(pads, "constant", 0.0)
            DualMoment(v, c)
        }
        setMoment(output, nextM)
    }

    override fun onCat(inputs: List<Tensor>, output: Tensor, dim: Long) = propagate {
        val ms = inputs.map { moments[it] }
        if (ms.all { it == null }) return@propagate
        val d = normDim(dim, output.ndim)
        val hasCov = d != 0L && ms.any { it?.crossCov != null }
        val nextM = untrackedScope {
            tensorScope {
                val vList = inputs.indices.map { i ->
                    ms[i]?.variance?.let { f32(it) } ?: Tensor.zeros(*inputs[i].shape, dtype = DType.FLOAT32, device = output.device)
                }
                val vCat = compactStorage(Tensor.cat(vList, dim))
                val cCat = if (hasCov) {
                    val cList = inputs.indices.map { i ->
                        ms[i]?.crossCov?.let { f32(it) } ?: run {
                            val s = inputs[i].shape.copyOf().also { it[0] = 1L }
                            Tensor.zeros(*s, dtype = DType.FLOAT32, device = output.device)
                        }
                    }
                    compactStorage(Tensor.cat(cList, dim))
                } else null
                keep(vCat); cCat?.let { keep(it) }
                DualMoment(vCat, cCat)
            }
        }
        setMoment(output, nextM)
    }

    override fun onStack(inputs: List<Tensor>, output: Tensor, dim: Long) = propagate {
        val ms = inputs.map { moments[it] }
        if (ms.all { it == null }) return@propagate
        val d = normDim(dim, output.ndim)
        val hasCov = d != 0L && ms.any { it?.crossCov != null }
        val nextM = untrackedScope {
            tensorScope {
                val vList = inputs.indices.map { i ->
                    ms[i]?.variance?.let { f32(it) } ?: Tensor.zeros(*inputs[i].shape, dtype = DType.FLOAT32, device = output.device)
                }
                val vStk = compactStorage(Tensor.stack(vList, dim))
                val cStk = if (hasCov) {
                    val cList = inputs.indices.map { i ->
                        ms[i]?.crossCov?.let { f32(it) } ?: run {
                            val s = inputs[i].shape.copyOf().also { it[0] = 1L }
                            Tensor.zeros(*s, dtype = DType.FLOAT32, device = output.device)
                        }
                    }
                    compactStorage(Tensor.stack(cList, dim))
                } else null
                keep(vStk); cStk?.let { keep(it) }
                DualMoment(vStk, cStk)
            }
        }
        setMoment(output, nextM)
    }

    // ==================== Arithmetic & Residual Ops ====================

    private fun propagateAddOrSub(a: Tensor, b: Tensor, alpha: Double): DualMoment? {
        val ma = moments[a]; val mb = moments[b]
        if (ma == null && mb == null) return null
        val a2 = alpha * alpha
        return tensorScope {
            val va = ma?.variance?.let { f32(it) }
            val vb = mb?.variance?.let { f32(it) }?.let { if (abs(a2 - 1.0) < 1e-12) it else it * a2 }
            val vOut = when {
                va != null && vb != null -> ProbFormerMoments.clampVar(va + vb)
                va != null -> va.clone()
                else -> ProbFormerMoments.clampVar(vb!!)
            }
            val ca = ma?.crossCov?.let { f32(it) }
            val cb = mb?.crossCov?.let { f32(it) }?.let { if (abs(a2 - 1.0) < 1e-12) it else it * a2 }
            val cOut = when {
                ca != null && cb != null -> {
                    val (vc, vu) = split2(vOut)
                    ProbFormerMoments.clampCov(ca + cb, vc, vu)
                }
                ca != null -> {
                    val (vc, vu) = split2(vOut)
                    ProbFormerMoments.clampCov(ca, vc, vu)
                }
                cb != null -> {
                    val (vc, vu) = split2(vOut)
                    ProbFormerMoments.clampCov(cb, vc, vu)
                }
                else -> null
            }
            untrackedScope { DualMoment(compactStorage(vOut), cOut?.let { compactStorage(it) }) }
        }
    }

    override fun onAdd(a: Tensor, b: Tensor, alpha: Double, output: Tensor) = propagate {
        propagateAddOrSub(a, b, alpha)?.let { setMoment(output, it) }
    }

    override fun onSub(a: Tensor, b: Tensor, alpha: Double, output: Tensor) = propagate {
        propagateAddOrSub(a, b, alpha)?.let { setMoment(output, it) }
    }

    private fun propagateMul(a: Tensor, b: Tensor): DualMoment? {
        val ma = moments[a]; val mb = moments[b]
        if (ma == null && mb == null) return null
        return tensorScope {
            val paired = (ma != null && isPaired(ma, a)) || (mb != null && isPaired(mb, b))
            if (paired) {
                val (ac, au) = splitBroadcast2(a.float32())
                val (bc, bu) = splitBroadcast2(b.float32())
                val (vac, vau) = ma?.variance?.let { splitBroadcast2(f32(it)) } ?: (null to null)
                val (vbc, vbu) = mb?.variance?.let { splitBroadcast2(f32(it)) } ?: (null to null)
                val ca = ma?.crossCov?.let { f32(it) }; val cb = mb?.crossCov?.let { f32(it) }

                var vc: Tensor? = null
                var vu: Tensor? = null
                var cov: Tensor? = null
                if (vac != null && vau != null) {
                    vc = vac * (bc * bc)
                    vu = vau * (bu * bu)
                    if (ca != null) cov = ca * bc * bu
                }
                if (vbc != null && vbu != null) {
                    val termC = vbc * (ac * ac)
                    val termU = vbu * (au * au)
                    vc = if (vc == null) termC else vc + termC
                    vu = if (vu == null) termU else vu + termU
                    if (cb != null) {
                        val termCov = cb * ac * au
                        cov = if (cov == null) termCov else cov + termCov
                    }
                }
                val vcClamped = ProbFormerMoments.clampVar(vc!!)
                val vuClamped = ProbFormerMoments.clampVar(vu!!)
                val covClamped = if (cov != null) ProbFormerMoments.clampCov(cov, vcClamped, vuClamped)
                else Tensor.zeros(*vcClamped.shape, dtype = DType.FLOAT32, device = vcClamped.device)
                combine2(vcClamped, vuClamped, covClamped)
            } else {
                var v: Tensor? = null
                if (ma != null) {
                    val b32 = b.float32()
                    v = f32(ma.variance) * (b32 * b32)
                }
                if (mb != null) {
                    val a32 = a.float32()
                    val t = f32(mb.variance) * (a32 * a32)
                    v = if (v == null) t else v + t
                }
                single(ProbFormerMoments.clampVar(v!!))
            }
        }
    }

    override fun onMul(a: Tensor, b: Tensor, output: Tensor) = propagate {
        propagateMul(a, b)?.let { setMoment(output, it) }
    }

    override fun onDiv(a: Tensor, b: Tensor, output: Tensor) = propagate {
        val ma = moments[a]; val mb = moments[b]
        if (ma == null && mb == null) return@propagate
        val nextM = tensorScope {
            val b32 = b.float32()
            val invB2 = Tensor.ones(*b32.shape, dtype = DType.FLOAT32, device = b32.device) / (b32 * b32)
            var v: Tensor? = ma?.let { f32(it.variance) * invB2 }
            if (mb != null) {
                val a32 = a.float32()
                val term = f32(mb.variance) * (a32 * a32) * (invB2 * invB2)
                v = if (v == null) term else v + term
            }
            single(ProbFormerMoments.clampVar(v!!))
        }
        setMoment(output, nextM)
    }

    override fun onUnaryMinus(input: Tensor, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        setMoment(output, untrackedScope { DualMoment(m.variance.clone(), m.crossCov?.clone()) })
    }

    override fun onAddScalar(input: Tensor, scalar: Double, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        setMoment(output, untrackedScope { DualMoment(m.variance.clone(), m.crossCov?.clone()) })
    }

    override fun onMulScalar(input: Tensor, scalar: Double, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        val s2 = scalar * scalar
        val nextM = untrackedScope {
            DualMoment(m.variance * s2, m.crossCov?.let { it * s2 })
        }
        setMoment(output, nextM)
    }

    private fun propagateAddcmul(self: Tensor, t1: Tensor, t2: Tensor, value: Double): DualMoment? {
        val ms = moments[self]
        val prod = propagateMul(t1, t2)
        if (ms == null && prod == null) return null
        val v2 = value * value
        return try {
            tensorScope {
                val pV = prod?.variance?.let { f32(it) }?.let { if (abs(v2 - 1.0) < 1e-12) it else it * v2 }
                val sV = ms?.variance?.let { f32(it) }
                val vOut = when {
                    sV != null && pV != null -> ProbFormerMoments.clampVar(sV + pV)
                    sV != null -> sV.clone()
                    else -> ProbFormerMoments.clampVar(pV!!)
                }
                val sC = ms?.crossCov?.let { f32(it) }
                val pC = prod?.crossCov?.let { f32(it) }?.let { if (abs(v2 - 1.0) < 1e-12) it else it * v2 }
                val cOut = when {
                    sC != null && pC != null -> {
                        val (vc, vu) = split2(vOut)
                        ProbFormerMoments.clampCov(sC + pC, vc, vu)
                    }
                    sC != null -> {
                        val (vc, vu) = split2(vOut)
                        ProbFormerMoments.clampCov(sC, vc, vu)
                    }
                    pC != null -> {
                        val (vc, vu) = split2(vOut)
                        ProbFormerMoments.clampCov(pC, vc, vu)
                    }
                    else -> null
                }
                untrackedScope { DualMoment(compactStorage(vOut), cOut?.let { compactStorage(it) }) }
            }
        } finally {
            prod?.close()
        }
    }

    override fun onAddcmul(self: Tensor, t1: Tensor, t2: Tensor, value: Double, output: Tensor) = propagate {
        propagateAddcmul(self, t1, t2, value)?.let { setMoment(output, it) }
    }

    override fun onAddcmulInplace(self: Tensor, t1: Tensor, t2: Tensor, value: Double) = propagate {
        propagateAddcmul(self, t1, t2, value)?.let { setMoment(self, it) }
    }

    // ==================== Nonlinearities ====================

    private fun propagateUnaryGain(
        input: Tensor,
        m: DualMoment,
        gainFn: (Tensor) -> Tensor,
    ): DualMoment = tensorScope {
        val total = input.numel
        val width = input.size(-1)
        val chunkLimit = 4_000_000L
        if (isPaired(m, input)) {
            val (mcFull, muFull) = split2(input)
            val (vcFull, vuFull) = split2(m.variance)
            val covFull = m.crossCov!!
            val halfTotal = mcFull.numel
            if (halfTotal <= chunkLimit) {
                val gc = gainFn(mcFull); val gu = gainFn(muFull)
                val vc = ProbFormerMoments.clampVar((gc * gc) * vcFull.float32())
                val vu = ProbFormerMoments.clampVar((gu * gu) * vuFull.float32())
                val cov = ProbFormerMoments.clampCov(gc * gu * covFull.float32(), vc, vu)
                return@tensorScope combine2(vc, vu, cov)
            }
            val rows = halfTotal / width
            val chunkRows = maxOf(1L, chunkLimit / width)
            val fMC = mcFull.reshape(rows, width); val fMU = muFull.reshape(rows, width)
            val fVC = vcFull.reshape(rows, width); val fVU = vuFull.reshape(rows, width)
            val fCov = covFull.reshape(rows, width)
            val cParts = ArrayList<Tensor>(); val uParts = ArrayList<Tensor>(); val xParts = ArrayList<Tensor>()
            var r = 0L
            while (r < rows) {
                val stop = minOf(rows, r + chunkRows)
                val (oC, oU, oX) = tensorScope {
                    val gc = gainFn(fMC.slice(0, r, stop))
                    val gu = gainFn(fMU.slice(0, r, stop))
                    val vc = ProbFormerMoments.clampVar((gc * gc) * fVC.slice(0, r, stop).float32())
                    val vu = ProbFormerMoments.clampVar((gu * gu) * fVU.slice(0, r, stop).float32())
                    val cov = ProbFormerMoments.clampCov(gc * gu * fCov.slice(0, r, stop).float32(), vc, vu)
                    Triple(vc, vu, cov)
                }
                cParts.add(oC); uParts.add(oU); xParts.add(oX)
                r = stop
            }
            val halfShape = mcFull.shape
            combine2(
                Tensor.cat(cParts, dim = 0).reshape(*halfShape),
                Tensor.cat(uParts, dim = 0).reshape(*halfShape),
                Tensor.cat(xParts, dim = 0).reshape(*halfShape),
            )
        } else {
            if (total <= chunkLimit) {
                val g = gainFn(input)
                return@tensorScope single(ProbFormerMoments.clampVar((g * g) * m.variance.float32()))
            }
            val rows = total / width
            val chunkRows = maxOf(1L, chunkLimit / width)
            val fM = input.reshape(rows, width); val fV = m.variance.reshape(rows, width)
            val parts = ArrayList<Tensor>()
            var r = 0L
            while (r < rows) {
                val stop = minOf(rows, r + chunkRows)
                val part = tensorScope {
                    val g = gainFn(fM.slice(0, r, stop))
                    ProbFormerMoments.clampVar((g * g) * fV.slice(0, r, stop).float32())
                }
                parts.add(part)
                r = stop
            }
            single(Tensor.cat(parts, dim = 0).reshape(*input.shape))
        }
    }

    override fun onGelu(input: Tensor, approximate: Boolean, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        setMoment(output, propagateUnaryGain(input, m) { ProbFormerMoments.geluGain(it, approximate) })
    }

    override fun onSilu(input: Tensor, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        setMoment(output, propagateUnaryGain(input, m) { ProbFormerMoments.siluGain(it) })
    }

    override fun onSiluInplace(self: Tensor, preMeanSnapshot: Tensor?) = propagate {
        val m = moments[self] ?: return@propagate
        val snap = preMeanSnapshot ?: return@propagate
        setMoment(self, propagateUnaryGain(snap, m) { ProbFormerMoments.siluGain(it) })
    }

    override fun onSigmoid(input: Tensor, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        setMoment(output, propagateUnaryGain(input, m) { ProbFormerMoments.sigmoidGain(it) })
    }

    private fun propagateSitu(hidden: Tensor, gate: Tensor, mh: DualMoment?, mg: DualMoment?): DualMoment? {
        if (mh == null && mg == null) return null
        return tensorScope {
            val paired = (mh != null && isPaired(mh, hidden)) || (mg != null && isPaired(mg, gate))
            if (paired) {
                val (hc, hu) = split2(hidden); val (gc, gu) = split2(gate)
                val (vhc, vhu) = mh?.variance?.let { split2(it) } ?: run {
                    val z = Tensor.zeros(*hc.shape, dtype = DType.FLOAT32, device = hc.device); z to z
                }
                val (vgc, vgu) = mg?.variance?.let { split2(it) } ?: run {
                    val z = Tensor.zeros(*gc.shape, dtype = DType.FLOAT32, device = gc.device); z to z
                }
                val ch = mh?.crossCov ?: Tensor.zeros(*hc.shape, dtype = DType.FLOAT32, device = hc.device)
                val cg = mg?.crossCov ?: Tensor.zeros(*gc.shape, dtype = DType.FLOAT32, device = gc.device)
                val (vc, vu, cov) = ProbFormerMoments.situPairedMoments(hc, vhc, gc, vgc, hu, vhu, gu, vgu, ch, cg)
                combine2(vc, vu, cov)
            } else {
                val vh = mh?.variance ?: Tensor.zeros(*hidden.shape, dtype = DType.FLOAT32, device = hidden.device)
                val vg = mg?.variance ?: Tensor.zeros(*gate.shape, dtype = DType.FLOAT32, device = gate.device)
                single(ProbFormerMoments.situVar(hidden, vh, gate, vg))
            }
        }
    }

    override fun onSitu(hidden: Tensor, gate: Tensor, output: Tensor) = propagate {
        propagateSitu(hidden, gate, moments[hidden], moments[gate])?.let { setMoment(output, it) }
    }

    // ==================== Linear, Normalization, RoPE & Attention ====================

    override fun onLinear(input: Tensor, weight: Tensor, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = tensorScope {
            if (isPaired(m, input)) {
                val (vc0, vu0) = split2(m.variance)
                val (vc, vu, cov) = ProbFormerMoments.linearPairedMomentsRaw(weight, vc0, vu0, m.crossCov!!, output.device)
                combine2(vc, vu, cov)
            } else {
                single(ProbFormerMoments.linearVarRaw(weight, m.variance, output.device))
            }
        }
        setMoment(output, nextM)
    }

    override fun onCustomLinear(
        store: Any,
        layerPrefix: String,
        input: Tensor,
        output: Tensor,
        device: Device,
        inputAct: Int,
    ) = propagate {
        val weights = store as? WeightStore ?: return@propagate
        val m0 = moments[input] ?: return@propagate
        val nextM = tensorScope {
            if (isPaired(m0, input)) {
                val (mc, mu) = split2(input)
                val (vc0, vu0) = split2(m0.variance)
                val (vc, vu, cov) = ProbFormerMoments.linearWithInputActPaired(
                    weights = weights,
                    layerPrefix = layerPrefix,
                    condMean = mc,
                    uncondMean = mu,
                    condVar = vc0,
                    uncondVar = vu0,
                    crossCov = m0.crossCov!!,
                    device = device,
                    inputAct = inputAct,
                )
                combine2(vc, vu, cov)
            } else {
                single(
                    ProbFormerMoments.linearWithInputActSingle(
                        weights = weights,
                        layerPrefix = layerPrefix,
                        mean = input,
                        variance = m0.variance,
                        device = device,
                        inputAct = inputAct,
                    )
                )
            }
        }
        setMoment(output, nextM)
    }

    override fun onLayerNorm(input: Tensor, normalizedShape: LongArray, weight: Tensor?, eps: Double, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = tensorScope {
            if (isPaired(m, input)) {
                val (mc, mu) = split2(input)
                val (vc0, vu0) = split2(m.variance)
                val (vc, vu, cov) = ProbFormerMoments.layerNormPairedMoments(mc, vc0, mu, vu0, m.crossCov!!, weight, eps)
                combine2(vc, vu, cov)
            } else {
                single(ProbFormerMoments.layerNormVar(input, m.variance, weight, eps))
            }
        }
        setMoment(output, nextM)
    }

    override fun onRmsNorm(input: Tensor, weight: Tensor?, eps: Double, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = tensorScope {
            if (isPaired(m, input)) {
                val (mc, mu) = split2(input)
                val (vc0, vu0) = split2(m.variance)
                val (vc, vu, cov) = ProbFormerMoments.rmsNormPairedMoments(mc, vc0, mu, vu0, m.crossCov!!, weight, eps)
                combine2(vc, vu, cov)
            } else {
                single(ProbFormerMoments.rmsNormVar(input, m.variance, weight, eps))
            }
        }
        setMoment(output, nextM)
    }

    override fun onAdaLayerNorm(input: Tensor, scale: Tensor, shift: Tensor, eps: Double, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = tensorScope {
            val sPlus1 = scale.float32() + 1.0
            if (isPaired(m, input)) {
                val (mc, mu) = split2(input)
                val (vc0, vu0) = split2(m.variance)
                val (sc, su) = splitBroadcast2(sPlus1)
                val (lnC, lnU, lnX) = ProbFormerMoments.layerNormPairedMoments(mc, vc0, mu, vu0, m.crossCov!!, null, eps)
                val (vc, vu, cov) = ProbFormerMoments.affinePairedMoments(lnC, lnU, lnX, sc, su)
                combine2(vc, vu, cov)
            } else {
                val lnV = ProbFormerMoments.layerNormVar(input, m.variance, null, eps)
                single(ProbFormerMoments.affineVar(lnV, sPlus1))
            }
        }
        setMoment(output, nextM)
    }

    override fun onAdaRmsNorm(input: Tensor, weight: Tensor?, scale: Tensor, shift: Tensor, eps: Double, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = tensorScope {
            val sPlus1 = scale.float32() + 1.0
            if (isPaired(m, input)) {
                val (mc, mu) = split2(input)
                val (vc0, vu0) = split2(m.variance)
                val (sc, su) = splitBroadcast2(sPlus1)
                val (rnC, rnU, rnX) = ProbFormerMoments.rmsNormPairedMoments(mc, vc0, mu, vu0, m.crossCov!!, weight, eps)
                val (vc, vu, cov) = ProbFormerMoments.affinePairedMoments(rnC, rnU, rnX, sc, su)
                combine2(vc, vu, cov)
            } else {
                val rnV = ProbFormerMoments.rmsNormVar(input, m.variance, weight, eps)
                single(ProbFormerMoments.affineVar(rnV, sPlus1))
            }
        }
        setMoment(output, nextM)
    }

    override fun onApplyRopeSplitHalf(input: Tensor, freqsCis: Tensor, output: Tensor) = propagate {
        val m = moments[input] ?: return@propagate
        val nextM = tensorScope {
            val v = ProbFormerMoments.ropeSplitHalf(m.variance, freqsCis, clampNonNeg = true)
            val c = m.crossCov?.let { cov ->
                val (vc, vu) = split2(v)
                ProbFormerMoments.clampCov(ProbFormerMoments.ropeSplitHalf(cov, freqsCis, clampNonNeg = false), vc, vu)
            }
            untrackedScope { DualMoment(v.clone(), c?.clone()) }
        }
        setMoment(output, nextM)
    }

    override fun onRmsRopeSplitHalfQK(
        qIn: Tensor,
        kIn: Tensor,
        qWeight: Tensor?,
        kWeight: Tensor?,
        freqsCis: Tensor,
        eps: Double,
        qOut: Tensor,
        kOut: Tensor,
    ) = propagate {
        fun propOne(inp: Tensor, w: Tensor?, out: Tensor) {
            val m = moments[inp] ?: return
            val nextM = tensorScope {
                if (isPaired(m, inp)) {
                    val (mc, mu) = split2(inp)
                    val (vc0, vu0) = split2(m.variance)
                    val (rnC, rnU, rnX) = ProbFormerMoments.rmsNormPairedMoments(mc, vc0, mu, vu0, m.crossCov!!, w, eps)
                    val rC = ProbFormerMoments.ropeSplitHalf(rnC, freqsCis, clampNonNeg = true)
                    val rU = ProbFormerMoments.ropeSplitHalf(rnU, freqsCis, clampNonNeg = true)
                    val rX = ProbFormerMoments.clampCov(ProbFormerMoments.ropeSplitHalf(rnX, freqsCis, clampNonNeg = false), rC, rU)
                    combine2(rC, rU, rX)
                } else {
                    val rn = ProbFormerMoments.rmsNormVar(inp, m.variance, w, eps)
                    single(ProbFormerMoments.ropeSplitHalf(rn, freqsCis, clampNonNeg = true))
                }
            }
            setMoment(out, nextM)
        }
        propOne(qIn, qWeight, qOut)
        propOne(kIn, kWeight, kOut)
    }

    override fun onSdpa(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attnMask: Tensor?,
        isCausal: Boolean,
        scale: Double?,
        output: Tensor,
    ) = propagate {
        val mq = moments[q]; val mk = moments[k]; val mv = moments[v]
        if (mq == null && mk == null && mv == null) return@propagate
        val nextM = tensorScope {
            val paired = (mq != null && isPaired(mq, q)) || (mk != null && isPaired(mk, k)) || (mv != null && isPaired(mv, v))
            if (paired) {
                val (qc, qu) = split2(q); val (kc, ku) = split2(k); val (vcM, vuM) = split2(v)
                val (qvc, qvu) = mq?.variance?.let { split2(it) } ?: run {
                    val z = Tensor.zeros(*qc.shape, dtype = DType.FLOAT32, device = qc.device); z to z
                }
                val qcov = mq?.crossCov ?: Tensor.zeros(*qc.shape, dtype = DType.FLOAT32, device = qc.device)
                val kPair = mk?.variance?.let { split2(it) }
                val vPair = mv?.variance?.let { split2(it) }
                val mPair = attnMask?.let { splitBroadcast2(it) }
                val (ovc, ovu, ocov) = ProbFormerMoments.attentionPairedMoments(
                    qc, kc, vcM, qvc, kPair?.first, vPair?.first,
                    qu, ku, vuM, qvu, kPair?.second, vPair?.second,
                    qcov, mk?.crossCov, mv?.crossCov,
                    attnMaskC = mPair?.first,
                    attnMaskU = mPair?.second,
                    queryChunk = queryChunk,
                    headChunk = headChunk,
                )
                combine2(ovc, ovu, ocov)
            } else {
                val qv = mq?.variance ?: Tensor.zeros(*q.shape, dtype = DType.FLOAT32, device = q.device)
                val outV = ProbFormerMoments.attentionVariance(
                    q, k, v, qv, mk?.variance, mv?.variance,
                    attnMask = attnMask,
                    queryChunk = queryChunk,
                    headChunk = headChunk,
                )
                single(outV)
            }
        }
        setMoment(output, nextM)
    }
}
