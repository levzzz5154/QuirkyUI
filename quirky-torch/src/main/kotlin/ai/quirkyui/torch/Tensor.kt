package ai.quirkyui.torch

import java.lang.ref.Cleaner
import java.util.concurrent.atomic.AtomicLong

class Tensor internal constructor(
    handle: Long,
    autoTrack: Boolean = true,
) : AutoCloseable {

    private class NativeState(handle: Long) : Runnable {
        val ptr = AtomicLong(handle)
        override fun run() {
            val h = ptr.getAndSet(0L)
            if (h != 0L) {
                NativeTorch.deleteTensor(h)
            }
        }
    }

    private val state = NativeState(handle)
    private val cleanable = cleaner.register(this, state)

    init {
        if (handle == 0L) {
            throw TorchException("Native tensor allocation returned null handle")
        }
        if (autoTrack) {
            TensorScope.currentOrNull()?.track(this)
        }
    }

    val handle: Long
        get() {
            val h = state.ptr.get()
            if (h == 0L) throw TorchException("Tensor has already been closed")
            return h
        }

    val isClosed: Boolean get() = state.ptr.get() == 0L

    override fun close() {
        if (TensorDispatchContext.hasActiveListeners) {
            TensorDispatchContext.onTensorClosed(this)
        }
        cleanable.clean()
    }

    /** Detaches this tensor from the current [TensorScope] so it survives scope exit. */
    fun detachFromScope(): Tensor {
        TensorScope.currentOrNull()?.keep(this)
        return this
    }

    // ---- Metadata ----

    val shape: LongArray get() = NativeTorch.shape(handle)
    val ndim: Int get() = shape.size
    val numel: Long get() = NativeTorch.numel(handle)
    val nbytes: Long get() = NativeTorch.nbytes(handle)
    val dtype: DType get() = DType.fromCode(NativeTorch.dtype(handle))
    val device: Device get() = Device(NativeTorch.deviceType(handle), NativeTorch.deviceIndex(handle))

    fun size(dim: Int): Long {
        val s = shape
        val idx = if (dim < 0) s.size + dim else dim
        return s[idx]
    }

    fun toFloatArray(): FloatArray = NativeTorch.toFloatArray(handle)
    fun toByteArray(): ByteArray = NativeTorch.toByteArray(handle)
    fun toLongArray(): LongArray = NativeTorch.toLongArray(handle)
    fun itemDouble(): Double = NativeTorch.itemDouble(handle)
    fun itemFloat(): Float = NativeTorch.itemDouble(handle).toFloat()
    fun itemLong(): Long = NativeTorch.itemLong(handle)

    // ---- Conversion ----

    fun to(device: Device? = null, dtype: DType? = null): Tensor =
        Tensor(NativeTorch.to(handle, dtype?.code ?: -1, device?.type ?: -1, device?.index ?: 0)).also { out ->
            TensorDispatchContext.currentOrNull()?.onTo(this, out, device, dtype)
        }

    fun to(dtype: DType): Tensor = to(device = null, dtype = dtype)
    fun to(device: Device): Tensor = to(device = device, dtype = null)
    fun cpu(): Tensor = to(device = Device.CPU)
    fun cuda(index: Int = 0): Tensor = to(device = Device.CUDA(index))
    fun float32(): Tensor = to(dtype = DType.FLOAT32)
    fun float16(): Tensor = to(dtype = DType.FLOAT16)
    fun bfloat16(): Tensor = to(dtype = DType.BFLOAT16)
    fun clone(): Tensor = Tensor(NativeTorch.clone(handle)).also { out ->
        TensorDispatchContext.currentOrNull()?.onClone(this, out)
    }
    fun contiguous(): Tensor = Tensor(NativeTorch.contiguous(handle)).also { out ->
        TensorDispatchContext.currentOrNull()?.onContiguous(this, out)
    }

    /** Copies [src] into this tensor in place (non-blocking on GPU; safe for CUDA Graph static input buffers). */
    fun copyFromInPlace(src: Tensor): Tensor {
        NativeTorch.copyInPlace(handle, src.handle)
        return this
    }

    /** Fills this tensor with [value] in place on its device (zero host→GPU pageable memcpy). */
    fun fillScalarInPlace(value: Double): Tensor {
        NativeTorch.fillScalarInPlace(handle, value)
        return this
    }

    /** Copies [src] into `this.slice(dim, start, start + src.size(dim))` in-place. */
    fun sliceCopyInPlace(dim: Long, start: Long, src: Tensor): Tensor {
        NativeTorch.sliceCopyInPlace(handle, dim, start, src.handle)
        return this
    }

    /** Adds `alpha * src` into `this.slice(dim, start, start + src.size(dim))` in-place. */
    fun sliceAddInPlace(dim: Long, start: Long, src: Tensor, alpha: Double = 1.0): Tensor {
        NativeTorch.sliceAddInPlace(handle, dim, start, src.handle, alpha)
        return this
    }

    fun flip(vararg dims: Long): Tensor = Tensor(NativeTorch.flip(handle, dims))

    // ---- Shape & Indexing ----

    fun reshape(vararg dims: Long): Tensor = Tensor(NativeTorch.reshape(handle, dims)).also { out ->
        TensorDispatchContext.currentOrNull()?.onReshape(this, out, dims)
    }
    fun view(vararg dims: Long): Tensor = reshape(*dims)
    fun permute(vararg dims: Long): Tensor = Tensor(NativeTorch.permute(handle, dims)).also { out ->
        TensorDispatchContext.currentOrNull()?.onPermute(this, out, dims)
    }
    fun transpose(dim0: Long, dim1: Long): Tensor = Tensor(NativeTorch.transpose(handle, dim0, dim1)).also { out ->
        TensorDispatchContext.currentOrNull()?.onTranspose(this, out, dim0, dim1)
    }
    fun unsqueeze(dim: Long): Tensor = Tensor(NativeTorch.unsqueeze(handle, dim)).also { out ->
        TensorDispatchContext.currentOrNull()?.onUnsqueeze(this, out, dim)
    }
    fun squeeze(): Tensor = Tensor(NativeTorch.squeeze(handle, -999L)).also { out ->
        TensorDispatchContext.currentOrNull()?.onSqueeze(this, out, null)
    }
    fun squeeze(dim: Long): Tensor = Tensor(NativeTorch.squeeze(handle, dim)).also { out ->
        TensorDispatchContext.currentOrNull()?.onSqueeze(this, out, dim)
    }
    fun expand(vararg dims: Long): Tensor = Tensor(NativeTorch.expand(handle, dims)).also { out ->
        TensorDispatchContext.currentOrNull()?.onExpand(this, out, dims)
    }
    fun repeat(vararg repeats: Long): Tensor = Tensor(NativeTorch.repeat(handle, repeats)).also { out ->
        TensorDispatchContext.currentOrNull()?.onRepeat(this, out, repeats)
    }
    fun repeatInterleave(repeats: Long, dim: Long): Tensor = Tensor(NativeTorch.repeatInterleave(handle, repeats, dim)).also { out ->
        TensorDispatchContext.currentOrNull()?.onRepeatInterleave(this, out, repeats, dim)
    }

    fun slice(dim: Long, start: Long = Long.MIN_VALUE, end: Long = Long.MAX_VALUE, step: Long = 1L): Tensor =
        Tensor(NativeTorch.slice(handle, dim, start, end, step)).also { out ->
            TensorDispatchContext.currentOrNull()?.onSlice(this, out, dim, start, end, step)
        }

    fun select(dim: Long, index: Long): Tensor = Tensor(NativeTorch.select(handle, dim, index)).also { out ->
        TensorDispatchContext.currentOrNull()?.onSelect(this, out, dim, index)
    }
    fun indexSelect(dim: Long, indices: Tensor): Tensor = Tensor(NativeTorch.indexSelect(handle, dim, indices.handle))

    fun chunk(chunks: Int, dim: Long = 0): List<Tensor> =
        NativeTorch.chunk(handle, chunks.toLong(), dim).map { Tensor(it) }.also { outs ->
            TensorDispatchContext.currentOrNull()?.onChunk(this, outs, chunks, dim)
        }

    fun pad(pads: LongArray, mode: String = "constant", value: Double = 0.0): Tensor =
        Tensor(NativeTorch.pad(handle, pads, mode, value)).also { out ->
            TensorDispatchContext.currentOrNull()?.onPad(this, out, pads, mode, value)
        }

    // ---- Elementwise & Math ----

    operator fun plus(other: Tensor): Tensor = Tensor(NativeTorch.add(handle, other.handle, 1.0)).also { out ->
        TensorDispatchContext.currentOrNull()?.onAdd(this, other, 1.0, out)
    }
    operator fun minus(other: Tensor): Tensor = Tensor(NativeTorch.sub(handle, other.handle, 1.0)).also { out ->
        TensorDispatchContext.currentOrNull()?.onSub(this, other, 1.0, out)
    }
    operator fun times(other: Tensor): Tensor = Tensor(NativeTorch.mul(handle, other.handle)).also { out ->
        TensorDispatchContext.currentOrNull()?.onMul(this, other, out)
    }
    operator fun div(other: Tensor): Tensor = Tensor(NativeTorch.div(handle, other.handle)).also { out ->
        TensorDispatchContext.currentOrNull()?.onDiv(this, other, out)
    }
    operator fun unaryMinus(): Tensor = Tensor(NativeTorch.unaryOp(handle, 0)).also { out ->
        TensorDispatchContext.currentOrNull()?.onUnaryMinus(this, out)
    }

    operator fun plus(scalar: Double): Tensor = Tensor(NativeTorch.addScalar(handle, scalar)).also { out ->
        TensorDispatchContext.currentOrNull()?.onAddScalar(this, scalar, out)
    }
    operator fun plus(scalar: Float): Tensor = plus(scalar.toDouble())
    operator fun minus(scalar: Double): Tensor = Tensor(NativeTorch.addScalar(handle, -scalar)).also { out ->
        TensorDispatchContext.currentOrNull()?.onAddScalar(this, -scalar, out)
    }
    operator fun minus(scalar: Float): Tensor = minus(scalar.toDouble())
    operator fun times(scalar: Double): Tensor = Tensor(NativeTorch.mulScalar(handle, scalar)).also { out ->
        TensorDispatchContext.currentOrNull()?.onMulScalar(this, scalar, out)
    }
    operator fun times(scalar: Float): Tensor = times(scalar.toDouble())
    operator fun div(scalar: Double): Tensor = Tensor(NativeTorch.mulScalar(handle, 1.0 / scalar)).also { out ->
        TensorDispatchContext.currentOrNull()?.onMulScalar(this, 1.0 / scalar, out)
    }
    operator fun div(scalar: Float): Tensor = div(scalar.toDouble())

    fun add(other: Tensor, alpha: Double = 1.0): Tensor = Tensor(NativeTorch.add(handle, other.handle, alpha)).also { out ->
        TensorDispatchContext.currentOrNull()?.onAdd(this, other, alpha, out)
    }
    fun sub(other: Tensor, alpha: Double = 1.0): Tensor = Tensor(NativeTorch.sub(handle, other.handle, alpha)).also { out ->
        TensorDispatchContext.currentOrNull()?.onSub(this, other, alpha, out)
    }
    fun addcmul(t1: Tensor, t2: Tensor, value: Double = 1.0): Tensor =
        Tensor(NativeTorch.addcmul(handle, t1.handle, t2.handle, value)).also { out ->
            TensorDispatchContext.currentOrNull()?.onAddcmul(this, t1, t2, value, out)
        }

    /** In-place `this += value * t1 * t2` (zero allocation for residual connections). */
    fun addcmulInplace(t1: Tensor, t2: Tensor, value: Double = 1.0): Tensor {
        NativeTorch.addcmulInplace(handle, t1.handle, t2.handle, value)
        TensorDispatchContext.currentOrNull()?.onAddcmulInplace(this, t1, t2, value)
        return this
    }

    fun pow(exp: Double): Tensor = Tensor(NativeTorch.powScalar(handle, exp))
    fun abs(): Tensor = Tensor(NativeTorch.unaryOp(handle, 1))
    fun sqrt(): Tensor = Tensor(NativeTorch.unaryOp(handle, 2))
    fun rsqrt(): Tensor = Tensor(NativeTorch.unaryOp(handle, 3))
    fun exp(): Tensor = Tensor(NativeTorch.unaryOp(handle, 4))
    fun log(): Tensor = Tensor(NativeTorch.unaryOp(handle, 5))
    fun sin(): Tensor = Tensor(NativeTorch.unaryOp(handle, 6))
    fun cos(): Tensor = Tensor(NativeTorch.unaryOp(handle, 7))
    fun tanh(): Tensor = Tensor(NativeTorch.unaryOp(handle, 8))
    fun silu(): Tensor = Tensor(NativeTorch.unaryOp(handle, 9)).also { out ->
        TensorDispatchContext.currentOrNull()?.onSilu(this, out)
    }
    /** In-place `this = silu(this)` (avoids allocating a duplicate full-resolution activation buffer in VAEs). */
    fun siluInplace(): Tensor {
        val listener = TensorDispatchContext.currentOrNull()
        val snap = if (listener != null) TensorDispatchContext.withoutListener { clone() } else null
        NativeTorch.siluInplace(handle)
        if (listener != null) {
            try {
                listener.onSiluInplace(this, snap)
            } finally {
                snap?.close()
            }
        }
        return this
    }
    fun gelu(approximate: Boolean = false): Tensor = Tensor(NativeTorch.unaryOp(handle, if (approximate) 11 else 10)).also { out ->
        TensorDispatchContext.currentOrNull()?.onGelu(this, approximate, out)
    }
    fun relu(): Tensor = Tensor(NativeTorch.unaryOp(handle, 12))
    fun sigmoid(): Tensor = Tensor(NativeTorch.unaryOp(handle, 13)).also { out ->
        TensorDispatchContext.currentOrNull()?.onSigmoid(this, out)
    }
    fun erf(): Tensor = Tensor(NativeTorch.unaryOp(handle, 14))
    fun floor(): Tensor = Tensor(NativeTorch.unaryOp(handle, 15))
    fun ceil(): Tensor = Tensor(NativeTorch.unaryOp(handle, 16))
    fun round(): Tensor = Tensor(NativeTorch.unaryOp(handle, 17))

    fun clamp(min: Double? = null, max: Double? = null): Tensor =
        Tensor(NativeTorch.clamp(handle, min ?: 0.0, min != null, max ?: 0.0, max != null))

    fun softmax(dim: Long = -1): Tensor = Tensor(NativeTorch.softmax(handle, dim))
    fun mean(dims: LongArray = longArrayOf(), keepDim: Boolean = false): Tensor =
        Tensor(NativeTorch.mean(handle, dims, keepDim))
    fun sum(dims: LongArray = longArrayOf(), keepDim: Boolean = false): Tensor =
        Tensor(NativeTorch.sum(handle, dims, keepDim))
    fun argmax(dim: Long = -1, keepDim: Boolean = false): Tensor =
        Tensor(NativeTorch.argmax(handle, dim, keepDim))

    fun tril(diagonal: Long = 0): Tensor = Tensor(NativeTorch.tril(handle, diagonal))
    fun triu(diagonal: Long = 0): Tensor = Tensor(NativeTorch.triu(handle, diagonal))

    // ---- Linear Algebra & NN Ops ----

    fun matmul(other: Tensor): Tensor = Tensor(NativeTorch.matmul(handle, other.handle))

    fun linear(weight: Tensor, bias: Tensor? = null): Tensor =
        Tensor(NativeTorch.linear(handle, weight.handle, bias?.handle ?: 0L)).also { out ->
            TensorDispatchContext.currentOrNull()?.onLinear(this, weight, out)
        }

    fun conv2d(
        weight: Tensor,
        bias: Tensor? = null,
        stride: Pair<Int, Int> = 1 to 1,
        padding: Pair<Int, Int> = 0 to 0,
        dilation: Pair<Int, Int> = 1 to 1,
        groups: Int = 1,
    ): Tensor = Tensor(
        NativeTorch.conv2d(
            handle, weight.handle, bias?.handle ?: 0L,
            stride.first.toLong(), stride.second.toLong(),
            padding.first.toLong(), padding.second.toLong(),
            dilation.first.toLong(), dilation.second.toLong(),
            groups.toLong(),
        )
    )

    fun convTranspose2d(
        weight: Tensor,
        bias: Tensor? = null,
        stride: Pair<Int, Int> = 1 to 1,
        padding: Pair<Int, Int> = 0 to 0,
        outputPadding: Pair<Int, Int> = 0 to 0,
        dilation: Pair<Int, Int> = 1 to 1,
        groups: Int = 1,
    ): Tensor = Tensor(
        NativeTorch.convTranspose2d(
            handle, weight.handle, bias?.handle ?: 0L,
            stride.first.toLong(), stride.second.toLong(),
            padding.first.toLong(), padding.second.toLong(),
            outputPadding.first.toLong(), outputPadding.second.toLong(),
            dilation.first.toLong(), dilation.second.toLong(),
            groups.toLong(),
        )
    )

    fun maxPool2d(
        kernelSize: Int,
        stride: Int = kernelSize,
        padding: Int = 0,
    ): Tensor = Tensor(
        NativeTorch.maxPool2d(
            handle,
            kernelSize.toLong(), kernelSize.toLong(),
            stride.toLong(), stride.toLong(),
            padding.toLong(), padding.toLong(),
        )
    )

    /** 2D orthonormal real FFT circular low-pass filter on the last 2 dims `[..., H, W]` (`cutoff` in `[0, 0.5]`). */
    fun fftLowPass2d(cutoff: Double): Tensor = Tensor(NativeTorch.fftLowPass2d(handle, cutoff))

    fun conv3d(
        weight: Tensor,
        bias: Tensor? = null,
        stride: Triple<Int, Int, Int> = Triple(1, 1, 1),
        padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
        dilation: Triple<Int, Int, Int> = Triple(1, 1, 1),
        groups: Int = 1,
    ): Tensor = Tensor(
        NativeTorch.conv3d(
            handle, weight.handle, bias?.handle ?: 0L,
            stride.first.toLong(), stride.second.toLong(), stride.third.toLong(),
            padding.first.toLong(), padding.second.toLong(), padding.third.toLong(),
            dilation.first.toLong(), dilation.second.toLong(), dilation.third.toLong(),
            groups.toLong(),
        )
    )

    fun groupNorm(numGroups: Int, weight: Tensor? = null, bias: Tensor? = null, eps: Double = 1e-5): Tensor =
        Tensor(NativeTorch.groupNorm(handle, numGroups.toLong(), weight?.handle ?: 0L, bias?.handle ?: 0L, eps))

    fun layerNorm(
        normalizedShape: LongArray = longArrayOf(size(-1)),
        weight: Tensor? = null,
        bias: Tensor? = null,
        eps: Double = 1e-5,
    ): Tensor = Tensor(
        NativeTorch.layerNorm(handle, normalizedShape, weight?.handle ?: 0L, bias?.handle ?: 0L, eps)
    ).also { out ->
        TensorDispatchContext.currentOrNull()?.onLayerNorm(this, normalizedShape, weight, eps, out)
    }

    fun rmsNorm(weight: Tensor? = null, eps: Double = 1e-6): Tensor =
        Tensor(NativeTorch.rmsNorm(handle, weight?.handle ?: 0L, eps)).also { out ->
            TensorDispatchContext.currentOrNull()?.onRmsNorm(this, weight, eps, out)
        }

    fun l2Normalize(dim: Long = 1, eps: Double = 1e-12): Tensor =
        Tensor(NativeTorch.l2Normalize(handle, dim, eps))

    fun interpolate2d(outH: Long, outW: Long, mode: String = "nearest", alignCorners: Boolean = false): Tensor =
        Tensor(NativeTorch.interpolate2d(handle, outH, outW, mode, alignCorners))

    fun avgPool2d(kernelSize: Int, stride: Int = kernelSize): Tensor =
        Tensor(NativeTorch.avgPool2d(handle, kernelSize.toLong(), kernelSize.toLong(), stride.toLong(), stride.toLong()))

    fun applyRopeSplitHalf(freqsCis: Tensor): Tensor =
        Tensor(NativeTorch.applyRopeSplitHalf(handle, freqsCis.handle)).also { out ->
            TensorDispatchContext.currentOrNull()?.onApplyRopeSplitHalf(this, freqsCis, out)
        }

    /** Fused `LayerNorm(x, elementwise_affine=False, eps) * (1 + scale) + shift`. */
    fun adaLayerNorm(scale: Tensor, shift: Tensor, eps: Double = 1e-6): Tensor =
        Tensor(NativeTorch.adaLayerNorm(handle, scale.handle, shift.handle, eps)).also { out ->
            TensorDispatchContext.currentOrNull()?.onAdaLayerNorm(this, scale, shift, eps, out)
        }

    /** Fused `RMSNorm(x, weight, eps) * (1 + scale) + shift`. */
    fun adaRmsNorm(weight: Tensor?, scale: Tensor, shift: Tensor, eps: Double = 1e-6): Tensor =
        Tensor(NativeTorch.adaRmsNorm(handle, weight?.handle ?: 0L, scale.handle, shift.handle, eps)).also { out ->
            TensorDispatchContext.currentOrNull()?.onAdaRmsNorm(this, weight, scale, shift, eps, out)
        }

    fun int8Linear(
        qWeight: Tensor,
        weightScale: Tensor,
        bias: Tensor? = null,
        convrot: Boolean = false,
        convrotGroupSize: Int = 256,
        outDtype: DType? = null,
        inputAct: Int = 0,
    ): Tensor = Tensor(
        if (inputAct == 0) {
            NativeTorch.int8Linear(
                handle,
                qWeight.handle,
                weightScale.handle,
                bias?.handle ?: 0L,
                convrot,
                convrotGroupSize.toLong(),
                outDtype?.code ?: -1,
            )
        } else {
            NativeTorch.int8LinearAct(
                handle,
                qWeight.handle,
                weightScale.handle,
                bias?.handle ?: 0L,
                convrot,
                convrotGroupSize.toLong(),
                outDtype?.code ?: -1,
                inputAct,
            )
        }
    )

    /** Hardware FP8 TensorCore linear (`at::_scaled_mm` on SM89+ CUDA, safe dense fallback elsewhere). */
    fun fp8Linear(
        qWeight: Tensor,
        weightScale: Tensor? = null,
        inputScale: Tensor? = null,
        bias: Tensor? = null,
        outDtype: DType? = null,
        inputAct: Int = 0,
    ): Tensor = Tensor(
        NativeTorch.fp8Linear(
            handle,
            qWeight.handle,
            weightScale?.handle ?: 0L,
            inputScale?.handle ?: 0L,
            bias?.handle ?: 0L,
            outDtype?.code ?: -1,
            inputAct,
        )
    )

    /** Shared-input multi-output INT8 linear: quantizes (and ConvRot-rotates) `this` once for all weights. */
    fun int8LinearMulti(
        qWeights: List<Tensor>,
        weightScales: List<Tensor>,
        biases: List<Tensor?>,
        convrot: Boolean = false,
        convrotGroupSize: Int = 256,
        outDtype: DType? = null,
        inputAct: Int = 0,
    ): List<Tensor> {
        val handles = NativeTorch.int8LinearMulti(
            handle,
            LongArray(qWeights.size) { qWeights[it].handle },
            LongArray(weightScales.size) { weightScales[it].handle },
            LongArray(qWeights.size) { biases.getOrNull(it)?.handle ?: 0L },
            convrot,
            convrotGroupSize.toLong(),
            outDtype?.code ?: -1,
            inputAct,
        )
        return handles.map { Tensor(it) }
    }

    fun conv1d(
        weight: Tensor,
        bias: Tensor? = null,
        stride: Int = 1,
        padding: Int = 0,
        dilation: Int = 1,
        groups: Int = 1,
    ): Tensor = Tensor(
        NativeTorch.conv1d(
            handle,
            weight.handle,
            bias?.handle ?: 0L,
            stride.toLong(),
            padding.toLong(),
            dilation.toLong(),
            groups.toLong(),
        )
    )

    fun softplus(): Tensor = Tensor(NativeTorch.softplus(handle))

    override fun toString(): String =
        if (isClosed) "Tensor(CLOSED)" else "Tensor(shape=${shape.contentToString()}, dtype=$dtype, device=$device)"

    companion object {
        private val cleaner = Cleaner.create()

        fun zeros(vararg shape: Long, dtype: DType = DType.FLOAT32, device: Device = Device.CPU): Tensor =
            Tensor(NativeTorch.zeros(shape, dtype.code, device.type, device.index))

        fun ones(vararg shape: Long, dtype: DType = DType.FLOAT32, device: Device = Device.CPU): Tensor =
            Tensor(NativeTorch.ones(shape, dtype.code, device.type, device.index))

        fun full(shape: LongArray, value: Double, dtype: DType = DType.FLOAT32, device: Device = Device.CPU): Tensor =
            Tensor(NativeTorch.full(shape, value, dtype.code, device.type, device.index))

        fun arange(
            start: Double,
            end: Double,
            step: Double = 1.0,
            dtype: DType = DType.FLOAT32,
            device: Device = Device.CPU,
        ): Tensor = Tensor(NativeTorch.arange(start, end, step, dtype.code, device.type, device.index))

        fun arange(end: Long, dtype: DType = DType.INT64, device: Device = Device.CPU): Tensor =
            arange(0.0, end.toDouble(), 1.0, dtype, device)

        fun linspace(
            start: Double,
            end: Double,
            steps: Long,
            dtype: DType = DType.FLOAT32,
            device: Device = Device.CPU,
        ): Tensor = Tensor(NativeTorch.linspace(start, end, steps, dtype.code, device.type, device.index))

        fun randn(
            shape: LongArray,
            seed: Long? = null,
            dtype: DType = DType.FLOAT32,
            device: Device = Device.CPU,
        ): Tensor = Tensor(
            NativeTorch.randn(shape, seed ?: 0L, seed != null, dtype.code, device.type, device.index)
        )

        fun fromFloatArray(data: FloatArray, vararg shape: Long = longArrayOf(data.size.toLong())): Tensor =
            Tensor(NativeTorch.fromFloatArray(data, shape))

        fun fromByteArray(data: ByteArray, vararg shape: Long = longArrayOf(data.size.toLong())): Tensor =
            Tensor(NativeTorch.fromByteArray(data, shape))

        fun ggufDequantize(rawBytes: Tensor, ggmlType: Int, shape: LongArray, outDtype: DType): Tensor =
            Tensor(NativeTorch.ggufDequantize(rawBytes.handle, ggmlType, shape, outDtype.code))

        fun ggufLinear(
            input: Tensor,
            rawWeight: Tensor,
            bias: Tensor? = null,
            ggmlType: Int,
            outFeatures: Long,
            inFeatures: Long,
            outDtype: DType = input.dtype,
            inputAct: Int = 0,
        ): Tensor = Tensor(
            NativeTorch.ggufLinear(
                input.handle, rawWeight.handle, bias?.handle ?: 0L,
                ggmlType, outFeatures, inFeatures, outDtype.code, inputAct,
            )
        )

        fun ggufEmbedding(
            rawWeight: Tensor,
            indices: Tensor,
            ggmlType: Int,
            vocabSize: Long,
            embedDim: Long,
            outDtype: DType = DType.BFLOAT16,
        ): Tensor = Tensor(
            NativeTorch.ggufEmbedding(rawWeight.handle, indices.handle, ggmlType, vocabSize, embedDim, outDtype.code)
        )

        fun fromIntArray(data: IntArray, vararg shape: Long = longArrayOf(data.size.toLong())): Tensor =
            Tensor(NativeTorch.fromIntArray(data, shape))

        fun fromLongArray(data: LongArray, vararg shape: Long = longArrayOf(data.size.toLong())): Tensor =
            Tensor(NativeTorch.fromLongArray(data, shape))

        fun cat(tensors: List<Tensor>, dim: Long = 0): Tensor {
            require(tensors.isNotEmpty()) { "cat() requires non-empty tensor list" }
            val handles = LongArray(tensors.size) { tensors[it].handle }
            return Tensor(NativeTorch.cat(handles, dim)).also { out ->
                TensorDispatchContext.currentOrNull()?.onCat(tensors, out, dim)
            }
        }

        fun stack(tensors: List<Tensor>, dim: Long = 0): Tensor {
            require(tensors.isNotEmpty()) { "stack() requires non-empty tensor list" }
            val handles = LongArray(tensors.size) { tensors[it].handle }
            return Tensor(NativeTorch.stack(handles, dim)).also { out ->
                TensorDispatchContext.currentOrNull()?.onStack(tensors, out, dim)
            }
        }

        fun where(cond: Tensor, x: Tensor, y: Tensor): Tensor =
            Tensor(NativeTorch.where(cond.handle, x.handle, y.handle))

        fun outer(a: Tensor, b: Tensor): Tensor = Tensor(NativeTorch.outer(a.handle, b.handle))

        fun embedding(weight: Tensor, indices: Tensor): Tensor =
            Tensor(NativeTorch.embedding(weight.handle, indices.handle))

        fun int8Embedding(
            qWeight: Tensor,
            weightScale: Tensor,
            indices: Tensor,
            convrotGroupSize: Int = 256,
            outDtype: DType = DType.BFLOAT16,
        ): Tensor = Tensor(
            NativeTorch.int8Embedding(
                qWeight.handle,
                weightScale.handle,
                indices.handle,
                convrotGroupSize.toLong(),
                outDtype.code,
            )
        )

        fun situ(hidden: Tensor, gate: Tensor): Tensor =
            Tensor(NativeTorch.situ(hidden.handle, gate.handle)).also { out ->
                TensorDispatchContext.currentOrNull()?.onSitu(hidden, gate, out)
            }

        fun chunkGatedDeltaRule(
            q: Tensor,
            k: Tensor,
            v: Tensor,
            g: Tensor,
            beta: Tensor,
            chunkSize: Int = 64,
        ): Tensor = Tensor(
            NativeTorch.chunkGatedDeltaRule(q.handle, k.handle, v.handle, g.handle, beta.handle, chunkSize.toLong())
        )

        /** Chunked GatedDeltaNet returning `(coreOut, finalRecurrentState)`. */
        fun chunkGatedDeltaRuleWithState(
            q: Tensor,
            k: Tensor,
            v: Tensor,
            g: Tensor,
            beta: Tensor,
            initialState: Tensor? = null,
            chunkSize: Int = 64,
        ): Pair<Tensor, Tensor> {
            val res = NativeTorch.chunkGatedDeltaRuleWithState(
                q.handle, k.handle, v.handle, g.handle, beta.handle,
                initialState?.handle ?: 0L, chunkSize.toLong(),
            )
            return Tensor(res[0]) to Tensor(res[1])
        }

        /** Single-step autoregressive GatedDeltaNet decode (updates [convState] and [recurrentState] in-place). */
        fun deltanetDecodeStep(
            qkvProj: Tensor,
            z: Tensor,
            a: Tensor,
            b: Tensor,
            convWeight: Tensor,
            aLog: Tensor,
            dtBias: Tensor,
            normWeight: Tensor,
            convState: Tensor,
            recurrentState: Tensor,
            numKeyHeads: Int,
            numValueHeads: Int,
            keyHeadDim: Int,
            valueHeadDim: Int,
            eps: Double = 1e-6,
        ): Tensor = Tensor(
            NativeTorch.deltanetDecodeStep(
                qkvProj.handle, z.handle, a.handle, b.handle,
                convWeight.handle, aLog.handle, dtBias.handle, normWeight.handle,
                convState.handle, recurrentState.handle,
                numKeyHeads.toLong(), numValueHeads.toLong(), keyHeadDim.toLong(), valueHeadDim.toLong(), eps,
            )
        )

        /** Inverse STFT from real/imag spectrogram `[B, T_spec, F]` with Hann window. */
        fun istftRealImag(
            real: Tensor,
            imag: Tensor,
            nFft: Int,
            hopLength: Int,
            length: Int,
            padLastFreqBin: Boolean = true,
        ): Tensor = Tensor(
            NativeTorch.istftRealImag(
                real.handle, imag.handle, nFft.toLong(), hopLength.toLong(), length.toLong(), padLastFreqBin,
            )
        )

        /** GPU-side repetition penalty + temperature + top-k + top-p sampling returning chosen row index. */
        fun sampleLogitsTopKTopP(
            logits: Tensor,
            penaltyIndices: LongArray? = null,
            penaltyScales: FloatArray? = null,
            topK: Int = 0,
            topP: Double = 1.0,
            temperature: Double = 1.0,
            uniformSample: Double = 0.5,
        ): Long = NativeTorch.sampleLogitsTopKTopP(
            logits.handle, penaltyIndices, penaltyScales, topK, topP, temperature, uniformSample,
        )

        fun sdpa(
            q: Tensor,
            k: Tensor,
            v: Tensor,
            attnMask: Tensor? = null,
            isCausal: Boolean = false,
            scale: Double? = null,
        ): Tensor {
            val hook = AttentionContext.currentHook
            val out = if (hook != null) {
                hook(q, k, v, attnMask, isCausal, scale) { q2, k2, v2, m2, c2, s2 ->
                    sdpaRaw(q2, k2, v2, m2, c2, s2)
                }
            } else {
                sdpaRaw(q, k, v, attnMask, isCausal, scale)
            }
            TensorDispatchContext.currentOrNull()?.onSdpa(q, k, v, attnMask, isCausal, scale, out)
            return out
        }

        private fun sdpaRaw(
            q: Tensor,
            k: Tensor,
            v: Tensor,
            attnMask: Tensor?,
            isCausal: Boolean,
            scale: Double?,
        ): Tensor {
            if (AttentionContext.current == AttentionBackend.COMFY_KITCHEN_INT8 &&
                !isCausal && q.device.isCuda && TorchRuntime.int8AttentionAvailable
            ) {
                return int8Sdpa(q, k, v, attnMask, isCausal = false, scale = scale)
            }
            return Tensor(
                NativeTorch.scaledDotProductAttention(
                    q.handle, k.handle, v.handle,
                    attnMask?.handle ?: 0L,
                    isCausal,
                    scale ?: 0.0,
                    scale != null,
                )
            )
        }

        fun int8Sdpa(
            q: Tensor,
            k: Tensor,
            v: Tensor,
            attnMask: Tensor? = null,
            isCausal: Boolean = false,
            scale: Double? = null,
        ): Tensor = Tensor(
            NativeTorch.int8Sdpa(
                q.handle, k.handle, v.handle,
                attnMask?.handle ?: 0L,
                isCausal,
                scale ?: 0.0,
                scale != null,
            )
        )

        /** Fused Q/K RMSNorm (optional) + Split-Half RoPE in a single CUDA launch! */
        fun rmsRopeSplitHalfQK(
            q: Tensor,
            k: Tensor,
            qWeight: Tensor?,
            kWeight: Tensor?,
            freqsCis: Tensor,
            eps: Double = 1e-6,
        ): Pair<Tensor, Tensor> {
            val res = NativeTorch.rmsRopeSplitHalfQK(
                q.handle,
                k.handle,
                qWeight?.handle ?: 0L,
                kWeight?.handle ?: 0L,
                freqsCis.handle,
                eps,
            )
            val qOut = Tensor(res[0])
            val kOut = Tensor(res[1])
            TensorDispatchContext.currentOrNull()?.onRmsRopeSplitHalfQK(q, k, qWeight, kWeight, freqsCis, eps, qOut, kOut)
            return qOut to kOut
        }
    }
}
