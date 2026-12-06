package ai.quirkyui.torch

import java.util.concurrent.atomic.AtomicInteger

/**
 * Lightweight, PyTorch-`__torch_dispatch__`-style thread-local observer for [Tensor] operations.
 *
 * Used by training-free analytical moment propagation (ProbFormer) and similar extensions to
 * attach auxiliary per-tensor state without duplicating or modifying model architectures.
 * When no listener is active on any thread, [TensorDispatchContext.hasActiveListeners] is `false`
 * (a single volatile check with zero allocation and zero ThreadLocal overhead).
 */
interface TensorDispatchListener {
    fun onTensorClosed(tensor: Tensor) {}

    // Conversion & shape / view ops
    fun onTo(input: Tensor, output: Tensor, device: Device?, dtype: DType?) {}
    fun onClone(input: Tensor, output: Tensor) {}
    fun onContiguous(input: Tensor, output: Tensor) {}
    fun onReshape(input: Tensor, output: Tensor, dims: LongArray) {}
    fun onPermute(input: Tensor, output: Tensor, dims: LongArray) {}
    fun onTranspose(input: Tensor, output: Tensor, dim0: Long, dim1: Long) {}
    fun onUnsqueeze(input: Tensor, output: Tensor, dim: Long) {}
    fun onSqueeze(input: Tensor, output: Tensor, dim: Long?) {}
    fun onExpand(input: Tensor, output: Tensor, dims: LongArray) {}
    fun onRepeat(input: Tensor, output: Tensor, repeats: LongArray) {}
    fun onRepeatInterleave(input: Tensor, output: Tensor, repeats: Long, dim: Long) {}
    fun onSlice(input: Tensor, output: Tensor, dim: Long, start: Long, end: Long, step: Long) {}
    fun onSelect(input: Tensor, output: Tensor, dim: Long, index: Long) {}
    fun onChunk(input: Tensor, outputs: List<Tensor>, chunks: Int, dim: Long) {}
    fun onPad(input: Tensor, output: Tensor, pads: LongArray, mode: String, value: Double) {}
    fun onCat(inputs: List<Tensor>, output: Tensor, dim: Long) {}
    fun onStack(inputs: List<Tensor>, output: Tensor, dim: Long) {}

    // Elementwise & residual arithmetic
    fun onAdd(a: Tensor, b: Tensor, alpha: Double, output: Tensor) {}
    fun onSub(a: Tensor, b: Tensor, alpha: Double, output: Tensor) {}
    fun onMul(a: Tensor, b: Tensor, output: Tensor) {}
    fun onDiv(a: Tensor, b: Tensor, output: Tensor) {}
    fun onUnaryMinus(input: Tensor, output: Tensor) {}
    fun onAddScalar(input: Tensor, scalar: Double, output: Tensor) {}
    fun onMulScalar(input: Tensor, scalar: Double, output: Tensor) {}
    fun onAddcmul(self: Tensor, t1: Tensor, t2: Tensor, value: Double, output: Tensor) {}
    fun onAddcmulInplace(self: Tensor, t1: Tensor, t2: Tensor, value: Double) {}

    // Nonlinearities
    fun onGelu(input: Tensor, approximate: Boolean, output: Tensor) {}
    fun onSilu(input: Tensor, output: Tensor) {}
    fun onSiluInplace(self: Tensor, preMeanSnapshot: Tensor?) {}
    fun onSigmoid(input: Tensor, output: Tensor) {}
    fun onSitu(hidden: Tensor, gate: Tensor, output: Tensor) {}

    // Linear, Normalization, RoPE & Attention
    fun onLinear(input: Tensor, weight: Tensor, output: Tensor) {}
    fun onLayerNorm(input: Tensor, normalizedShape: LongArray, weight: Tensor?, eps: Double, output: Tensor) {}
    fun onRmsNorm(input: Tensor, weight: Tensor?, eps: Double, output: Tensor) {}
    fun onAdaLayerNorm(input: Tensor, scale: Tensor, shift: Tensor, eps: Double, output: Tensor) {}
    fun onAdaRmsNorm(input: Tensor, weight: Tensor?, scale: Tensor, shift: Tensor, eps: Double, output: Tensor) {}
    fun onApplyRopeSplitHalf(input: Tensor, freqsCis: Tensor, output: Tensor) {}
    fun onRmsRopeSplitHalfQK(
        qIn: Tensor,
        kIn: Tensor,
        qWeight: Tensor?,
        kWeight: Tensor?,
        freqsCis: Tensor,
        eps: Double,
        qOut: Tensor,
        kOut: Tensor,
    ) {}
    fun onSdpa(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attnMask: Tensor?,
        isCausal: Boolean,
        scale: Double?,
        output: Tensor,
    ) {}

    /**
     * Generic extension callback invoked by higher-level layers (e.g. `WeightStore.linear` for
     * quantized INT8 ConvRot / FP8 / GGUF / LoRA linear layers).
     */
    fun onCustomLinear(
        store: Any,
        layerPrefix: String,
        input: Tensor,
        output: Tensor,
        device: Device,
        inputAct: Int,
    ) {}
}

object TensorDispatchContext {
    private val activeCount = AtomicInteger(0)
    private val local = ThreadLocal<TensorDispatchListener?>()

    /** Fast-path global flag; avoids even a ThreadLocal lookup during normal inference. */
    val hasActiveListeners: Boolean get() = activeCount.get() > 0

    fun currentOrNull(): TensorDispatchListener? = if (activeCount.get() > 0) local.get() else null

    fun onTensorClosed(tensor: Tensor) {
        local.get()?.onTensorClosed(tensor)
    }

    fun <T> withListener(listener: TensorDispatchListener?, block: () -> T): T {
        val prev = local.get()
        if (prev === listener) return block()
        if (prev == null && listener != null) activeCount.incrementAndGet()
        else if (prev != null && listener == null) activeCount.decrementAndGet()
        local.set(listener)
        return try {
            block()
        } finally {
            local.set(prev)
            if (prev == null && listener != null) activeCount.decrementAndGet()
            else if (prev != null && listener == null) activeCount.incrementAndGet()
        }
    }

    /** Temporarily suspends any active listener on the current thread (for internal auxiliary math). */
    fun <T> withoutListener(block: () -> T): T {
        val prev = local.get() ?: return block()
        local.set(null)
        return try {
            block()
        } finally {
            local.set(prev)
        }
    }
}
