package ai.quirkyui.torch

class TorchException(message: String) : RuntimeException(message)

enum class DType(val code: Int, val safetensorsName: String, val byteSize: Int) {
    FLOAT32(0, "F32", 4),
    FLOAT16(1, "F16", 2),
    BFLOAT16(2, "BF16", 2),
    FLOAT64(3, "F64", 8),
    INT8(4, "I8", 1),
    UINT8(5, "U8", 1),
    INT16(6, "I16", 2),
    INT32(7, "I32", 4),
    INT64(8, "I64", 8),
    BOOL(9, "BOOL", 1),
    FLOAT8_E4M3FN(10, "F8_E4M3", 1),
    FLOAT8_E5M2(11, "F8_E5M2", 1);

    companion object {
        private val byCode = entries.associateBy { it.code }
        private val bySt = entries.associateBy { it.safetensorsName }

        fun fromCode(code: Int): DType = byCode[code] ?: error("Unknown DType code: $code")
        fun fromSafetensors(name: String): DType = bySt[name] ?: error("Unsupported safetensors dtype: $name")
    }
}

data class Device(val type: Int, val index: Int = 0) {
    val isCuda: Boolean get() = type == 1
    val isCpu: Boolean get() = type == 0

    override fun toString(): String = if (isCuda) "cuda:$index" else "cpu"

    companion object {
        val CPU = Device(0, 0)
        fun CUDA(index: Int = 0) = Device(1, index)

        fun default(): Device = if (TorchRuntime.cudaAvailable) CUDA(0) else CPU
    }
}

data class CudaMemoryInfo(
    val freeBytes: Long,
    val totalBytes: Long,
    val torchAllocatedBytes: Long,
    val torchReservedBytes: Long,
) {
    val usedBytes: Long get() = totalBytes - freeBytes
    /** Free device VRAM plus unused blocks held in LibTorch's caching allocator (immediately reusable). */
    val effectiveFreeBytes: Long get() = freeBytes + (torchReservedBytes - torchAllocatedBytes).coerceAtLeast(0L)
}

enum class AttentionBackend(val comfyName: String, val sdpaMode: Int) {
    PYTORCH("pytorch attention", 0),
    FLASH_SDP("flash attention (sdpa)", 1),
    MEM_EFFICIENT_SDP("memory efficient (sdpa)", 2),
    MATH_SDP("math attention (sdpa)", 3),
    CUDNN_SDP("cudnn attention (sdpa)", 4),
    COMFY_KITCHEN_INT8("comfy kitchen attention", 0);

    companion object {
        fun fromComfyName(name: String): AttentionBackend = when (name.trim().lowercase()) {
            "comfy kitchen attention", "comfy_kitchen_int8", "int8" -> COMFY_KITCHEN_INT8
            "flash attention (sdpa)", "flash", "flash_sdp" -> FLASH_SDP
            "memory efficient (sdpa)", "mem_efficient", "xformers" -> MEM_EFFICIENT_SDP
            "math attention (sdpa)", "math", "math_sdp" -> MATH_SDP
            "cudnn attention (sdpa)", "cudnn", "cudnn_sdp" -> CUDNN_SDP
            else -> PYTORCH
        }
    }
}

/**
 * Optional metadata describing the active attention layer (ComfyUI `transformer_options` parity),
 * readable inside any [AttentionHook] via [AttentionContext.currentMeta].
 */
data class AttentionCallMeta(
    val blockType: String = "unknown",
    val blockIndex: Int = -1,
    val layerName: String = "",
    val isCrossAttention: Boolean = false,
    val transformerOptions: Map<String, Any?> = emptyMap(),
)

/**
 * Optional scoped SDPA interceptor for extensions (e.g. prompt attention-logit biasing,
 * value scaling, perturbed attention guidance, attention temperature scaling).
 */
typealias AttentionHook = (
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attnMask: Tensor?,
    isCausal: Boolean,
    scale: Double?,
    next: (Tensor, Tensor, Tensor, Tensor?, Boolean, Double?) -> Tensor,
) -> Tensor

object AttentionContext {
    @PublishedApi
    internal val currentLocal = ThreadLocal.withInitial { AttentionBackend.PYTORCH }

    @PublishedApi
    internal val hookLocal = ThreadLocal<AttentionHook?>()

    @PublishedApi
    internal val metaLocal = ThreadLocal<AttentionCallMeta?>()

    val current: AttentionBackend
        get() = currentLocal.get()

    val currentHook: AttentionHook?
        get() = hookLocal.get()

    val currentMeta: AttentionCallMeta?
        get() = metaLocal.get()

    inline fun <T> withMeta(meta: AttentionCallMeta?, block: () -> T): T {
        val prev = metaLocal.get()
        if (prev === meta) return block()
        metaLocal.set(meta)
        return try {
            block()
        } finally {
            metaLocal.set(prev)
        }
    }

    inline fun <T> withBackend(backend: AttentionBackend, block: () -> T): T {
        val prev = currentLocal.get()
        if (prev == backend) return block()
        currentLocal.set(backend)
        if (backend.sdpaMode != prev.sdpaMode) {
            runCatching { NativeTorch.setSdpaBackend(backend.sdpaMode) }
        }
        return try {
            block()
        } finally {
            currentLocal.set(prev)
            if (backend.sdpaMode != prev.sdpaMode) {
                runCatching { NativeTorch.setSdpaBackend(prev.sdpaMode) }
            }
        }
    }

    inline fun <T> withAttentionHook(noinline hook: AttentionHook?, block: () -> T): T {
        val prev = hookLocal.get()
        if (hook == null) return block()
        val composed: AttentionHook = if (prev == null) hook else { q, k, v, m, c, s, next ->
            hook(q, k, v, m, c, s) { q2, k2, v2, m2, c2, s2 -> prev(q2, k2, v2, m2, c2, s2, next) }
        }
        hookLocal.set(composed)
        return try {
            block()
        } finally {
            hookLocal.set(prev)
        }
    }
}

object TorchRuntime {
    val cudaAvailable: Boolean by lazy { NativeTorch.cudaIsAvailable() }
    val cudaDeviceCount: Int by lazy { if (cudaAvailable) NativeTorch.cudaDeviceCount() else 0 }
    val int8AttentionAvailable: Boolean by lazy { cudaAvailable && NativeTorch.int8AttentionAvailable() }

    fun deviceName(index: Int = 0): String =
        if (cudaAvailable) NativeTorch.cudaDeviceName(index) else "CPU"

    fun cudaMemoryInfo(index: Int = 0): CudaMemoryInfo {
        if (!cudaAvailable) return CudaMemoryInfo(0, 0, 0, 0)
        val arr = NativeTorch.cudaMemoryInfo(index)
        return CudaMemoryInfo(arr[0], arr[1], arr[2], arr[3])
    }

    fun emptyCache() {
        if (cudaAvailable) NativeTorch.cudaEmptyCache()
    }

    fun synchronize(index: Int = 0) {
        if (cudaAvailable) NativeTorch.cudaSynchronize(index)
    }

    fun setNumThreads(threads: Int) = NativeTorch.setNumThreads(threads)

    /** Releases unused glibc heap pages back to the OS on Linux so CPU RAM stays bounded after model offloads. */
    fun trimCpuMemory() = NativeTorch.trimCpuMemory()
}
