package ai.quirkyui.models.samplers

import ai.quirkyui.core.AudioData
import ai.quirkyui.core.CacheableResource
import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ControlNetHint
import ai.quirkyui.core.ImageBatch
import ai.quirkyui.torch.*
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.awt.image.BufferedImage
import kotlin.math.roundToInt

data class QuantLayerConfig(
    val format: String = "int8_tensorwise",
    val convrot: Boolean = false,
    val convrotGroupSize: Int = 256,
)

/**
 * Runtime LoRA / LyCORIS adapter supporting:
 * - Low-rank LoRA (`y += ((x @ down^T) @ up^T) * scale`)
 * - Dense delta patches (`y += (x @ deltaWeight^T) * scale` — used for LoHa / LoKr / diff on quantized or dense weights)
 * - Optional DoRA rescaling (`doraScale`)
 */
data class LoraAdapter(
    val down: Tensor? = null,        // [rank, in_features]
    val up: Tensor? = null,          // [out_features, rank]
    val scale: Float = 1.0f,
    val deltaWeight: Tensor? = null, // [out_features, in_features] for LoHa/LoKr/diff
    val doraScale: Tensor? = null,
)

/**
 * Container of named weights (CPU mmap-backed or GPU resident) with:
 * - Transparent **INT8 W8A8 ConvRot** hardware TensorCore linear & embedding dispatch
 * - Automatic **comfy-aimdo VBAR** per-block GPU streaming when a model exceeds full-resident VRAM
 * - Runtime low-rank LoRA adapters (compatible with both dense & INT8 quantized models)
 */
data class GgufQuantSpec(
    val ggmlTypeId: Int,
    val logicalShape: LongArray,
)

class WeightStore(
    val name: String,
    private val tensors: MutableMap<String, Tensor> = LinkedHashMap(),
    initialDevice: Device = Device.CPU,
    val quantConfigs: MutableMap<String, QuantLayerConfig> = LinkedHashMap(),
    val loraAdapters: MutableMap<String, MutableList<LoraAdapter>> = LinkedHashMap(),
    val preferredAttentionBackend: AttentionBackend? = null,
    private val mmapFile: RetainedMmapFile? = null,
    private val mmapSlices: Map<String, MmapTensorSlice> = emptyMap(),
    val ggufQuantSpecs: MutableMap<String, GgufQuantSpec> = LinkedHashMap(),
) : OffloadableModel, CacheableResource, AutoCloseable {

    private val logger = LoggerFactory.getLogger(WeightStore::class.java)
    private val mutatedKeys = HashSet<String>()
    private val releaseCallbacks = mutableListOf<() -> Unit>()

    override val modelName: String get() = name
    override var currentDevice: Device = initialDevice
        private set

    @Volatile
    var isClosed: Boolean = false
        private set

    override val isCacheValid: Boolean get() = !isClosed

    override val estimatedVramBytes: Long
        get() = tensors.values.sumOf { if (!it.isClosed) it.nbytes else 0L }

    // Active per-layer staged tensors during aimdo VBAR streaming
    private val stagedLayer = ThreadLocal<Map<String, Tensor>?>()
    private var streamingVbar: ModelVbar? = null

    /** Registers a callback invoked whenever GPU resources are offloaded to CPU or this store is closed. */
    fun onReleaseDeviceResources(callback: () -> Unit) {
        synchronized(releaseCallbacks) {
            releaseCallbacks.add(callback)
        }
    }

    private fun fireReleaseDeviceResources() {
        val cbs = synchronized(releaseCallbacks) { releaseCallbacks.toList() }
        for (cb in cbs) {
            runCatching { cb() }
        }
    }

    /** Releases any active `comfy-aimdo` streaming VBAR pages immediately after streaming inference finishes. */
    @Synchronized
    fun releaseStreamingVbar() {
        streamingVbar?.close()
        streamingVbar = null
    }

    val isStreamingActive: Boolean
        get() = streamingVbar != null || currentDevice.isCpu

    val isQuantized: Boolean
        get() = quantConfigs.isNotEmpty() || ggufQuantSpecs.isNotEmpty() || tensors.values.any {
            !it.isClosed && (it.dtype == DType.INT8 || it.dtype == DType.FLOAT8_E4M3FN || it.dtype == DType.FLOAT8_E5M2)
        }

    /** Returns the logical tensor shape (even for compressed GGUF `UINT8` or NVFP4 `UINT8` quantized tensors). */
    fun logicalShape(key: String): LongArray? {
        ggufQuantSpecs[key]?.logicalShape?.let { return it }
        val t = opt(key) ?: return null
        if (t.dtype == DType.UINT8 && t.ndim == 2 && key.endsWith(".weight")) {
            val prefix = key.removeSuffix(".weight")
            if (quantConfigs[prefix]?.format == "nvfp4" || opt("$prefix.weight_scale_2") != null) {
                return longArrayOf(t.size(0), t.size(1) * 2L)
            }
        }
        return t.shape
    }

    operator fun get(key: String): Tensor =
        stagedLayer.get()?.get(key)
            ?: tensors[key]
            ?: throw NoSuchElementException("Weight '$key' not found in $name")

    fun opt(key: String): Tensor? = stagedLayer.get()?.get(key) ?: tensors[key]
    fun contains(key: String): Boolean = key in tensors
    val keys: Set<String> get() = tensors.keys

    fun put(key: String, tensor: Tensor) {
        mutatedKeys.add(key)
        tensors.put(key, tensor)?.close()
    }

    /** Returns a weight ready on [device] (and [dtype] if provided). */
    fun weight(key: String, device: Device? = null, dtype: DType? = null): Tensor {
        val t = this[key]
        val needsDev = device != null && t.device != device
        val needsDtype = dtype != null && t.dtype != dtype
        return if (needsDev || needsDtype) t.to(device = device, dtype = dtype) else t
    }

    /**
     * Unified Linear layer supporting both BF16/FP16 dense weights AND INT8 W8A8 ConvRot quantized weights!
     * Automatically inspects `$layerPrefix.weight` dtype & `$layerPrefix.weight_scale` + `quantConfigs`.
     * Also invokes any active thread-local [LinearInputHook] (used by ControlNet-LLLite extensions).
     *
     * @param inputAct optional fused activation before linear: `0 = none`, `1 = exact GELU`, `2 = SiLU`, `3 = SiTU(split-halves)`
     */
    fun linear(layerPrefix: String, x: Tensor, device: Device, outDtype: DType = x.dtype, inputAct: Int = 0): Tensor {
        val hook = linearInputHookLocal.get()
        val xEff = if (hook != null) hook(layerPrefix, x, device) else x
        val dispatchListener = TensorDispatchContext.currentOrNull()
        val result = if (dispatchListener != null) {
            TensorDispatchContext.withoutListener { linearImpl(layerPrefix, xEff, device, outDtype, inputAct) }
        } else {
            linearImpl(layerPrefix, xEff, device, outDtype, inputAct)
        }
        dispatchListener?.onCustomLinear(this, layerPrefix, xEff, result, device, inputAct)
        return result
    }

    private fun dequantizeNvfp4(
        wPacked: Tensor,
        scaleBlk: Tensor,
        scale2: Tensor?,
        device: Device,
        outDtype: DType,
    ): Tensor = untrackedScope {
        tensorScope {
            val m = wPacked.size(0)
            val kHalf = wPacked.size(1)
            val k = kHalf * 2L
            val kBlocks = k / 16L

            // 256-entry byte -> (high-nibble E2M1, low-nibble E2M1) LUT for single-kernel GPU unpack
            val lut = Tensor.fromFloatArray(NVFP4_BYTE_LUT, 256L, 2L).to(device = device, dtype = DType.FLOAT32)
            val wIdx = wPacked.to(device = device, dtype = DType.INT64)
            val unpacked = Tensor.embedding(lut, wIdx).reshape(m, kBlocks, 16L)

            // Unblock cuBLASLt [paddedM, paddedKBlocks] FP8 block scales
            val nRowBlocks = (m + 127L) / 128L
            val nColBlocks = (kBlocks + 3L) / 4L
            val sFlat = scaleBlk.to(device = device, dtype = DType.FLOAT32)
            val sUnblocked = if (sFlat.numel == nRowBlocks * 128L * nColBlocks * 4L) {
                sFlat.reshape(nRowBlocks, nColBlocks, 32L, 4L, 4L)
                    .transpose(2, 3).contiguous()
                    .reshape(nRowBlocks, nColBlocks, 128L, 4L)
                    .permute(0, 2, 1, 3).contiguous()
                    .reshape(nRowBlocks * 128L, nColBlocks * 4L)
                    .slice(0, 0L, m)
                    .slice(1, 0L, kBlocks)
            } else {
                sFlat.reshape(m, kBlocks)
            }
            val totalScale = if (scale2 != null) {
                sUnblocked * scale2.to(device = device, dtype = DType.FLOAT32)
            } else sUnblocked

            keep((unpacked * totalScale.unsqueeze(2)).reshape(m, k).to(dtype = outDtype))
        }
    }

    private fun linearImpl(layerPrefix: String, xEff: Tensor, device: Device, outDtype: DType, inputAct: Int): Tensor {
        val wKey = "$layerPrefix.weight"
        val bKey = "$layerPrefix.bias"
        val w = this[wKey]
        val bias = opt(bKey)

        val ggufSpec = ggufQuantSpecs[wKey]
        val baseOut = if (ggufSpec != null && w.dtype == DType.UINT8 && ggufSpec.logicalShape.size == 2) {
            val wDev = if (w.device == device) w else w.to(device = device)
            val bDev = bias?.let { if (it.device == device && it.dtype == outDtype) it else it.to(device = device, dtype = outDtype) }
            Tensor.ggufLinear(
                input = xEff,
                rawWeight = wDev,
                bias = bDev,
                ggmlType = ggufSpec.ggmlTypeId,
                outFeatures = ggufSpec.logicalShape[0],
                inFeatures = ggufSpec.logicalShape[1],
                outDtype = outDtype,
                inputAct = inputAct,
            )
        } else when (w.dtype) {
            DType.INT8 -> {
                val scaleKey = "$layerPrefix.weight_scale"
                val scale = opt(scaleKey) ?: error("Missing '$scaleKey' for INT8 weight '$wKey'")
                val qCfg = quantConfigs[layerPrefix]
                val useConvrot = qCfg?.convrot ?: true
                val groupSize = qCfg?.convrotGroupSize ?: 256
                val wDev = if (w.device == device) w else w.to(device = device)
                val sDev = if (scale.device == device) scale else scale.to(device = device)
                val bDev = bias?.let { if (it.device == device) it else it.to(device = device) }
                xEff.int8Linear(
                    qWeight = wDev,
                    weightScale = sDev,
                    bias = bDev,
                    convrot = useConvrot,
                    convrotGroupSize = groupSize,
                    outDtype = outDtype,
                    inputAct = inputAct,
                )
            }
            DType.FLOAT8_E4M3FN, DType.FLOAT8_E5M2 -> {
                val scaleW = opt("$layerPrefix.weight_scale") ?: opt("$layerPrefix.scale_weight")
                val scaleIn = opt("$layerPrefix.input_scale") ?: opt("$layerPrefix.scale_input")
                val wDev = if (w.device == device) w else w.to(device = device)
                val swDev = scaleW?.let { if (it.device == device) it else it.to(device = device) }
                val siDev = scaleIn?.let { if (it.device == device) it else it.to(device = device) }
                val bDev = bias?.let { if (it.device == device) it else it.to(device = device) }
                xEff.fp8Linear(
                    qWeight = wDev,
                    weightScale = swDev,
                    inputScale = siDev,
                    bias = bDev,
                    outDtype = outDtype,
                    inputAct = inputAct,
                )
            }
            DType.UINT8 -> {
                val scaleBlk = opt("$layerPrefix.weight_scale")
                    ?: error("Missing '$layerPrefix.weight_scale' for NVFP4 weight '$wKey'")
                val scale2 = opt("$layerPrefix.weight_scale_2")
                val wDequant = dequantizeNvfp4(w, scaleBlk, scale2, device, outDtype)
                val xAct = when (inputAct) {
                    1 -> xEff.gelu(approximate = false)
                    2 -> xEff.silu()
                    3 -> {
                        val halves = xEff.chunk(2, dim = -1)
                        Tensor.situ(halves[0], halves[1])
                    }
                    else -> xEff
                }
                val bReady = bias?.let { if (it.device == device && it.dtype == outDtype) it else it.to(device = device, dtype = outDtype) }
                val out = xAct.linear(wDequant, bReady)
                wDequant.close()
                out
            }
            else -> {
                val xAct = when (inputAct) {
                    1 -> xEff.gelu(approximate = false)
                    2 -> xEff.silu()
                    3 -> {
                        val halves = xEff.chunk(2, dim = -1)
                        Tensor.situ(halves[0], halves[1])
                    }
                    else -> xEff
                }
                val wReady = if (w.device == device && w.dtype == outDtype) w else w.to(device = device, dtype = outDtype)
                val bReady = bias?.let { if (it.device == device && it.dtype == outDtype) it else it.to(device = device, dtype = outDtype) }
                xAct.linear(wReady, bReady)
            }
        }

        val adapters = loraAdapters[layerPrefix]
        if (adapters.isNullOrEmpty()) return baseOut

        var acc = baseOut
        val xActForLora = when (inputAct) {
            1 -> xEff.gelu(approximate = false)
            2 -> xEff.silu()
            3 -> {
                val halves = xEff.chunk(2, dim = -1)
                Tensor.situ(halves[0], halves[1])
            }
            else -> xEff
        }
        val xIn = if (xActForLora.device == device && xActForLora.dtype == outDtype) xActForLora else xActForLora.to(device = device, dtype = outDtype)
        for (adapter in adapters) {
            val delta = when {
                adapter.down != null && adapter.up != null -> {
                    val downDev = if (adapter.down.device == device && adapter.down.dtype == outDtype) adapter.down else adapter.down.to(device = device, dtype = outDtype)
                    val upDev = if (adapter.up.device == device && adapter.up.dtype == outDtype) adapter.up else adapter.up.to(device = device, dtype = outDtype)
                    xIn.linear(downDev).linear(upDev)
                }
                adapter.deltaWeight != null -> {
                    val dwDev = if (adapter.deltaWeight.device == device && adapter.deltaWeight.dtype == outDtype) adapter.deltaWeight else adapter.deltaWeight.to(device = device, dtype = outDtype)
                    xIn.linear(dwDev)
                }
                else -> continue
            }
            acc = acc.add(delta, alpha = adapter.scale.toDouble())
        }
        return acc
    }

    /**
     * Shared-input multi-output Linear (e.g. self-attention Q/K/V or cross-attention K/V).
     * When all target layers are INT8 with matching ConvRot config and no hooks/LoRAs, quantizes &
     * rotates [x] ONCE on GPU instead of once per projection!
     */
    fun linearMulti(
        layerPrefixes: List<String>,
        x: Tensor,
        device: Device,
        outDtype: DType = x.dtype,
        inputAct: Int = 0,
    ): List<Tensor> {
        if (layerPrefixes.size <= 1 || linearInputHookLocal.get() != null) {
            return layerPrefixes.map { linear(it, x, device, outDtype, inputAct) }
        }
        var allInt8Same = true
        var firstConvrot = true
        var firstGroupSize = 256
        val qWeights = ArrayList<Tensor>(layerPrefixes.size)
        val wScales = ArrayList<Tensor>(layerPrefixes.size)
        val biases = ArrayList<Tensor?>(layerPrefixes.size)

        for ((idx, prefix) in layerPrefixes.withIndex()) {
            if (!loraAdapters[prefix].isNullOrEmpty()) {
                allInt8Same = false
                break
            }
            val w = this["$prefix.weight"]
            if (w.dtype != DType.INT8) {
                allInt8Same = false
                break
            }
            val scale = opt("$prefix.weight_scale")
            if (scale == null) {
                allInt8Same = false
                break
            }
            val qCfg = quantConfigs[prefix]
            val useConvrot = qCfg?.convrot ?: true
            val groupSize = qCfg?.convrotGroupSize ?: 256
            if (idx == 0) {
                firstConvrot = useConvrot
                firstGroupSize = groupSize
            } else if (useConvrot != firstConvrot || groupSize != firstGroupSize) {
                allInt8Same = false
                break
            }
            qWeights.add(if (w.device == device) w else w.to(device = device))
            wScales.add(if (scale.device == device) scale else scale.to(device = device))
            biases.add(opt("$prefix.bias")?.let { if (it.device == device) it else it.to(device = device) })
        }

        if (allInt8Same) {
            val dispatchListener = TensorDispatchContext.currentOrNull()
            val outs = if (dispatchListener != null) {
                TensorDispatchContext.withoutListener {
                    x.int8LinearMulti(
                        qWeights = qWeights,
                        weightScales = wScales,
                        biases = biases,
                        convrot = firstConvrot,
                        convrotGroupSize = firstGroupSize,
                        outDtype = outDtype,
                        inputAct = inputAct,
                    )
                }
            } else {
                x.int8LinearMulti(
                    qWeights = qWeights,
                    weightScales = wScales,
                    biases = biases,
                    convrot = firstConvrot,
                    convrotGroupSize = firstGroupSize,
                    outDtype = outDtype,
                    inputAct = inputAct,
                )
            }
            if (dispatchListener != null) {
                for (i in layerPrefixes.indices) {
                    dispatchListener.onCustomLinear(this, layerPrefixes[i], x, outs[i], device, inputAct)
                }
            }
            return outs
        }
        return layerPrefixes.map { linear(it, x, device, outDtype, inputAct) }
    }

    /**
     * Unified Embedding lookup supporting both BF16/FP16 and INT8 ConvRot embedding tables!
     * For INT8 tables, keeps the huge vocab table on CPU (or GPU) and only dequantizes & un-rotates
     * the queried token rows!
     */
    fun embedding(layerPrefix: String, indices: Tensor, device: Device, outDtype: DType): Tensor {
        val wKey = "$layerPrefix.weight"
        val w = this[wKey]
        val ggufSpec = ggufQuantSpecs[wKey]
        if (ggufSpec != null && w.dtype == DType.UINT8 && ggufSpec.logicalShape.size == 2) {
            val emb = Tensor.ggufEmbedding(
                rawWeight = w,
                indices = indices,
                ggmlType = ggufSpec.ggmlTypeId,
                vocabSize = ggufSpec.logicalShape[0],
                embedDim = ggufSpec.logicalShape[1],
                outDtype = outDtype,
            )
            return if (emb.device == device) emb else emb.to(device = device)
        }
        if (w.dtype == DType.INT8) {
            val scale = this["$layerPrefix.weight_scale"]
            val qCfg = quantConfigs[layerPrefix]
            val groupSize = if (qCfg == null || qCfg.convrot) (qCfg?.convrotGroupSize ?: 256) else 0
            // Perform sparse row gather on w's native device (CPU for giant 248k tables!), then move small [B, L, D] to GPU
            val emb = Tensor.int8Embedding(w, scale, indices, convrotGroupSize = groupSize, outDtype = outDtype)
            return if (emb.device == device) emb else emb.to(device = device)
        }
        val wReady = if (w.device == device && w.dtype == outDtype) w else w.to(device = device, dtype = outDtype)
        return Tensor.embedding(wReady, indices)
    }

    /**
     * Runs [block] with all weights matching [layerPrefix] staged on [device]:
     * - If the entire [WeightStore] is already resident on [device], runs with zero copy!
     * - Otherwise (streaming offload mode), stages ONLY this block's weights into a `comfy-aimdo` VBAR
     *   (falling back to direct CUDA copy if VBAR is unavailable), executes [block], and immediately
     *   unpins/releases the block's GPU memory!
     */
    inline fun <T> withLayerOnDevice(layerPrefix: String, device: Device, block: () -> T): T {
        if (!device.isCuda || currentDevice == device) {
            return block()
        }
        val staged = stageLayerToGpu(layerPrefix, device)
        val prev = setStagedLayer(staged)
        return try {
            block()
        } finally {
            setStagedLayer(prev)
            for (t in staged.values) {
                if (!t.isClosed) t.close()
            }
            resetStreamingVbarOffset()
        }
    }

    @PublishedApi
    internal fun setStagedLayer(map: Map<String, Tensor>?): Map<String, Tensor>? {
        val old = stagedLayer.get()
        stagedLayer.set(map)
        return old
    }

    @PublishedApi
    internal fun resetStreamingVbarOffset() {
        streamingVbar?.resetBumpOffset()
    }

    @PublishedApi
    internal fun stageLayerToGpu(layerPrefix: String, device: Device): Map<String, Tensor> {
        val matching = tensors.entries.filter {
            it.key.startsWith(layerPrefix) && !it.key.endsWith(".comfy_quant") && !it.key.endsWith(".comfy_attention.config")
        }
        val totalLayerBytes = matching.sumOf { (it.value.nbytes + 511L) and 511L.inv() }

        // Lazily allocate a comfy-aimdo VBAR ring large enough for one transformer block
        if (streamingVbar == null && AimdoManager.available && totalLayerBytes > 0) {
            val vbarSize = maxOf(totalLayerBytes * 2, 256L * 1024 * 1024)
            streamingVbar = AimdoManager.allocateVbar(vbarSize, device.index)?.also {
                it.prioritize()
                logger.info("Allocated comfy-aimdo VBAR ({} MB) for streaming {} layers", it.maxSizeBytes / (1024 * 1024), name)
            }
        }
        val vbar = streamingVbar
        vbar?.resetBumpOffset()

        val result = LinkedHashMap<String, Tensor>(matching.size)
        untrackedScope {
            for ((k, cpuTensor) in matching) {
                if (cpuTensor.device == device) {
                    result[k] = cpuTensor.clone()
                    continue
                }
                val staged = if (vbar != null && cpuTensor.nbytes > 0) {
                    val off = vbar.reserveSlot(cpuTensor.nbytes)
                    if (off != null) vbar.stageTensor(cpuTensor, off, autoTrack = false) else null
                } else null
                result[k] = staged ?: cpuTensor.to(device = device)
            }
        }
        return result
    }

    override fun moveTo(device: Device) {
        if (isClosed || currentDevice == device) return
        if (device.isCpu) {
            releaseStreamingVbar()
            fireReleaseDeviceResources()
        }
        val backing = mmapFile?.takeIf { !it.isClosed }
        var copiedToCpuAnon = false
        untrackedScope {
            for ((k, v) in tensors.entries.toList()) {
                if (k.endsWith(".comfy_quant") || k.endsWith(".comfy_attention.config")) continue
                if (v.device != device) {
                    val slice = if (backing != null && k !in mutatedKeys) mmapSlices[k] else null
                    val moved = when {
                        // Zero-copy mmap offload: drop GPU VRAM and re-slice read-only file mapping!
                        // Uses 0 bytes of anonymous CPU RAM and 0 bytes of GPU->CPU transfer!
                        device.isCpu && backing != null && slice != null -> {
                            // Keep small scale/metadata tensors in targetDtype; keep large tensors zero-copy in srcDtype.
                            val cpuDtype = if (slice.targetDtype == null || slice.targetDtype == slice.srcDtype) {
                                slice.targetDtype
                            } else if (slice.byteLength <= 65_536L) {
                                slice.targetDtype
                            } else {
                                null // zero-copy srcDtype; converted on the fly during moveTo(CUDA) or weight()
                            }
                            v.close()
                            backing.loadSlice(slice, device = Device.CPU, dtype = cpuDtype, autoTrack = false)
                        }
                        // Direct mmap -> CUDA load (handles dtype conversion on load if CPU kept raw zero-copy srcDtype)
                        device.isCuda && backing != null && slice != null && slice.targetDtype != null && v.dtype != slice.targetDtype -> {
                            v.close()
                            backing.loadSlice(slice, device = device, dtype = slice.targetDtype, autoTrack = false)
                        }
                        else -> {
                            if (device.isCpu) copiedToCpuAnon = true
                            val m = v.to(device = device)
                            v.close()
                            m
                        }
                    }
                    tensors[k] = moved
                }
            }
        }
        currentDevice = device
        if (device.isCpu || copiedToCpuAnon) {
            TorchRuntime.trimCpuMemory()
        }
    }

    fun applyLoraDelta(key: String, delta: Tensor, strength: Float) {
        val base = tensors[key] ?: return
        mutatedKeys.add(key)
        untrackedScope {
            val d = delta.to(device = base.device, dtype = DType.FLOAT32)
            val updated = (base.float32() + d * strength.toDouble()).to(dtype = base.dtype)
            d.close()
            base.close()
            tensors[key] = updated
        }
    }

    fun withLoraAdapters(extraAdapters: Map<String, List<LoraAdapter>>, suffix: String = "+LoRA"): WeightStore {
        val merged = LinkedHashMap<String, MutableList<LoraAdapter>>()
        for ((k, v) in loraAdapters) merged[k] = v.toMutableList()
        for ((k, v) in extraAdapters) merged.getOrPut(k) { mutableListOf() }.addAll(v)
        val retainedMmap = mmapFile?.takeIf { !it.isClosed }?.retain()
        return WeightStore(
            "$name$suffix",
            tensors,
            currentDevice,
            quantConfigs,
            merged,
            preferredAttentionBackend,
            mmapFile = retainedMmap,
            mmapSlices = mmapSlices,
            ggufQuantSpecs = ggufQuantSpecs,
        )
    }

    fun shallowCloneForLora(): WeightStore {
        val copy = LinkedHashMap<String, Tensor>(tensors.size)
        val backing = mmapFile?.takeIf { !it.isClosed }
        val retainedMmap = backing?.retain()
        untrackedScope {
            for ((k, v) in tensors) {
                val slice = if (backing != null && v.device.isCpu && k !in mutatedKeys) mmapSlices[k] else null
                copy[k] = if (backing != null && slice != null) {
                    val cpuDtype = if (slice.targetDtype == null || slice.targetDtype == slice.srcDtype || slice.byteLength <= 65_536L) {
                        slice.targetDtype
                    } else null
                    backing.loadSlice(slice, device = Device.CPU, dtype = cpuDtype, autoTrack = false)
                } else {
                    v.clone()
                }
            }
        }
        val merged = LinkedHashMap<String, MutableList<LoraAdapter>>()
        for ((k, v) in loraAdapters) merged[k] = v.toMutableList()
        return WeightStore(
            "$name+LoRA",
            copy,
            currentDevice,
            LinkedHashMap(quantConfigs),
            merged,
            preferredAttentionBackend,
            mmapFile = retainedMmap,
            mmapSlices = if (retainedMmap != null) mmapSlices else emptyMap(),
        )
    }

    override fun close() {
        if (isClosed) return
        isClosed = true
        VramCoordinator.unregister(this)
        fireReleaseDeviceResources()
        releaseStreamingVbar()
        for (t in tensors.values) {
            if (!t.isClosed) t.close()
        }
        tensors.clear()
        mmapFile?.close()
        TorchRuntime.trimCpuMemory()
    }

    companion object {
        private val E2M1_TABLE = floatArrayOf(
            0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f,
            -0f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f,
        )
        private val NVFP4_BYTE_LUT = FloatArray(512) { idx ->
            val byteVal = idx ushr 1
            val nibble = if ((idx and 1) == 0) (byteVal ushr 4) and 0xF else byteVal and 0xF
            E2M1_TABLE[nibble]
        }
        private val logger = LoggerFactory.getLogger(WeightStore::class.java)

        @PublishedApi
        internal val linearInputHookLocal = ThreadLocal<((layerPrefix: String, x: Tensor, device: Device) -> Tensor)?>()

        /** Runs [block] with a scoped [hook] intercepting the input to every [WeightStore.linear] call. */
        inline fun <T> withLinearInputHook(
            noinline hook: ((layerPrefix: String, x: Tensor, device: Device) -> Tensor)?,
            block: () -> T,
        ): T {
            if (hook == null) return block()
            val prev = linearInputHookLocal.get()
            val composed: (String, Tensor, Device) -> Tensor = if (prev == null) hook else { prefix, x, dev ->
                hook(prefix, prev(prefix, x, dev), dev)
            }
            linearInputHookLocal.set(composed)
            return try {
                block()
            } finally {
                linearInputHookLocal.set(prev)
            }
        }

        /**
         * Parses both per-layer `*.comfy_quant` U8 JSON tensors AND safetensors header `_quantization_metadata`
         * into a [WeightStore] ready for transparent INT8 W8A8 ConvRot execution.
         */
        fun loadFromSafetensors(
            st: SafetensorsFile,
            name: String,
            keyFilter: (String) -> Boolean = { true },
            keyRename: (String) -> String = { it },
            floatTargetDtype: DType? = null,
        ): WeightStore {
            val quantConfigs = LinkedHashMap<String, QuantLayerConfig>()

            // 1. Parse header `_quantization_metadata` if present (e.g. anima-int8-convrot.safetensors)
            st.metadata["_quantization_metadata"]?.let { rawMeta ->
                runCatching {
                    val root = Json.parseToJsonElement(rawMeta).jsonObject
                    val layersObj = root["layers"]?.jsonObject ?: return@runCatching
                    for ((layerKey, cfgEl) in layersObj) {
                        val obj = cfgEl.jsonObject
                        val fmt = obj["format"]?.jsonPrimitive?.contentOrNull ?: "int8_tensorwise"
                        val convrot = obj["convrot"]?.jsonPrimitive?.booleanOrNull == true
                        val gs = obj["convrot_groupsize"]?.jsonPrimitive?.intOrNull ?: 256
                        val renamed = keyRename("$layerKey.weight").removeSuffix(".weight")
                        quantConfigs[renamed] = QuantLayerConfig(fmt, convrot, gs)
                    }
                }
            }

            // 2. Load tensors via zero-copy mmap on CPU; retain ref-counted mmap for zero-RAM GPU->CPU offloads!
            val map = LinkedHashMap<String, Tensor>(st.entries.size)
            val slices = LinkedHashMap<String, MmapTensorSlice>(st.entries.size)
            val retainedMmap = st.retainMmap()
            var preferredAttn: AttentionBackend? = null
            try {
                for ((rawKey, entry) in st.entries) {
                    if (!keyFilter(rawKey)) continue
                    val key = keyRename(rawKey)

                    if (key.endsWith(".comfy_quant")) {
                        // Decode UTF-8 JSON bytes directly without keeping dummy U8 tensor in store
                        val layerPrefix = key.removeSuffix(".comfy_quant")
                        val bytes = st.loadTensor(rawKey, device = Device.CPU, autoTrack = false).use { it.toByteArray() }
                        runCatching {
                            val obj = Json.parseToJsonElement(String(bytes, Charsets.UTF_8)).jsonObject
                            val fmt = obj["format"]?.jsonPrimitive?.contentOrNull ?: "int8_tensorwise"
                            val convrot = obj["convrot"]?.jsonPrimitive?.booleanOrNull == true
                            val gs = obj["convrot_groupsize"]?.jsonPrimitive?.intOrNull ?: 256
                            quantConfigs[layerPrefix] = QuantLayerConfig(fmt, convrot, gs)
                        }
                        continue
                    }
                    if (key.endsWith(".comfy_attention.config")) {
                        if (preferredAttn == null) {
                            val bytes = st.loadTensor(rawKey, device = Device.CPU, autoTrack = false).use { it.toByteArray() }
                            runCatching {
                                val obj = Json.parseToJsonElement(String(bytes, Charsets.UTF_8)).jsonObject
                                val attnName = obj["attention"]?.jsonPrimitive?.contentOrNull
                                if (attnName != null) {
                                    preferredAttn = AttentionBackend.fromComfyName(attnName)
                                }
                            }
                        }
                        continue
                    }

                    val targetDtype = when {
                        entry.dtype == DType.INT8 || entry.dtype == DType.UINT8 || entry.dtype == DType.INT64 -> null
                        entry.dtype == DType.FLOAT8_E4M3FN || entry.dtype == DType.FLOAT8_E5M2 -> null // keep FP8 native 1-byte!
                        key.endsWith(".weight_scale") || key.endsWith(".input_scale") ||
                            key.endsWith(".scale_weight") || key.endsWith(".scale_input") -> DType.FLOAT32
                        entry.dtype == DType.FLOAT32 -> null // keep F32 norms/bn stats/A_log precise!
                        else -> floatTargetDtype
                    }
                    val slice = MmapTensorSlice(
                        byteOffset = st.dataBaseOffset + entry.dataStart,
                        byteLength = entry.byteLength,
                        shape = entry.shape,
                        srcDtype = entry.dtype,
                        targetDtype = targetDtype,
                    )
                    slices[key] = slice
                    // Keep large weights zero-copy in srcDtype on CPU if dtype differs; converted on GPU load
                    val cpuDtype = if (targetDtype == null || targetDtype == entry.dtype || entry.byteLength <= 65_536L) {
                        targetDtype
                    } else null
                    map[key] = retainedMmap.loadSlice(slice, device = Device.CPU, dtype = cpuDtype, autoTrack = false)
                }
            } catch (t: Throwable) {
                for (tensor in map.values) {
                    if (!tensor.isClosed) tensor.close()
                }
                retainedMmap.close()
                throw t
            }

            if (quantConfigs.isNotEmpty() || preferredAttn != null) {
                logger.info("Loaded {} with {} INT8 quantized layer(s) (convrot={}, preferredAttn={})",
                    name, quantConfigs.size, quantConfigs.values.count { it.convrot }, preferredAttn?.comfyName ?: "default")
            }
            return WeightStore(
                name = name,
                tensors = map,
                initialDevice = Device.CPU,
                quantConfigs = quantConfigs,
                preferredAttentionBackend = preferredAttn,
                mmapFile = retainedMmap,
                mmapSlices = slices,
            )
        }

        /**
         * Loads a GGUF quantized checkpoint (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q4_1`,
         * `Q5_0`, `Q5_1`, `Q8_0`, `F16`, `BF16`, `F32`) into a [WeightStore] with **zero upfront
         * dequantization**: 2D quantized weights remain compressed as raw `UINT8` GGML blocks in
         * RAM & VRAM and are dequantized on-the-fly per layer on GPU via native CUDA kernels.
         */
        fun loadFromGguf(
            gguf: GgufFile,
            name: String,
            keyFilter: (String) -> Boolean = { true },
            keyRename: (String) -> String = { it },
            floatTargetDtype: DType = DType.BFLOAT16,
            keepQuantized: Boolean = true,
        ): WeightStore {
            val map = LinkedHashMap<String, Tensor>(gguf.entries.size)
            val ggufSpecs = LinkedHashMap<String, GgufQuantSpec>()
            try {
                for ((rawKey, entry) in gguf.entries) {
                    if (!keyFilter(rawKey)) continue
                    val key = keyRename(rawKey)
                    val gType = entry.ggmlType
                    if (keepQuantized && gType != null && gType.isQuantized && entry.shape.size == 2) {
                        map[key] = gguf.loadRawQuantizedTensor(rawKey, device = Device.CPU, autoTrack = false)
                        ggufSpecs[key] = GgufQuantSpec(entry.ggmlTypeId, entry.shape)
                    } else {
                        val targetDtype = if (entry.shape.size == 1 && gType == GgmlType.F32) DType.FLOAT32 else floatTargetDtype
                        map[key] = gguf.loadTensor(rawKey, device = Device.CPU, dtype = targetDtype, autoTrack = false)
                    }
                }
            } catch (t: Throwable) {
                for (tensor in map.values) if (!tensor.isClosed) tensor.close()
                throw t
            }
            logger.info(
                "Loaded GGUF '{}' ({} tensors, {} kept quantized on-the-fly, {} MB total)",
                name, map.size, ggufSpecs.size, map.values.sumOf { it.nbytes } / (1024 * 1024),
            )
            return WeightStore(
                name = name,
                tensors = map,
                initialDevice = Device.CPU,
                ggufQuantSpecs = ggufSpecs,
            )
        }

        /**
         * Quantizes dense 2D linear `.weight` tensors in-place to FP8 (`FLOAT8_E4M3FN` or `FLOAT8_E5M2`) with per-tensor
         * float32 `.weight_scale` when requested via `UNETLoader` `weight_dtype`.
         */
        fun quantizeLinearsToFp8InPlace(store: WeightStore, fp8Dtype: DType) {
            val maxVal = if (fp8Dtype == DType.FLOAT8_E4M3FN) 448.0 else 57344.0
            val keysToQuant = store.keys.filter { k ->
                k.endsWith(".weight") &&
                    !k.contains("norm", ignoreCase = true) &&
                    !k.contains("embed", ignoreCase = true) &&
                    !k.contains("pos_emb", ignoreCase = true)
            }
            var count = 0
            for (k in keysToQuant) {
                val t = store.opt(k) ?: continue
                if (t.ndim != 2 || t.dtype == fp8Dtype || t.dtype == DType.INT8) continue
                if (t.size(0) < 64 || t.size(1) < 64) continue
                val (qTensor, scaleTensor) = untrackedScope {
                    tensorScope {
                        val f32 = t.float32().cpu()
                        val arr = f32.toFloatArray()
                        var amax = 1e-12
                        for (v in arr) {
                            val a = kotlin.math.abs(v.toDouble())
                            if (a > amax) amax = a
                        }
                        val scale = (amax / maxVal).toFloat()
                        val q = (f32 / scale.toDouble()).clamp(-maxVal, maxVal).to(fp8Dtype)
                        val s = Tensor.fromFloatArray(floatArrayOf(scale), 1L)
                        keep(q); keep(s)
                        q to s
                    }
                }
                store.put(k, qTensor)
                store.put(k.removeSuffix(".weight") + ".weight_scale", scaleTensor)
                count++
            }
            if (count > 0) {
                logger.info("Cast {} linear weights in '{}' to {} (FP8)", count, store.name, fp8Dtype.name)
            }
        }
    }
}

/**
 * Latent space normalization & fast RGB preview matrix (exact ComfyUI `latent_formats.py` constants).
 * Open (`abstract`) so custom extensions/plugins can define new latent formats (e.g. Microraptor 67ch/96ch, Nanosaur2).
 */
abstract class LatentFormat {
    abstract val latentChannels: Int
    abstract val latentDimensions: Int // 2 for [B,C,H,W], 3 for [B,C,T,H,W]
    abstract val spatialDownscaleRatio: Int
    open val rgbFactors: Array<FloatArray> = emptyArray()
    open val rgbBias: FloatArray = floatArrayOf(0f, 0f, 0f)

    abstract fun processIn(latent: Tensor): Tensor
    abstract fun processOut(latent: Tensor): Tensor

    open fun fixEmptyLatent(latent: Tensor): Tensor {
        var x = latent
        // Adjust spatial downscale ratio if caller passed an 8x empty latent (e.g. EmptyLatentImage 4ch / EmptySD3 16ch)
        // into a 16x model (MOSS/Flux2 128ch, Microraptor 67ch/96ch, etc.)
        val isAllZero = x.abs().mean().itemDouble() == 0.0
        val inCh = x.size(1).toInt()
        if (isAllZero && spatialDownscaleRatio == 16 && inCh != latentChannels && inCh in setOf(4, 16) && latentChannels !in setOf(4, 16)) {
            val newH = maxOf(1L, x.size(-2) / 2)
            val newW = maxOf(1L, x.size(-1) / 2)
            x = Tensor.zeros(x.size(0), latentChannels.toLong(), newH, newW, dtype = x.dtype, device = x.device)
        } else if (inCh != latentChannels) {
            val shape = x.shape.copyOf()
            shape[1] = latentChannels.toLong()
            x = Tensor.zeros(*shape, dtype = x.dtype, device = x.device)
        }
        if (latentDimensions == 3 && x.ndim == 4) {
            x = x.unsqueeze(2)
        } else if (latentDimensions == 2 && x.ndim == 5) {
            x = x.select(2, 0)
        }
        return x
    }

    open fun toPreviewImage(latent: Tensor): BufferedImage? {
        if (ai.quirkyui.core.QuirkyRuntimeSettings.previewMode == ai.quirkyui.core.LatentPreviewMode.TAESD) {
            TaesdPreviewDecoder.decodePreview(latent, latentChannels)?.let { return it }
        }
        if (rgbFactors.isEmpty()) return null
        return try {
            tensorScope {
                val x4d = if (latent.ndim == 5) latent.select(2, 0) else latent
                val first = x4d.select(0, 0).float32().cpu()
                renderRgbPreview(first, rgbFactors, rgbBias)
            }
        } catch (_: Throwable) {
            null
        }
    }

    protected fun renderRgbPreview(chw: Tensor, factors: Array<FloatArray>, bias: FloatArray): BufferedImage {
        val c = chw.size(0).toInt()
        val h = chw.size(1).toInt()
        val w = chw.size(2).toInt()
        val flat = chw.toFloatArray()
        val img = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
        val hw = h * w
        val chLimit = minOf(c, factors.size)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val px = row + x
                var r = bias[0]; var g = bias[1]; var b = bias[2]
                for (ch in 0 until chLimit) {
                    val v = flat[ch * hw + px]
                    r += v * factors[ch][0]
                    g += v * factors[ch][1]
                    b += v * factors[ch][2]
                }
                val ri = (((r + 1f) * 0.5f).coerceIn(0f, 1f) * 255f).roundToInt()
                val gi = (((g + 1f) * 0.5f).coerceIn(0f, 1f) * 255f).roundToInt()
                val bi = (((b + 1f) * 0.5f).coerceIn(0f, 1f) * 255f).roundToInt()
                img.setRGB(x, y, (ri shl 16) or (gi shl 8) or bi)
            }
        }
        return img
    }

    data object SDXL : LatentFormat() {
        override val latentChannels = 4
        override val latentDimensions = 2
        override val spatialDownscaleRatio = 8
        const val SCALE_FACTOR = 0.13025

        override val rgbFactors = arrayOf(
            floatArrayOf(0.3651f, 0.4232f, 0.4341f),
            floatArrayOf(-0.2533f, -0.0042f, 0.1068f),
            floatArrayOf(0.1076f, 0.1111f, -0.0362f),
            floatArrayOf(-0.3165f, -0.2492f, -0.2188f),
        )
        override val rgbBias = floatArrayOf(0.1084f, -0.0175f, -0.0011f)

        override fun processIn(latent: Tensor): Tensor = latent * SCALE_FACTOR
        override fun processOut(latent: Tensor): Tensor = latent / SCALE_FACTOR
    }

    data object Wan21 : LatentFormat() {
        override val latentChannels = 16
        override val latentDimensions = 3
        override val spatialDownscaleRatio = 8

        private val meanVals = floatArrayOf(
            -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
            0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f,
        )
        private val stdVals = floatArrayOf(
            2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
            3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
        )

        override val rgbFactors = arrayOf(
            floatArrayOf(-0.1299f, -0.1692f, 0.2932f),
            floatArrayOf(0.0671f, 0.0406f, 0.0442f),
            floatArrayOf(0.3568f, 0.2548f, 0.1747f),
            floatArrayOf(0.0372f, 0.2344f, 0.1420f),
            floatArrayOf(0.0313f, 0.0189f, -0.0328f),
            floatArrayOf(0.0296f, -0.0956f, -0.0665f),
            floatArrayOf(-0.3477f, -0.4059f, -0.2925f),
            floatArrayOf(0.0166f, 0.1902f, 0.1975f),
            floatArrayOf(-0.0412f, 0.0267f, -0.1364f),
            floatArrayOf(-0.1293f, 0.0740f, 0.1636f),
            floatArrayOf(0.0680f, 0.3019f, 0.1128f),
            floatArrayOf(0.0032f, 0.0581f, 0.0639f),
            floatArrayOf(-0.1251f, 0.0927f, 0.1699f),
            floatArrayOf(0.0060f, -0.0633f, 0.0005f),
            floatArrayOf(0.3477f, 0.2275f, 0.2950f),
            floatArrayOf(0.1984f, 0.0913f, 0.1861f),
        )
        override val rgbBias = floatArrayOf(-0.1835f, -0.0868f, -0.3360f)

        override fun processIn(latent: Tensor): Tensor = tensorScope {
            val shape = if (latent.ndim == 5) longArrayOf(1, 16, 1, 1, 1) else longArrayOf(1, 16, 1, 1)
            val mean = Tensor.fromFloatArray(meanVals, *shape).to(device = latent.device, dtype = latent.dtype)
            val std = Tensor.fromFloatArray(stdVals, *shape).to(device = latent.device, dtype = latent.dtype)
            (latent - mean) / std
        }

        override fun processOut(latent: Tensor): Tensor = tensorScope {
            val shape = if (latent.ndim == 5) longArrayOf(1, 16, 1, 1, 1) else longArrayOf(1, 16, 1, 1)
            val mean = Tensor.fromFloatArray(meanVals, *shape).to(device = latent.device, dtype = latent.dtype)
            val std = Tensor.fromFloatArray(stdVals, *shape).to(device = latent.device, dtype = latent.dtype)
            latent * std + mean
        }
    }

    /** Flux 2 / MOSS-Image 128-channel 16x spatial downscale latent format (identity scale, BN in VAE). */
    data object Flux2 : LatentFormat() {
        override val latentChannels = 128
        override val latentDimensions = 2
        override val spatialDownscaleRatio = 16

        override val rgbFactors = arrayOf(
            floatArrayOf(0.0058f, 0.0113f, 0.0073f), floatArrayOf(0.0495f, 0.0443f, 0.0836f),
            floatArrayOf(-0.0099f, 0.0096f, 0.0644f), floatArrayOf(0.2144f, 0.3009f, 0.3652f),
            floatArrayOf(0.0166f, -0.0039f, -0.0054f), floatArrayOf(0.0157f, 0.0103f, -0.0160f),
            floatArrayOf(-0.0398f, 0.0902f, -0.0235f), floatArrayOf(-0.0052f, 0.0095f, 0.0109f),
            floatArrayOf(-0.3527f, -0.2712f, -0.1666f), floatArrayOf(-0.0301f, -0.0356f, -0.0180f),
            floatArrayOf(-0.0107f, 0.0078f, 0.0013f), floatArrayOf(0.0746f, 0.0090f, -0.0941f),
            floatArrayOf(0.0156f, 0.0169f, 0.0070f), floatArrayOf(-0.0034f, -0.0040f, -0.0114f),
            floatArrayOf(0.0032f, 0.0181f, 0.0080f), floatArrayOf(-0.0939f, -0.0008f, 0.0186f),
            floatArrayOf(0.0018f, 0.0043f, 0.0104f), floatArrayOf(0.0284f, 0.0056f, -0.0127f),
            floatArrayOf(-0.0024f, -0.0022f, -0.0030f), floatArrayOf(0.1207f, -0.0026f, 0.0065f),
            floatArrayOf(0.0128f, 0.0101f, 0.0142f), floatArrayOf(0.0137f, -0.0072f, -0.0007f),
            floatArrayOf(0.0095f, 0.0092f, -0.0059f), floatArrayOf(0.0000f, -0.0077f, -0.0049f),
            floatArrayOf(-0.0465f, -0.0204f, -0.0312f), floatArrayOf(0.0095f, 0.0012f, -0.0066f),
            floatArrayOf(0.0290f, -0.0034f, 0.0025f), floatArrayOf(0.0220f, 0.0169f, -0.0048f),
            floatArrayOf(-0.0332f, -0.0457f, -0.0468f), floatArrayOf(-0.0085f, 0.0389f, 0.0609f),
            floatArrayOf(-0.0076f, 0.0003f, -0.0043f), floatArrayOf(-0.0111f, -0.0460f, -0.0614f),
        )
        override val rgbBias = floatArrayOf(-0.0329f, -0.0718f, -0.0851f)

        override fun processIn(latent: Tensor): Tensor = latent.clone()
        override fun processOut(latent: Tensor): Tensor = latent.clone()

        override fun toPreviewImage(latent: Tensor): BufferedImage? = try {
            tensorScope {
                val h = latent.size(2); val w = latent.size(3)
                val unpatched = latent.select(0, 0).float32().cpu()
                    .reshape(32, 2, 2, h, w).permute(0, 3, 1, 4, 2).contiguous()
                    .reshape(32, h * 2, w * 2)
                renderRgbPreview(unpatched, rgbFactors, rgbBias)
            }
        } catch (_: Throwable) {
            null
        }
    }

    /** Flux 1 (16-channel, 8x spatial downscale) latent format. */
    data object Flux : LatentFormat() {
        override val latentChannels = 16
        override val latentDimensions = 2
        override val spatialDownscaleRatio = 8
        private const val SCALE = 0.3611
        private const val SHIFT = 0.1159

        override fun processIn(latent: Tensor): Tensor = tensorScope {
            (latent - SHIFT) * SCALE
        }

        override fun processOut(latent: Tensor): Tensor = tensorScope {
            (latent / SCALE) + SHIFT
        }
    }

    /** SD3 (16-channel, 8x spatial downscale) latent format. */
    data object SD3 : LatentFormat() {
        override val latentChannels = 16
        override val latentDimensions = 2
        override val spatialDownscaleRatio = 8
        private const val SCALE = 1.5305
        private const val SHIFT = 0.0609

        override fun processIn(latent: Tensor): Tensor = tensorScope {
            (latent - SHIFT) * SCALE
        }

        override fun processOut(latent: Tensor): Tensor = tensorScope {
            (latent / SCALE) + SHIFT
        }
    }

    /** Qwen-Image 2.1 (64-channel, 16x spatial downscale) latent format. */
    data object QwenImage21 : LatentFormat() {
        override val latentChannels = 64
        override val latentDimensions = 2
        override val spatialDownscaleRatio = 16

        private val meanArr = floatArrayOf(
            0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
            1.8873f, -1.7177f, -0.6510f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
            2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
            -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
            -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
            -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
            -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
            0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f,
        )
        private val stdArr = floatArrayOf(
            3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
            3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
            3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
            3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
            3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
            3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
            3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
            3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
        )

        override val rgbFactors = arrayOf(
            floatArrayOf(-0.0158f, -0.0115f, -0.0174f), floatArrayOf(0.0030f, 0.0120f, 0.0027f),
            floatArrayOf(0.0637f, 0.0470f, -0.0127f), floatArrayOf(0.0360f, 0.0661f, -0.0030f),
            floatArrayOf(0.0159f, 0.0181f, 0.0082f), floatArrayOf(0.0132f, 0.0326f, 0.0169f),
            floatArrayOf(0.0191f, 0.0261f, 0.0136f), floatArrayOf(-0.0146f, -0.0276f, -0.0361f),
            floatArrayOf(0.0187f, -0.0024f, -0.0072f), floatArrayOf(-0.1059f, -0.0090f, 0.0350f),
            floatArrayOf(-0.0195f, -0.0226f, -0.0138f), floatArrayOf(-0.0295f, 0.0024f, -0.0215f),
            floatArrayOf(0.0191f, -0.0393f, -0.0001f), floatArrayOf(-0.0144f, -0.0166f, -0.0272f),
            floatArrayOf(0.0389f, 0.0430f, 0.0445f), floatArrayOf(-0.0153f, -0.0336f, 0.0031f),
            floatArrayOf(0.0339f, 0.0122f, 0.0220f), floatArrayOf(-0.0136f, -0.0078f, -0.0120f),
            floatArrayOf(-0.0340f, -0.0282f, -0.0245f), floatArrayOf(-0.0133f, -0.0176f, -0.0133f),
            floatArrayOf(0.0109f, -0.0087f, 0.0096f), floatArrayOf(-0.0010f, 0.0044f, 0.0016f),
            floatArrayOf(0.0301f, 0.0053f, 0.0361f), floatArrayOf(-0.0281f, -0.0205f, -0.0032f),
            floatArrayOf(-0.0725f, 0.0002f, 0.0160f), floatArrayOf(-0.0036f, 0.0158f, 0.0807f),
            floatArrayOf(0.0087f, 0.0040f, -0.0053f), floatArrayOf(-0.0260f, 0.0183f, -0.0077f),
            floatArrayOf(-0.0039f, -0.0035f, -0.0107f), floatArrayOf(-0.0026f, 0.0172f, 0.0237f),
            floatArrayOf(0.0088f, 0.0078f, 0.0078f), floatArrayOf(-0.0087f, -0.0310f, -0.0122f),
            floatArrayOf(-0.0027f, 0.0018f, 0.0094f), floatArrayOf(-0.0064f, 0.0292f, -0.0256f),
            floatArrayOf(0.0594f, 0.1049f, 0.1180f), floatArrayOf(0.0103f, -0.0103f, -0.0026f),
            floatArrayOf(-0.0091f, 0.0025f, -0.0015f), floatArrayOf(0.0178f, 0.0243f, 0.0292f),
            floatArrayOf(-0.0063f, -0.0012f, 0.0202f), floatArrayOf(0.0452f, 0.0246f, 0.0143f),
            floatArrayOf(0.0149f, 0.0270f, 0.0052f), floatArrayOf(0.1484f, 0.0801f, 0.0804f),
            floatArrayOf(-0.0120f, 0.0040f, 0.0010f), floatArrayOf(0.0181f, 0.0051f, -0.0021f),
            floatArrayOf(0.0132f, 0.0050f, 0.0019f), floatArrayOf(0.0291f, 0.0020f, 0.0092f),
            floatArrayOf(0.0066f, -0.0410f, -0.1314f), floatArrayOf(-0.1153f, -0.0629f, -0.0802f),
            floatArrayOf(0.0258f, 0.0378f, 0.0298f), floatArrayOf(0.0375f, 0.1139f, 0.0468f),
            floatArrayOf(-0.0142f, -0.0126f, -0.0276f), floatArrayOf(0.0339f, 0.0153f, 0.0138f),
            floatArrayOf(0.0346f, 0.0211f, 0.0267f), floatArrayOf(0.0369f, -0.0431f, -0.0993f),
            floatArrayOf(-0.0052f, -0.0092f, 0.0056f), floatArrayOf(-0.0279f, 0.0410f, -0.0357f),
            floatArrayOf(0.0036f, 0.0017f, -0.0083f), floatArrayOf(-0.0441f, -0.0367f, -0.0454f),
            floatArrayOf(-0.0001f, -0.0092f, -0.0001f), floatArrayOf(-0.0222f, -0.0183f, -0.0051f),
            floatArrayOf(0.0039f, 0.0053f, -0.0184f), floatArrayOf(-0.0094f, -0.0075f, -0.0143f),
            floatArrayOf(-0.0066f, -0.0088f, -0.0063f), floatArrayOf(0.0220f, 0.0074f, 0.0100f),
        )
        override val rgbBias = floatArrayOf(-0.1228f, -0.1869f, -0.3083f)

        override fun processIn(latent: Tensor): Tensor = tensorScope {
            val mean = Tensor.fromFloatArray(meanArr, 1L, 64L, 1L, 1L).to(device = latent.device, dtype = latent.dtype)
            val std = Tensor.fromFloatArray(stdArr, 1L, 64L, 1L, 1L).to(device = latent.device, dtype = latent.dtype)
            (latent - mean) / std
        }

        override fun processOut(latent: Tensor): Tensor = tensorScope {
            val mean = Tensor.fromFloatArray(meanArr, 1L, 64L, 1L, 1L).to(device = latent.device, dtype = latent.dtype)
            val std = Tensor.fromFloatArray(stdArr, 1L, 64L, 1L, 1L).to(device = latent.device, dtype = latent.dtype)
            latent * std + mean
        }
    }

    /** Pixel-space diffusion format (PiD / PixelDiT: 3 RGB channels in [-1, 1], 1x spatial ratio). */
    data object PixelSpace : LatentFormat() {
        override val latentChannels = 3
        override val latentDimensions = 2
        override val spatialDownscaleRatio = 1

        override fun processIn(latent: Tensor): Tensor = latent.clone()
        override fun processOut(latent: Tensor): Tensor = latent.clone()

        override fun toPreviewImage(latent: Tensor): BufferedImage? = try {
            tensorScope {
                val img = latent.select(0, 0).float32().cpu() // [3, H, W] in [-1, 1]
                val h = img.size(1).toInt()
                val w = img.size(2).toInt()
                val hw = h * w
                val data = ((img + 1.0) * 127.5).clamp(0.0, 255.0).contiguous().toFloatArray()
                val bi = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
                val pixels = IntArray(hw)
                for (i in 0 until hw) {
                    val r = data[i].toInt().coerceIn(0, 255)
                    val g = data[hw + i].toInt().coerceIn(0, 255)
                    val b = data[2 * hw + i].toInt().coerceIn(0, 255)
                    pixels[i] = (r shl 16) or (g shl 8) or b
                }
                bi.setRGB(0, 0, w, h, pixels, 0, w)
                bi
            }
        } catch (_: Throwable) {
            null
        }
    }

    /** ACE Music v1 Flash 1D 128-channel audio latent format (`[B, 128, frames]`, 1920 samples/frame @ 48 kHz = 25 fps). */
    data object AceMusicFlash : LatentFormat() {
        override val latentChannels = 128
        override val latentDimensions = 1
        override val spatialDownscaleRatio = 1920

        override fun processIn(latent: Tensor): Tensor = latent.clone()
        override fun processOut(latent: Tensor): Tensor = latent.clone()

        override fun fixEmptyLatent(latent: Tensor): Tensor {
            if (latent.ndim == 3 && latent.size(1) == latentChannels.toLong()) {
                return latent
            }
            val frames = latent.size(-1).coerceAtLeast(1L)
            return Tensor.zeros(latent.size(0), latentChannels.toLong(), frames, dtype = latent.dtype, device = latent.device)
        }

        override fun toPreviewImage(latent: Tensor): BufferedImage? = null
    }
}

interface TextEncoderModel : CacheableResource {
    val name: String
    val weightStore: WeightStore? get() = null
    val isClosed: Boolean get() = weightStore?.isClosed == true
    override val isCacheValid: Boolean get() = !isClosed
    fun releaseWeights() { weightStore?.close() }
    fun encode(prompt: String, extraOptions: Map<String, Any?> = emptyMap()): Conditioning
    fun withWeightStore(newWeights: WeightStore, suffix: String = "+LoRA"): TextEncoderModel? = null
    /** Non-destructively stacks LoRA/dense weight patches onto this text encoder (ComfyUI `CLIP.add_patches` parity). */
    fun withWeightPatches(extraAdapters: Map<String, List<LoraAdapter>>, suffix: String = "+patch"): TextEncoderModel? =
        weightStore?.withLoraAdapters(extraAdapters, suffix)?.let { withWeightStore(it, suffix) }
    /** Wraps [encode] cleanly (e.g. prompt preprocessing, embedding steering, textual inversion). */
    fun withForwardWrapper(
        wrapper: (prompt: String, extraOptions: Map<String, Any?>, next: (String, Map<String, Any?>) -> Conditioning) -> Conditioning,
    ): TextEncoderModel = WrappedTextEncoderModel(this, wrapper)
    /** Returns a shallow clone configured with ComfyUI CLIP-skip `stopAtLayer` (e.g. `-1`, `-2`, `-3`). */
    fun withClipSkip(stopAtLayer: Int): TextEncoderModel = this
}

private class WrappedTextEncoderModel(
    private val delegate: TextEncoderModel,
    private val wrapper: (String, Map<String, Any?>, (String, Map<String, Any?>) -> Conditioning) -> Conditioning,
) : TextEncoderModel {
    override val name: String get() = delegate.name
    override val weightStore: WeightStore? get() = delegate.weightStore
    override val isClosed: Boolean get() = delegate.isClosed
    override val isCacheValid: Boolean get() = delegate.isCacheValid
    override fun releaseWeights() = delegate.releaseWeights()
    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning =
        wrapper(prompt, extraOptions) { p, opts -> delegate.encode(p, opts) }
    override fun withWeightStore(newWeights: WeightStore, suffix: String): TextEncoderModel? =
        delegate.withWeightStore(newWeights, suffix)?.let { WrappedTextEncoderModel(it, wrapper) }
    override fun withClipSkip(stopAtLayer: Int): TextEncoderModel =
        WrappedTextEncoderModel(delegate.withClipSkip(stopAtLayer), wrapper)
}

interface VaeModel : CacheableResource {
    val name: String
    val spatialDownscaleRatio: Int get() = 8
    val latentChannels: Int get() = 4
    val audioSampleRate: Int get() = 44100
    val isAudioVae: Boolean get() = false
    val weightStore: WeightStore? get() = null
    val isClosed: Boolean get() = weightStore?.isClosed == true
    override val isCacheValid: Boolean get() = !isClosed
    fun releaseWeights() { weightStore?.close() }
    fun decode(latent: Tensor): ImageBatch
    fun encode(image: ImageBatch): Tensor

    /** Decodes audio latent `[B, C, T]` into [AudioData] (`waveform` `[B, channels, samples]`, `sampleRate`). */
    fun decodeAudio(latent: Tensor): AudioData =
        throw UnsupportedOperationException("VAE '$name' does not support audio decoding")

    /** Encodes [AudioData] into a 1D audio latent `[B, C, T]`. */
    fun encodeAudio(audio: AudioData): Tensor =
        throw UnsupportedOperationException("VAE '$name' does not support audio encoding")

    /** Decodes latent to unclamped float32 `[B, H, W, C]` tensor (for HDR workflows). Defaults to `[0, 1]` `decode`. */
    fun decodeRaw(latent: Tensor): Tensor = decode(latent).tensor

    fun withWeightStore(newWeights: WeightStore, suffix: String = "+LoRA"): VaeModel? = null
    fun withWeightPatches(extraAdapters: Map<String, List<LoraAdapter>>, suffix: String = "+patch"): VaeModel? =
        weightStore?.withLoraAdapters(extraAdapters, suffix)?.let { withWeightStore(it, suffix) }
    fun withDecodeWrapper(wrapper: (latent: Tensor, next: (Tensor) -> ImageBatch) -> ImageBatch): VaeModel =
        WrappedVaeModel(this, decodeWrapper = wrapper)
    fun withEncodeWrapper(wrapper: (image: ImageBatch, next: (ImageBatch) -> Tensor) -> Tensor): VaeModel =
        WrappedVaeModel(this, encodeWrapper = wrapper)
}

private class WrappedVaeModel(
    private val delegate: VaeModel,
    private val decodeWrapper: ((Tensor, (Tensor) -> ImageBatch) -> ImageBatch)? = null,
    private val encodeWrapper: ((ImageBatch, (ImageBatch) -> Tensor) -> Tensor)? = null,
) : VaeModel {
    override val name: String get() = delegate.name
    override val spatialDownscaleRatio: Int get() = delegate.spatialDownscaleRatio
    override val latentChannels: Int get() = delegate.latentChannels
    override val audioSampleRate: Int get() = delegate.audioSampleRate
    override val isAudioVae: Boolean get() = delegate.isAudioVae
    override val weightStore: WeightStore? get() = delegate.weightStore
    override val isClosed: Boolean get() = delegate.isClosed
    override val isCacheValid: Boolean get() = delegate.isCacheValid
    override fun releaseWeights() = delegate.releaseWeights()
    override fun decode(latent: Tensor): ImageBatch =
        decodeWrapper?.invoke(latent) { delegate.decode(it) } ?: delegate.decode(latent)
    override fun encode(image: ImageBatch): Tensor =
        encodeWrapper?.invoke(image) { delegate.encode(it) } ?: delegate.encode(image)
    override fun decodeAudio(latent: Tensor): AudioData = delegate.decodeAudio(latent)
    override fun encodeAudio(audio: AudioData): Tensor = delegate.encodeAudio(audio)
    override fun decodeRaw(latent: Tensor): Tensor =
        decodeWrapper?.invoke(latent) { delegate.decode(it) }?.tensor ?: delegate.decodeRaw(latent)
    override fun withWeightStore(newWeights: WeightStore, suffix: String): VaeModel? =
        delegate.withWeightStore(newWeights, suffix)?.let { WrappedVaeModel(it, decodeWrapper, encodeWrapper) }
}

/** Context passed to a ComfyUI-compatible custom CFG function (`set_model_sampler_cfg_function`). */
data class CfgPatchContext(
    val x: Tensor,
    val sigma: Float,
    val stepIndex: Int,
    val totalSteps: Int,
    val condDenoised: Tensor,
    val uncondDenoised: Tensor,
    val condPred: Tensor,
    val uncondPred: Tensor,
    val cfgScale: Float,
    val device: Device,
    val model: DiffusionModel,
)

/** Replaces CFG combination (`uncondDenoised + (condDenoised - uncondDenoised) * cfgScale`). Returns combined denoised x0. */
typealias CfgPatch = (CfgPatchContext) -> Tensor

/** Context passed to a ComfyUI-compatible post-CFG function (`set_model_sampler_post_cfg_function`). */
data class PostCfgPatchContext(
    val x: Tensor,
    val sigma: Float,
    val stepIndex: Int,
    val totalSteps: Int,
    val denoised: Tensor,
    val condDenoised: Tensor,
    val uncondDenoised: Tensor?,
    val cfgScale: Float,
    val device: Device,
    val model: DiffusionModel,
)

/** Post-processes the denoised prediction after CFG. Returns updated denoised x0. */
typealias PostCfgPatch = (PostCfgPatchContext) -> Tensor

/** Context passed to a post-step latent patch (runs at step end on `nextX` at `sigmaNext`, e.g. ProbFormer refinement). */
data class PostStepPatchContext(
    val latent: Tensor,
    val stepIndex: Int,
    val totalSteps: Int,
    val sigma: Float,
    val sigmaNext: Float,
    val seed: Long,
    val positive: Conditioning,
    val negative: Conditioning?,
    val cfgScale: Float,
    val device: Device,
    val model: DiffusionModel,
    val predictDenoisedFn: (curX: Tensor, sigma: Float, stepIndex: Int, totalSteps: Int) -> Tensor,
)

/** Post-processes the noisy latent `nextX` at the end of a sampling step (at noise level `sigmaNext`). */
typealias PostStepPatch = (PostStepPatchContext) -> Tensor

/**
 * ComfyUI `ModelPatcher` block/layer hook targets (equivalent to `set_model_input_block_patch`,
 * `set_model_middle_block_patch`, `set_model_output_block_patch`, `set_model_attn1_patch`,
 * `set_model_attn2_patch`, `set_model_double_block_patch`, `set_model_single_block_patch`, etc.).
 */
enum class ModelPatchType {
    INPUT_BLOCK,
    MIDDLE_BLOCK,
    OUTPUT_BLOCK,
    DOUBLE_BLOCK,
    SINGLE_BLOCK,
    ATTN1,
    ATTN2,
    ATTN1_OUTPUT,
    BLOCK_BOUNDARY,
}

data class BlockPatchContext(
    val patchType: ModelPatchType,
    val blockIndex: Int,
    val totalBlocks: Int,
    val layerName: String,
    val hidden: Tensor,
    val sigma: Float,
    val isNegative: Boolean,
    val tokenStart: Long = 0L,
    val tokenEnd: Long = -1L,
    val patchSize: Int = 1,
    val transformerOptions: Map<String, Any?> = emptyMap(),
)

typealias BlockPatch = (BlockPatchContext) -> Tensor

data class BlockPatchEntry(
    val patchType: ModelPatchType,
    val blockIndex: Int? = null, // null = all blocks of this patchType
    val patch: BlockPatch,
)

/**
 * Thread-local carrier for `model_options` / `transformer_options`, chainable [BlockPatchEntry] hooks,
 * and active [ControlNetHint]s during `DiffusionModel.forward(...)` — zero overhead when unused.
 */
object ModelOptionsContext {
    private val activeCount = java.util.concurrent.atomic.AtomicInteger(0)
    private val optionsLocal = ThreadLocal<Map<String, Any?>>()
    private val blockPatchesLocal = ThreadLocal<List<BlockPatchEntry>>()
    private val controlsLocal = ThreadLocal<List<ControlNetHint>>()
    private val sigmaLocal = ThreadLocal<Float>()
    private val isNegLocal = ThreadLocal<Boolean>()

    val hasActivePatches: Boolean get() = activeCount.get() > 0
    val hasActiveControls: Boolean get() = !controlsLocal.get().isNullOrEmpty()
    val currentModelOptions: Map<String, Any?> get() = optionsLocal.get() ?: emptyMap()

    @Suppress("UNCHECKED_CAST")
    val currentTransformerOptions: Map<String, Any?>
        get() = (optionsLocal.get()?.get("transformer_options") as? Map<String, Any?>) ?: emptyMap()

    fun <T> withForwardState(
        modelOptions: Map<String, Any?>,
        blockPatches: List<BlockPatchEntry>,
        controls: List<ControlNetHint>,
        sigma: Float,
        isNegative: Boolean,
        block: () -> T,
    ): T {
        val prevOpts = optionsLocal.get()
        val prevPatches = blockPatchesLocal.get()
        val prevControls = controlsLocal.get()
        val prevSigma = sigmaLocal.get()
        val prevNeg = isNegLocal.get()

        val mergedOpts = if (prevOpts.isNullOrEmpty()) modelOptions
        else if (modelOptions.isEmpty()) prevOpts
        else LinkedHashMap<String, Any?>(prevOpts).apply {
            for ((k, v) in modelOptions) {
                if (k == "transformer_options" && v is Map<*, *> && this[k] is Map<*, *>) {
                    @Suppress("UNCHECKED_CAST")
                    put(k, (this[k] as Map<String, Any?>) + (v as Map<String, Any?>))
                } else {
                    put(k, v)
                }
            }
        }
        val mergedPatches = if (prevPatches.isNullOrEmpty()) blockPatches
        else if (blockPatches.isEmpty()) prevPatches
        else prevPatches + blockPatches
        val mergedControls = if (prevControls.isNullOrEmpty()) controls
        else if (controls.isEmpty()) prevControls
        else prevControls + controls

        val hadActive = !prevPatches.isNullOrEmpty() || !prevControls.isNullOrEmpty()
        val nowActive = mergedPatches.isNotEmpty() || mergedControls.isNotEmpty()
        if (!hadActive && nowActive) activeCount.incrementAndGet()
        else if (hadActive && !nowActive) activeCount.decrementAndGet()

        optionsLocal.set(mergedOpts)
        blockPatchesLocal.set(mergedPatches)
        controlsLocal.set(mergedControls)
        sigmaLocal.set(sigma)
        isNegLocal.set(isNegative)
        return try {
            block()
        } finally {
            optionsLocal.set(prevOpts)
            blockPatchesLocal.set(prevPatches)
            controlsLocal.set(prevControls)
            sigmaLocal.set(prevSigma)
            isNegLocal.set(prevNeg)
            if (!hadActive && nowActive) activeCount.decrementAndGet()
            else if (hadActive && !nowActive) activeCount.incrementAndGet()
        }
    }

    /** Applies all matching [BlockPatchEntry] hooks and [ControlNetHint]s at a block/layer site. */
    fun applyBlockPatches(
        patchType: ModelPatchType,
        blockIndex: Int,
        totalBlocks: Int,
        hidden: Tensor,
        layerName: String = "${patchType.name.lowercase()}.$blockIndex",
        tokenStart: Long = 0L,
        tokenEnd: Long = -1L,
        patchSize: Int = 1,
    ): Tensor {
        if (activeCount.get() == 0) return hidden
        var cur = hidden
        val sigma = sigmaLocal.get() ?: 0f
        val isNeg = isNegLocal.get() ?: false
        val tOpts = currentTransformerOptions
        val patches = blockPatchesLocal.get()
        if (!patches.isNullOrEmpty()) {
            for (entry in patches) {
                if (entry.patchType == patchType && (entry.blockIndex == null || entry.blockIndex == blockIndex)) {
                    cur = entry.patch(
                        BlockPatchContext(
                            patchType = patchType,
                            blockIndex = blockIndex,
                            totalBlocks = totalBlocks,
                            layerName = layerName,
                            hidden = cur,
                            sigma = sigma,
                            isNegative = isNeg,
                            tokenStart = tokenStart,
                            tokenEnd = tokenEnd,
                            patchSize = patchSize,
                            transformerOptions = tOpts,
                        )
                    )
                }
            }
        }
        val controls = controlsLocal.get()
        if (!controls.isNullOrEmpty()) {
            for (hint in controls) {
                val fn = hint.applyFn ?: continue
                val delta = fn(cur, sigma, patchType.name.lowercase(), blockIndex)
                if (delta != null && delta !== cur) {
                    cur = cur + delta * hint.strength.toDouble()
                }
            }
        }
        return cur
    }
}

/**
 * Generic observer invoked at Transformer block boundaries (`completedBlocks = 0..totalBlocks`).
 * Enables training-free extensions (ProbFormer, TeaCache, activation steering, block patches, ControlNet)
 * with zero duplicated model code.
 */
fun interface TransformerBlockHook {
    fun onBoundary(
        completedBlocks: Int,
        totalBlocks: Int,
        hidden: Tensor,
        tokenStart: Long,
        tokenEnd: Long,
        patchSize: Int,
    ): Tensor
}

object TransformerBlockContext {
    private val activeCount = java.util.concurrent.atomic.AtomicInteger(0)
    private val local = ThreadLocal<TransformerBlockHook?>()

    val hasActiveHook: Boolean get() = activeCount.get() > 0 || ModelOptionsContext.hasActivePatches

    fun onBoundary(
        completedBlocks: Int,
        totalBlocks: Int,
        hidden: Tensor,
        tokenStart: Long = 0L,
        tokenEnd: Long = -1L,
        patchSize: Int = 1,
    ): Tensor {
        var cur = hidden
        if (activeCount.get() > 0) {
            val hook = local.get()
            if (hook != null) {
                cur = hook.onBoundary(completedBlocks, totalBlocks, cur, tokenStart, tokenEnd, patchSize)
            }
        }
        if (ModelOptionsContext.hasActivePatches) {
            cur = ModelOptionsContext.applyBlockPatches(
                patchType = ModelPatchType.BLOCK_BOUNDARY,
                blockIndex = completedBlocks,
                totalBlocks = totalBlocks,
                hidden = cur,
                layerName = "block.$completedBlocks",
                tokenStart = tokenStart,
                tokenEnd = tokenEnd,
                patchSize = patchSize,
            )
        }
        return cur
    }

    fun <T> withHook(hook: TransformerBlockHook?, block: () -> T): T {
        val prev = local.get()
        if (prev === hook) return block()
        if (prev == null && hook != null) activeCount.incrementAndGet()
        else if (prev != null && hook == null) activeCount.decrementAndGet()
        local.set(hook)
        return try {
            block()
        } finally {
            local.set(prev)
            if (prev == null && hook != null) activeCount.decrementAndGet()
            else if (prev != null && hook == null) activeCount.incrementAndGet()
        }
    }
}

/** Wraps `DiffusionModel.forward(...)` (equivalent to ComfyUI `set_model_unet_function_wrapper` / `WrappersMP.DIFFUSION_MODEL`). */
typealias ForwardWrapper = (
    x: Tensor,
    sigma: Float,
    cond: Conditioning,
    device: Device,
    isNegative: Boolean,
    next: (Tensor, Float, Conditioning, Device, Boolean) -> Tensor,
) -> Tensor

interface DiffusionModel : CacheableResource {
    val name: String
    val latentFormat: LatentFormat
    val modelSampling: ModelSampling
    val computeDtype: DType
    val cfgRescaleMultiplier: Float get() = 0f
    val cfgPatch: CfgPatch? get() = null
    val postCfgPatches: List<PostCfgPatch> get() = emptyList()
    val postStepPatches: List<PostStepPatch> get() = emptyList()
    val blockPatches: List<BlockPatchEntry> get() = emptyList()
    val modelOptions: Map<String, Any?> get() = emptyMap()
    val weightStore: WeightStore? get() = null
    val isClosed: Boolean get() = weightStore?.isClosed == true
    override val isCacheValid: Boolean get() = !isClosed
    fun releaseWeights() { weightStore?.close() }
    /** Whether [forward] safely supports batching `[pos, neg]` along dim 0 in a single CFG pass. */
    val supportsBatchedCfg: Boolean get() = false

    fun prepareForInference(device: Device)
    fun prepareConditioning(cond: Conditioning, device: Device): Conditioning = cond

    fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor

    /** Extended forward carrying CFG branch identity (`isNegative = true` for the negative/uncond CFG pass). */
    fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor =
        forward(x, sigma, cond, device)

    fun withSampling(newSampling: ModelSampling): DiffusionModel
    fun withAttentionBackend(backend: AttentionBackend): DiffusionModel =
        AttentionBackendDiffusionModel(this, backend)
    fun withCfgRescale(multiplier: Float): DiffusionModel =
        CfgRescaleDiffusionModel(this, multiplier)
    fun withCfgPatch(patch: CfgPatch): DiffusionModel =
        PatchedDiffusionModel(this, customCfgPatch = patch)
    fun withPostCfgPatch(patch: PostCfgPatch): DiffusionModel =
        PatchedDiffusionModel(this, extraPostCfgPatch = patch)
    fun withPostStepPatch(patch: PostStepPatch): DiffusionModel =
        PatchedDiffusionModel(this, extraPostStepPatch = patch)
    fun withForwardWrapper(wrapper: ForwardWrapper): DiffusionModel =
        PatchedDiffusionModel(this, forwardWrapper = wrapper)
    fun withAttentionHook(hook: AttentionHook): DiffusionModel =
        PatchedDiffusionModel(this, attentionHook = hook)
    fun withBlockPatch(
        patchType: ModelPatchType,
        blockIndex: Int? = null,
        patch: BlockPatch,
    ): DiffusionModel = PatchedDiffusionModel(
        this,
        extraBlockPatches = listOf(BlockPatchEntry(patchType, blockIndex, patch)),
    )
    fun withModelOption(key: String, value: Any?): DiffusionModel =
        PatchedDiffusionModel(this, extraModelOptions = mapOf(key to value))
    fun withTransformerOption(key: String, value: Any?): DiffusionModel =
        PatchedDiffusionModel(this, extraModelOptions = mapOf("transformer_options" to mapOf(key to value)))
    fun withWeightPatches(extraAdapters: Map<String, List<LoraAdapter>>, suffix: String = "+patch"): DiffusionModel? =
        weightStore?.withLoraAdapters(extraAdapters, suffix)?.let { withWeightStore(it, suffix) }
    fun withWeightStore(newWeights: WeightStore, suffix: String = "+LoRA"): DiffusionModel? = null

    /** Returns the innermost concrete model beneath any sampling/CFG/wrapper decorators. */
    fun unwrapBaseModel(): DiffusionModel = this
}

/**
 * General composable decorator supporting custom CFG patches, post-CFG patches,
 * forward wrappers (tiling, temporal reference latents, edit KV-cache), and SDPA attention hooks.
 */
class PatchedDiffusionModel(
    val delegate: DiffusionModel,
    private val customCfgPatch: CfgPatch? = null,
    private val extraPostCfgPatch: PostCfgPatch? = null,
    private val extraPostStepPatch: PostStepPatch? = null,
    private val forwardWrapper: ForwardWrapper? = null,
    private val attentionHook: AttentionHook? = null,
    private val extraBlockPatches: List<BlockPatchEntry> = emptyList(),
    private val extraModelOptions: Map<String, Any?> = emptyMap(),
) : DiffusionModel {
    constructor(
        delegate: DiffusionModel,
        customCfgPatch: CfgPatch?,
        extraPostCfgPatch: PostCfgPatch?,
        extraPostStepPatch: PostStepPatch?,
        forwardWrapper: ForwardWrapper?,
        attentionHook: AttentionHook?,
    ) : this(delegate, customCfgPatch, extraPostCfgPatch, extraPostStepPatch, forwardWrapper, attentionHook, emptyList(), emptyMap())

    override val name: String get() = delegate.name
    override val latentFormat: LatentFormat get() = delegate.latentFormat
    override val modelSampling: ModelSampling get() = delegate.modelSampling
    override val computeDtype: DType get() = delegate.computeDtype
    override val cfgRescaleMultiplier: Float get() = delegate.cfgRescaleMultiplier
    override val cfgPatch: CfgPatch? get() = customCfgPatch ?: delegate.cfgPatch
    override val postCfgPatches: List<PostCfgPatch>
        get() = if (extraPostCfgPatch != null) delegate.postCfgPatches + extraPostCfgPatch else delegate.postCfgPatches
    override val postStepPatches: List<PostStepPatch>
        get() = if (extraPostStepPatch != null) delegate.postStepPatches + extraPostStepPatch else delegate.postStepPatches
    override val blockPatches: List<BlockPatchEntry>
        get() = if (extraBlockPatches.isNotEmpty()) delegate.blockPatches + extraBlockPatches else delegate.blockPatches
    override val modelOptions: Map<String, Any?>
        get() = if (extraModelOptions.isEmpty()) delegate.modelOptions
        else LinkedHashMap<String, Any?>(delegate.modelOptions).apply {
            for ((k, v) in extraModelOptions) {
                if (k == "transformer_options" && v is Map<*, *> && this[k] is Map<*, *>) {
                    @Suppress("UNCHECKED_CAST")
                    put(k, (this[k] as Map<String, Any?>) + (v as Map<String, Any?>))
                } else {
                    put(k, v)
                }
            }
        }
    override val weightStore: WeightStore? get() = delegate.weightStore
    override val supportsBatchedCfg: Boolean
        get() = forwardWrapper == null && attentionHook == null && extraBlockPatches.isEmpty() && delegate.supportsBatchedCfg

    override fun prepareForInference(device: Device) = delegate.prepareForInference(device)

    override fun prepareConditioning(cond: Conditioning, device: Device): Conditioning =
        AttentionContext.withAttentionHook(attentionHook) {
            delegate.prepareConditioning(cond, device)
        }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor =
        forward(x, sigma, cond, device, isNegative = false)

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor {
        val condControls = if (ModelOptionsContext.hasActiveControls) emptyList() else cond.flatMap { it.controls }
        val activeOpts = extraModelOptions
        val activeBlocks = extraBlockPatches
        val invokeDelegate = {
            AttentionContext.withAttentionHook(attentionHook) {
                val w = forwardWrapper
                if (w != null) {
                    w(x, sigma, cond, device, isNegative) { nx, ns, nc, nd, nNeg ->
                        delegate.forward(nx, ns, nc, nd, nNeg)
                    }
                } else {
                    delegate.forward(x, sigma, cond, device, isNegative)
                }
            }
        }
        return if (activeOpts.isNotEmpty() || activeBlocks.isNotEmpty() || condControls.isNotEmpty()) {
            ModelOptionsContext.withForwardState(activeOpts, activeBlocks, condControls, sigma, isNegative) {
                invokeDelegate()
            }
        } else {
            invokeDelegate()
        }
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        PatchedDiffusionModel(delegate.withSampling(newSampling), customCfgPatch, extraPostCfgPatch, extraPostStepPatch, forwardWrapper, attentionHook, extraBlockPatches, extraModelOptions)

    override fun withAttentionBackend(backend: AttentionBackend): DiffusionModel =
        PatchedDiffusionModel(delegate.withAttentionBackend(backend), customCfgPatch, extraPostCfgPatch, extraPostStepPatch, forwardWrapper, attentionHook, extraBlockPatches, extraModelOptions)

    override fun withCfgRescale(multiplier: Float): DiffusionModel =
        PatchedDiffusionModel(delegate.withCfgRescale(multiplier), customCfgPatch, extraPostCfgPatch, extraPostStepPatch, forwardWrapper, attentionHook, extraBlockPatches, extraModelOptions)

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel? =
        delegate.withWeightStore(newWeights, suffix)?.let {
            PatchedDiffusionModel(it, customCfgPatch, extraPostCfgPatch, extraPostStepPatch, forwardWrapper, attentionHook, extraBlockPatches, extraModelOptions)
        }

    override fun unwrapBaseModel(): DiffusionModel = delegate.unwrapBaseModel()
}

class CfgRescaleDiffusionModel(
    private val delegate: DiffusionModel,
    override val cfgRescaleMultiplier: Float,
) : DiffusionModel {
    override val name: String get() = delegate.name
    override val latentFormat: LatentFormat get() = delegate.latentFormat
    override val modelSampling: ModelSampling get() = delegate.modelSampling
    override val computeDtype: DType get() = delegate.computeDtype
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
        delegate.forward(x, sigma, cond, device, isNegative = false)
    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor =
        delegate.forward(x, sigma, cond, device, isNegative)
    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        CfgRescaleDiffusionModel(delegate.withSampling(newSampling), cfgRescaleMultiplier)
    override fun withAttentionBackend(backend: AttentionBackend): DiffusionModel =
        CfgRescaleDiffusionModel(delegate.withAttentionBackend(backend), cfgRescaleMultiplier)
    override fun withCfgRescale(multiplier: Float): DiffusionModel =
        CfgRescaleDiffusionModel(delegate, multiplier)
    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel? =
        delegate.withWeightStore(newWeights, suffix)?.let { CfgRescaleDiffusionModel(it, cfgRescaleMultiplier) }
    override fun unwrapBaseModel(): DiffusionModel = delegate.unwrapBaseModel()
}

/**
 * Wraps any [DiffusionModel] so every forward / conditioning call executes with the selected
 * [AttentionBackend] (e.g. Comfy Kitchen native INT8 attention via `ModelAttentionBackend`).
 */
class AttentionBackendDiffusionModel(
    private val delegate: DiffusionModel,
    val attentionBackend: AttentionBackend,
) : DiffusionModel {
    override val name: String get() = delegate.name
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
        AttentionContext.withBackend(attentionBackend) {
            delegate.prepareConditioning(cond, device)
        }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor =
        forward(x, sigma, cond, device, isNegative = false)

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device, isNegative: Boolean): Tensor =
        AttentionContext.withBackend(attentionBackend) {
            delegate.forward(x, sigma, cond, device, isNegative)
        }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        AttentionBackendDiffusionModel(delegate.withSampling(newSampling), attentionBackend)

    override fun withAttentionBackend(backend: AttentionBackend): DiffusionModel =
        AttentionBackendDiffusionModel(delegate, backend)

    override fun withCfgRescale(multiplier: Float): DiffusionModel =
        AttentionBackendDiffusionModel(delegate.withCfgRescale(multiplier), attentionBackend)

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel? =
        delegate.withWeightStore(newWeights, suffix)?.let { AttentionBackendDiffusionModel(it, attentionBackend) }

    override fun unwrapBaseModel(): DiffusionModel = delegate.unwrapBaseModel()
}
