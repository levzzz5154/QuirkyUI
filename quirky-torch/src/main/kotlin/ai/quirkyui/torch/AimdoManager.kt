package ai.quirkyui.torch

import org.slf4j.LoggerFactory

/**
 * Direct Kotlin binding to ComfyUI's native `comfy-aimdo` (`aimdo.so`) VRAM manager,
 * including real VBAR virtual VRAM page staging (`vbar_allocate` / `vbar_fault` / `vbar_unpin`)
 * and automatic GPU residency / streaming coordination for consumer VRAM budgets (12 GB RTX 4070 SUPER).
 */
object AimdoManager {
    private val logger = LoggerFactory.getLogger(AimdoManager::class.java)

    @Volatile
    var available: Boolean = false
        private set

    @Volatile
    private var devCtx: Long = 0L

    @Synchronized
    fun init(deviceId: Int = 0, simpleVramHeadroomBytes: Long = 512L * 1024 * 1024): Boolean {
        if (available && devCtx != 0L) return true
        if (!TorchRuntime.cudaAvailable) return false

        val aimdoSo = NativeLibraryLoader.findAimdoLib()
        if (aimdoSo == null) {
            logger.info("comfy-aimdo (aimdo.so) not found; falling back to direct LibTorch CUDA offloading")
            return false
        }

        if (!NativeAimdo.loadLibrary(aimdoSo.absolutePath)) {
            logger.warn("Failed to dlopen {}; falling back to direct LibTorch CUDA offloading", aimdoSo.absolutePath)
            return false
        }

        if (!NativeAimdo.initDevice(deviceId, 0L, simpleVramHeadroomBytes)) {
            logger.warn("comfy-aimdo initDevice({}) failed; falling back to direct LibTorch CUDA offloading", deviceId)
            return false
        }

        devCtx = NativeAimdo.getDevCtx(deviceId)
        available = devCtx != 0L
        if (available) {
            logger.info("Initialized comfy-aimdo native VRAM manager from {} (device={})", aimdoSo.absolutePath, deviceId)
        }
        return available
    }

    fun totalVramUsageBytes(): Long = if (available && devCtx != 0L) NativeAimdo.getTotalVramUsage(devCtx) else 0L

    fun setSimpleVramHeadroom(headroomBytes: Long) {
        if (available && headroomBytes >= 0L) {
            runCatching { NativeAimdo.setSimpleVramHeadroom(headroomBytes) }
        }
    }

    fun vbarsAnalyzeBytes(): Long = if (available && devCtx != 0L) NativeAimdo.vbarsAnalyze(devCtx) else 0L

    fun allocateVbar(sizeBytes: Long, deviceId: Int = 0): ModelVbar? {
        if (!available || devCtx == 0L) return null
        val aligned = ((sizeBytes + (32L * 1024 * 1024 - 1)) / (32L * 1024 * 1024)) * (32L * 1024 * 1024)
        val ptr = NativeAimdo.vbarAllocate(devCtx, aligned.coerceAtLeast(32L * 1024 * 1024), deviceId)
        if (ptr == 0L) return null
        return ModelVbar(devCtx, ptr, aligned, deviceId)
    }

    @Synchronized
    fun shutdown() {
        if (available) {
            NativeAimdo.deinit()
            devCtx = 0L
            available = false
        }
    }
}

/**
 * Wraps a real `comfy-aimdo` VBAR (Virtual Base Address Range) allocation on GPU.
 * Supports sub-allocating 512-byte aligned slots and zero-copy staging CPU weight tensors
 * into VBAR pages via `vbar_fault` + `cudaMemcpy` + `at::from_blob` with automatic `vbar_unpin`.
 */
class ModelVbar internal constructor(
    private val devCtx: Long,
    private var ptr: Long,
    val maxSizeBytes: Long,
    val deviceId: Int,
) : AutoCloseable {
    val baseAddress: Long = NativeAimdo.vbarGetBaseAddr(devCtx, ptr)
    private var bumpOffset: Long = 0L

    @Synchronized
    fun reserveSlot(numBytes: Long): Long? {
        val aligned = (bumpOffset + 511L) and 511L.inv()
        if (aligned + numBytes > maxSizeBytes) return null
        bumpOffset = aligned + numBytes
        return aligned
    }

    @Synchronized
    fun resetBumpOffset() {
        bumpOffset = 0L
    }

    /**
     * Stages [cpuTensor] into this VBAR at [offset] and returns a CUDA [Tensor] backed directly
     * by the VBAR address. Closing the returned [Tensor] automatically calls `vbar_unpin`.
     * Returns null if VBAR fault reports OOM (caller can fall back to standard CUDA copy).
     */
    fun stageTensor(cpuTensor: Tensor, offset: Long, autoTrack: Boolean = true): Tensor? {
        if (ptr == 0L) return null
        val handle = NativeAimdo.vbarStageTensor(devCtx, ptr, baseAddress, offset, deviceId, cpuTensor.handle)
        if (handle == 0L) return null
        return Tensor(handle, autoTrack = autoTrack)
    }

    fun prioritize() {
        if (ptr != 0L) NativeAimdo.vbarPrioritize(devCtx, ptr)
    }

    fun deprioritize() {
        if (ptr != 0L) NativeAimdo.vbarDeprioritize(devCtx, ptr)
    }

    fun loadedSizeBytes(): Long = if (ptr != 0L) NativeAimdo.vbarLoadedSize(devCtx, ptr) else 0L

    fun freeMemory(sizeBytes: Long): Long = if (ptr != 0L) NativeAimdo.vbarFreeMemory(devCtx, ptr, sizeBytes) else 0L

    override fun close() {
        val p = ptr
        ptr = 0L
        if (p != 0L) {
            NativeAimdo.vbarFree(devCtx, p)
        }
    }
}

/**
 * Coordinates GPU residency for multiple heavy diffusion components (Text Encoders, UNet/DiT, VAE)
 * on consumer VRAM budgets (e.g., 12 GB RTX 4070 SUPER).
 */
interface OffloadableModel {
    val modelName: String
    val estimatedVramBytes: Long
    val currentDevice: Device
    fun moveTo(device: Device)
}

object VramCoordinator {
    private val logger = LoggerFactory.getLogger(VramCoordinator::class.java)
    private val loadedOnGpu = LinkedHashSet<OffloadableModel>()

    @Volatile
    var defaultReserveBytes: Long = 4_200_000_000L

    /**
     * Ensures [model] fits on [targetDevice] with realistic activation headroom ([reserveBytes], default [defaultReserveBytes]).
     * If [model] itself is larger than available GPU budget even after evicting other models,
     * returns `false` so callers can switch seamlessly into **aimdo VBAR per-layer streaming mode**!
     */
    @Synchronized
    fun ensureOnDevice(
        model: OffloadableModel,
        targetDevice: Device = Device.default(),
        reserveBytes: Long = defaultReserveBytes,
    ): Boolean {
        if (!targetDevice.isCuda) {
            model.moveTo(targetDevice)
            return true
        }
        AimdoManager.init(targetDevice.index)

        if (model.currentDevice == targetDevice) {
            loadedOnGpu.remove(model)
            loadedOnGpu.add(model)
            // Still verify we have enough free VRAM (including reusable LibTorch allocator cache) for activations
            val memNow = TorchRuntime.cudaMemoryInfo(targetDevice.index)
            if (memNow.effectiveFreeBytes < reserveBytes) {
                // Flush unused cached allocator blocks (e.g. from previous VAEDecode) before evicting resident models!
                TorchRuntime.emptyCache()
                val memFlushed = TorchRuntime.cudaMemoryInfo(targetDevice.index)
                if (memFlushed.effectiveFreeBytes < reserveBytes) {
                    evictOthers(except = model, targetDevice = targetDevice, neededFreeBytes = reserveBytes)
                }
            }
            return true
        }

        val needed = model.estimatedVramBytes + reserveBytes
        val mem0 = TorchRuntime.cudaMemoryInfo(targetDevice.index)
        if (mem0.effectiveFreeBytes < needed) {
            TorchRuntime.emptyCache()
            val memFlushed = TorchRuntime.cudaMemoryInfo(targetDevice.index)
            if (memFlushed.effectiveFreeBytes < needed && loadedOnGpu.isNotEmpty()) {
                evictOthers(except = model, targetDevice = targetDevice, neededFreeBytes = needed)
            }
        }

        val memAfter = TorchRuntime.cudaMemoryInfo(targetDevice.index)
        if (model.estimatedVramBytes > (memAfter.totalBytes - 2_800_000_000L) || memAfter.effectiveFreeBytes < model.estimatedVramBytes + 1_800_000_000L) {
            logger.info(
                "{} ({} MB) exceeds full-resident VRAM budget (free={} MB / total={} MB) -> using aimdo VBAR streaming offload",
                model.modelName,
                model.estimatedVramBytes / (1024 * 1024),
                memAfter.effectiveFreeBytes / (1024 * 1024),
                memAfter.totalBytes / (1024 * 1024),
            )
            return false
        }

        logger.info("Loading {} ({} MB) onto {}...", model.modelName, model.estimatedVramBytes / (1024 * 1024), targetDevice)
        model.moveTo(targetDevice)
        loadedOnGpu.remove(model)
        loadedOnGpu.add(model)
        return true
    }

    @Synchronized
    fun evictOthers(except: OffloadableModel?, targetDevice: Device, neededFreeBytes: Long) {
        var evictedAny = false
        val iterator = loadedOnGpu.iterator()
        while (iterator.hasNext()) {
            val victim = iterator.next()
            if (victim === except) continue
            logger.info(
                "Offloading {} ({} MB) from GPU to CPU to free VRAM headroom",
                victim.modelName,
                victim.estimatedVramBytes / (1024 * 1024),
            )
            victim.moveTo(Device.CPU)
            iterator.remove()
            evictedAny = true
            TorchRuntime.emptyCache()
            val updated = TorchRuntime.cudaMemoryInfo(targetDevice.index)
            if (updated.effectiveFreeBytes >= neededFreeBytes) break
        }
        if (evictedAny) {
            TorchRuntime.trimCpuMemory()
        }
    }

    @Synchronized
    fun unregister(model: OffloadableModel) {
        loadedOnGpu.remove(model)
    }

    @Synchronized
    fun offloadAll() {
        for (m in loadedOnGpu.toList()) {
            m.moveTo(Device.CPU)
        }
        loadedOnGpu.clear()
        TorchRuntime.emptyCache()
        TorchRuntime.trimCpuMemory()
    }
}
