package ai.quirkyui.torch

import kotlinx.serialization.json.*
import java.io.File
import java.io.RandomAccessFile
import java.lang.ref.Cleaner
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicLong

data class MmapTensorSlice(
    val byteOffset: Long,
    val byteLength: Long,
    val shape: LongArray,
    val srcDtype: DType,
    val targetDtype: DType?,
)

/**
 * Ref-counted handle to a read-only POSIX `mmap` of a `.safetensors` file.
 * Allows [WeightStore] to drop GPU weight tensors on offload and instantly re-slice zero-copy
 * file-backed CPU tensors (0 bytes anonymous RAM, 0 bytes GPU->CPU copy!).
 */
class RetainedMmapFile internal constructor(handle: Long) : AutoCloseable {
    private class NativeState(handle: Long) : Runnable {
        val ptr = AtomicLong(handle)
        override fun run() {
            val h = ptr.getAndSet(0L)
            if (h != 0L) {
                NativeTorch.mmapClose(h)
            }
        }
    }

    private val state = NativeState(handle)
    private val cleanable = cleaner.register(this, state)

    val isClosed: Boolean get() = state.ptr.get() == 0L

    fun retain(): RetainedMmapFile {
        val h = state.ptr.get()
        require(h != 0L) { "RetainedMmapFile has already been closed" }
        return RetainedMmapFile(NativeTorch.mmapRetain(h))
    }

    fun loadSlice(
        slice: MmapTensorSlice,
        device: Device = Device.CPU,
        dtype: DType? = slice.targetDtype,
        autoTrack: Boolean = false,
    ): Tensor {
        val h = state.ptr.get()
        require(h != 0L) { "RetainedMmapFile has already been closed" }
        val th = NativeTorch.tensorFromMmapSlice(
            mmapHandle = h,
            byteOffset = slice.byteOffset,
            byteLength = slice.byteLength,
            shape = slice.shape,
            dtype = slice.srcDtype.code,
            targetDtype = dtype?.code ?: -1,
            targetDevType = device.type,
            targetDevIdx = device.index,
            copyZeroCopyCpu = false,
        )
        return Tensor(th, autoTrack = autoTrack)
    }

    override fun close() {
        cleanable.clean()
    }

    companion object {
        private val cleaner: Cleaner = Cleaner.create()
    }
}

data class SafetensorEntry(
    val name: String,
    val dtype: DType,
    val shape: LongArray,
    val dataStart: Long,
    val dataEnd: Long,
) {
    val byteLength: Long get() = dataEnd - dataStart
}

/**
 * High-speed memory-mapped Safetensors reader backed by native POSIX `mmap` + LibTorch `from_blob`.
 * Zero JVM heap copies when loading multi-gigabyte SDXL/Anima checkpoints!
 */
class SafetensorsFile(val file: File) : AutoCloseable {
    val metadata: Map<String, String>
    val entries: Map<String, SafetensorEntry>
    val dataBaseOffset: Long

    private var mmapHandle: Long = 0L

    init {
        require(file.isFile) { "Safetensors file not found: ${file.absolutePath}" }
        RandomAccessFile(file, "r").use { raf ->
            val lenBytes = ByteArray(8)
            raf.readFully(lenBytes)
            val headerLen = ByteBuffer.wrap(lenBytes).order(ByteOrder.LITTLE_ENDIAN).long
            require(headerLen in 2..200_000_000L) { "Invalid safetensors header length: $headerLen" }
            val headerBytes = ByteArray(headerLen.toInt())
            raf.readFully(headerBytes)
            dataBaseOffset = 8L + headerLen

            val json = Json.parseToJsonElement(String(headerBytes, Charsets.UTF_8)).jsonObject
            val meta = mutableMapOf<String, String>()
            val map = LinkedHashMap<String, SafetensorEntry>(json.size)

            for ((key, value) in json) {
                if (key == "__metadata__") {
                    if (value is JsonObject) {
                        for ((mk, mv) in value) {
                            meta[mk] = (mv as? JsonPrimitive)?.content ?: mv.toString()
                        }
                    }
                    continue
                }
                val obj = value.jsonObject
                val dtypeStr = obj["dtype"]!!.jsonPrimitive.content
                val shapeArr = obj["shape"]!!.jsonArray.map { it.jsonPrimitive.long }.toLongArray()
                val offsets = obj["data_offsets"]!!.jsonArray
                val start = offsets[0].jsonPrimitive.long
                val end = offsets[1].jsonPrimitive.long
                map[key] = SafetensorEntry(
                    name = key,
                    dtype = DType.fromSafetensors(dtypeStr),
                    shape = shapeArr,
                    dataStart = start,
                    dataEnd = end,
                )
            }
            metadata = meta
            entries = map
        }
        mmapHandle = NativeTorch.mmapOpen(file.absolutePath)
    }

    val keys: Set<String> get() = entries.keys

    fun contains(key: String): Boolean = key in entries

    fun loadTensor(
        key: String,
        device: Device = Device.CPU,
        dtype: DType? = null,
        copyIfCpu: Boolean = false,
        autoTrack: Boolean = false,
    ): Tensor {
        val e = entries[key] ?: throw NoSuchElementException("Tensor '$key' not found in ${file.name}")
        val h = NativeTorch.tensorFromMmapSlice(
            mmapHandle = mmapHandle,
            byteOffset = dataBaseOffset + e.dataStart,
            byteLength = e.byteLength,
            shape = e.shape,
            dtype = e.dtype.code,
            targetDtype = dtype?.code ?: -1,
            targetDevType = device.type,
            targetDevIdx = device.index,
            copyZeroCopyCpu = copyIfCpu,
        )
        return Tensor(h, autoTrack = autoTrack)
    }

    fun loadAll(
        prefix: String = "",
        stripPrefix: Boolean = false,
        device: Device = Device.CPU,
        dtype: DType? = null,
    ): MutableMap<String, Tensor> {
        val result = LinkedHashMap<String, Tensor>()
        for (key in entries.keys) {
            if (prefix.isEmpty() || key.startsWith(prefix)) {
                val outKey = if (stripPrefix && prefix.isNotEmpty()) key.removePrefix(prefix) else key
                result[outKey] = loadTensor(key, device = device, dtype = dtype, autoTrack = false)
            }
        }
        return result
    }

    /** Returns a ref-counted copy of the native mmap handle (caller must release via [NativeTorch.mmapClose]). */
    fun retainMmapHandle(): Long {
        val h = mmapHandle
        require(h != 0L) { "SafetensorsFile '${file.name}' has already been closed" }
        return NativeTorch.mmapRetain(h)
    }

    /** Returns an RAII [RetainedMmapFile] sharing this file's read-only POSIX mmap. */
    fun retainMmap(): RetainedMmapFile = RetainedMmapFile(retainMmapHandle())

    override fun close() {
        val h = mmapHandle
        mmapHandle = 0L
        if (h != 0L) {
            NativeTorch.mmapClose(h)
        }
    }

    companion object {
        /** Fast metadata/header-only inspection without mapping the file into memory. */
        fun inspectKeys(file: File): Pair<Map<String, String>, Map<String, SafetensorEntry>> {
            RandomAccessFile(file, "r").use { raf ->
                val lenBytes = ByteArray(8)
                raf.readFully(lenBytes)
                val headerLen = ByteBuffer.wrap(lenBytes).order(ByteOrder.LITTLE_ENDIAN).long
                val headerBytes = ByteArray(headerLen.toInt())
                raf.readFully(headerBytes)
                val json = Json.parseToJsonElement(String(headerBytes, Charsets.UTF_8)).jsonObject
                val meta = mutableMapOf<String, String>()
                val map = LinkedHashMap<String, SafetensorEntry>(json.size)
                for ((key, value) in json) {
                    if (key == "__metadata__") {
                        if (value is JsonObject) {
                            for ((mk, mv) in value) {
                                meta[mk] = (mv as? JsonPrimitive)?.content ?: mv.toString()
                            }
                        }
                        continue
                    }
                    val obj = value.jsonObject
                    val dtypeStr = obj["dtype"]!!.jsonPrimitive.content
                    val shapeArr = obj["shape"]!!.jsonArray.map { it.jsonPrimitive.long }.toLongArray()
                    val offsets = obj["data_offsets"]!!.jsonArray
                    map[key] = SafetensorEntry(
                        name = key,
                        dtype = DType.fromSafetensors(dtypeStr),
                        shape = shapeArr,
                        dataStart = offsets[0].jsonPrimitive.long,
                        dataEnd = offsets[1].jsonPrimitive.long,
                    )
                }
                return meta to map
            }
        }
    }
}
