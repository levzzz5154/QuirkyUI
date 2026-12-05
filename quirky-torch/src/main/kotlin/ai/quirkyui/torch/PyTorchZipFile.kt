package ai.quirkyui.torch

import java.io.ByteArrayInputStream
import java.io.DataInputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipFile

/**
 * Safe, zero-Python reader for PyTorch zip-format checkpoints (`.pth` / `.pt`),
 * commonly used by ESRGAN / Real-ESRGAN / Spandrel upscalers and legacy checkpoints.
 *
 * Parses the restricted Pickle v2–v5 opcodes emitted by `torch.save()` without
 * executing arbitrary code, and loads tensor payloads directly from `data/<key>`.
 */
class PyTorchZipFile(val file: File) : AutoCloseable {

    data class StorageRef(
        val storageType: String,
        val key: String,
        val location: String,
        val size: Long,
        val dtype: DType,
    )

    data class TensorEntry(
        val name: String,
        val storage: StorageRef,
        val storageOffset: Long,
        val shape: LongArray,
        val strides: LongArray,
    ) {
        val dtype: DType get() = storage.dtype
        val numel: Long get() = if (shape.isEmpty()) 1L else shape.fold(1L) { a, b -> a * b }
    }

    private val zip = ZipFile(file)
    private val dataPrefix: String
    val entries: Map<String, TensorEntry>

    init {
        val pklEntry = zip.entries().asSequence().firstOrNull {
            !it.isDirectory && (it.name == "data.pkl" || it.name.endsWith("/data.pkl"))
        } ?: error("Not a PyTorch zip archive (missing data.pkl): ${file.name}")

        dataPrefix = pklEntry.name.removeSuffix("data.pkl") + "data/"
        val pklBytes = zip.getInputStream(pklEntry).use { it.readBytes() }
        val rootObj = SafePickleParser(pklBytes).parse()
        val flat = LinkedHashMap<String, TensorEntry>()
        extractStateDict(rootObj, flat)
        entries = flat
    }

    fun keys(): Set<String> = entries.keys
    operator fun contains(name: String): Boolean = name in entries

    fun loadTensor(name: String, device: Device = Device.CPU, targetDType: DType? = null): Tensor {
        val entry = entries[name] ?: error("Tensor '$name' not found in ${file.name}")
        val zipEntry = zip.getEntry(dataPrefix + entry.storage.key)
            ?: zip.entries().asSequence().firstOrNull { it.name.endsWith("/data/${entry.storage.key}") }
            ?: error("Missing storage '${entry.storage.key}' for tensor '$name' in ${file.name}")

        val rawStorage = zip.getInputStream(zipEntry).use { it.readBytes() }
        val elemBytes = entry.dtype.byteSize
        val byteOffset = (entry.storageOffset * elemBytes).toInt()
        val numel = entry.numel.toInt()
        val byteLen = numel * elemBytes

        // Check if contiguous in row-major order
        val isContiguous = isRowMajorContiguous(entry.shape, entry.strides)
        val rawSlice = if (isContiguous && byteOffset >= 0 && byteOffset + byteLen <= rawStorage.size) {
            if (byteOffset == 0 && byteLen == rawStorage.size) rawStorage
            else rawStorage.copyOfRange(byteOffset, byteOffset + byteLen)
        } else {
            // Re-pack strided view into contiguous row-major buffer
            repackStrided(rawStorage, entry.storageOffset, entry.shape, entry.strides, elemBytes)
        }

        val floats = rawBytesToFloatArray(rawSlice, entry.dtype, numel)
        val cpuTensor = Tensor.fromFloatArray(floats, *entry.shape)
        val target = targetDType ?: entry.dtype
        return if (device == Device.CPU && target == DType.FLOAT32) {
            cpuTensor
        } else {
            val moved = cpuTensor.to(device = device, dtype = target)
            cpuTensor.close()
            moved
        }
    }

    fun loadAll(device: Device = Device.CPU, targetDType: DType? = null): Map<String, Tensor> {
        val out = LinkedHashMap<String, Tensor>(entries.size)
        for (k in entries.keys) {
            out[k] = loadTensor(k, device, targetDType)
        }
        return out
    }

    override fun close() {
        zip.close()
    }

    companion object {
        fun isPyTorchZip(file: File): Boolean {
            if (!file.isFile || file.length() < 4) return false
            val magic = ByteArray(4)
            file.inputStream().use { if (it.read(magic) < 4) return false }
            return magic[0] == 'P'.code.toByte() && magic[1] == 'K'.code.toByte() &&
                magic[2] == 3.toByte() && magic[3] == 4.toByte()
        }

        private fun rawBytesToFloatArray(bytes: ByteArray, dtype: DType, numel: Int): FloatArray {
            val out = FloatArray(numel)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            when (dtype) {
                DType.FLOAT32 -> for (i in 0 until numel) out[i] = bb.getFloat(i * 4)
                DType.BFLOAT16 -> for (i in 0 until numel) {
                    val bits = (bb.getShort(i * 2).toInt() and 0xFFFF) shl 16
                    out[i] = java.lang.Float.intBitsToFloat(bits)
                }
                DType.FLOAT16 -> for (i in 0 until numel) {
                    out[i] = halfToFloat(bb.getShort(i * 2).toInt() and 0xFFFF)
                }
                DType.INT64 -> for (i in 0 until numel) out[i] = bb.getLong(i * 8).toFloat()
                DType.INT32 -> for (i in 0 until numel) out[i] = bb.getInt(i * 4).toFloat()
                DType.UINT8 -> for (i in 0 until numel) out[i] = (bytes[i].toInt() and 0xFF).toFloat()
                else -> for (i in 0 until numel) out[i] = bb.getFloat(i * 4)
            }
            return out
        }

        private fun halfToFloat(h: Int): Float {
            val s = (h ushr 15) and 1
            val e = (h ushr 10) and 0x1F
            val m = h and 0x3FF
            return when {
                e == 0 -> {
                    if (m == 0) if (s == 1) -0f else 0f
                    else {
                        var mant = m
                        var exp = -14
                        while ((mant and 0x400) == 0) { mant = mant shl 1; exp-- }
                        mant = mant and 0x3FF
                        java.lang.Float.intBitsToFloat((s shl 31) or ((exp + 127) shl 23) or (mant shl 13))
                    }
                }
                e == 31 -> java.lang.Float.intBitsToFloat((s shl 31) or (0xFF shl 23) or (m shl 13))
                else -> java.lang.Float.intBitsToFloat((s shl 31) or ((e - 15 + 127) shl 23) or (m shl 13))
            }
        }

        private fun isRowMajorContiguous(shape: LongArray, strides: LongArray): Boolean {
            if (shape.size != strides.size) return true
            var expected = 1L
            for (i in shape.indices.reversed()) {
                if (shape[i] > 1L && strides[i] != expected) return false
                expected *= shape[i].coerceAtLeast(1L)
            }
            return true
        }

        private fun repackStrided(
            src: ByteArray,
            baseOffset: Long,
            shape: LongArray,
            strides: LongArray,
            elemBytes: Int,
        ): ByteArray {
            val total = shape.fold(1L) { a, b -> a * b }.toInt()
            val dst = ByteArray(total * elemBytes)
            val coords = LongArray(shape.size)
            var dstIdx = 0
            while (dstIdx < total) {
                var elemOff = baseOffset
                for (d in shape.indices) elemOff += coords[d] * strides[d]
                val srcByte = (elemOff * elemBytes).toInt()
                if (srcByte >= 0 && srcByte + elemBytes <= src.size) {
                    System.arraycopy(src, srcByte, dst, dstIdx * elemBytes, elemBytes)
                }
                dstIdx++
                for (d in shape.indices.reversed()) {
                    coords[d]++
                    if (coords[d] < shape[d]) break
                    coords[d] = 0L
                }
            }
            return dst
        }

        @Suppress("UNCHECKED_CAST")
        private fun extractStateDict(root: Any?, out: MutableMap<String, TensorEntry>) {
            val map = root as? Map<*, *> ?: return
            // Unwrap common checkpoint envelopes (Real-ESRGAN / BasicSR / Spandrel)
            for (key in listOf("params_ema", "params", "state_dict", "model", "net_g", "model_state_dict")) {
                val sub = map[key] as? Map<*, *>
                if (sub != null && sub.values.any { it is TensorEntry }) {
                    extractStateDict(sub, out)
                    return
                }
            }
            for ((k, v) in map) {
                if (k is String && v is TensorEntry) {
                    out[k] = v.copy(name = k)
                }
            }
        }
    }

    /**
     * Minimal, safe Pickle v2–v5 bytecode VM for `torch.save` state dicts.
     */
    private class SafePickleParser(private val data: ByteArray) {
        private val dis = DataInputStream(ByteArrayInputStream(data))
        private var pos = 0
        private val stack = ArrayList<Any?>(256)
        private val marks = ArrayList<Int>(32)
        private val memo = HashMap<Int, Any?>(512)

        private data class GlobalRef(val module: String, val name: String)

        private fun readU8(): Int {
            pos++
            return dis.readUnsignedByte()
        }

        private fun readI32LE(): Int {
            val b = readBytes(4)
            return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).int
        }

        private fun readU16LE(): Int {
            val b = readBytes(2)
            return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).short.toInt() and 0xFFFF
        }

        private fun readU32LE(): Long {
            val b = readBytes(4)
            return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFFFFFFL
        }

        private fun readI64LE(): Long {
            val b = readBytes(8)
            return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).long
        }

        private fun readF64BE(): Double {
            val b = readBytes(8)
            return ByteBuffer.wrap(b).order(ByteOrder.BIG_ENDIAN).double
        }

        private fun readBytes(n: Int): ByteArray {
            val out = ByteArray(n)
            dis.readFully(out)
            pos += n
            return out
        }

        private fun readLine(): String {
            val sb = StringBuilder()
            while (pos < data.size) {
                val c = readU8()
                if (c == '\n'.code) break
                if (c != '\r'.code) sb.append(c.toChar())
            }
            return sb.toString()
        }

        private fun popMark(): List<Any?> {
            val mark = marks.removeAt(marks.lastIndex)
            val slice = ArrayList<Any?>(stack.size - mark)
            for (i in mark until stack.size) slice.add(stack[i])
            while (stack.size > mark) stack.removeAt(stack.lastIndex)
            return slice
        }

        fun parse(): Any? {
            while (pos < data.size) {
                when (val op = readU8()) {
                    0x80 -> readU8() // PROTO
                    0x95 -> readI64LE() // FRAME
                    '.'.code -> return stack.lastOrNull() // STOP
                    '('.code -> marks.add(stack.size) // MARK
                    ')'.code -> stack.add(emptyList<Any?>()) // EMPTY_TUPLE
                    ']'.code -> stack.add(ArrayList<Any?>()) // EMPTY_LIST
                    '}'.code -> stack.add(LinkedHashMap<Any?, Any?>()) // EMPTY_DICT
                    'N'.code -> stack.add(null) // NONE
                    0x88 -> stack.add(true) // NEWTRUE
                    0x89 -> stack.add(false) // NEWFALSE
                    'K'.code -> stack.add(readU8().toLong()) // BININT1
                    'M'.code -> stack.add(readU16LE().toLong()) // BININT2
                    'J'.code -> stack.add(readI32LE().toLong()) // BININT
                    0x8A -> { // LONG1
                        val n = readU8()
                        val bytes = readBytes(n)
                        var v = 0L
                        for (i in n - 1 downTo 0) {
                            v = (v shl 8) or (bytes[i].toLong() and 0xFFL)
                        }
                        if (n > 0 && (bytes[n - 1].toInt() and 0x80) != 0) {
                            v -= (1L shl (n * 8))
                        }
                        stack.add(v)
                    }
                    'G'.code -> stack.add(readF64BE()) // BINFLOAT
                    'I'.code -> { // INT (text)
                        val line = readLine()
                        stack.add(when (line) { "00" -> false; "01" -> true; else -> line.toLongOrNull() ?: 0L })
                    }
                    'L'.code -> stack.add(readLine().removeSuffix("L").toLongOrNull() ?: 0L) // LONG
                    'F'.code -> stack.add(readLine().toDoubleOrNull() ?: 0.0) // FLOAT
                    'U'.code -> stack.add(String(readBytes(readU8()), Charsets.UTF_8)) // SHORT_BINSTRING
                    'T'.code -> stack.add(String(readBytes(readI32LE()), Charsets.UTF_8)) // BINSTRING
                    0x8C -> stack.add(String(readBytes(readU8()), Charsets.UTF_8)) // SHORT_BINUNICODE
                    'X'.code -> stack.add(String(readBytes(readU32LE().toInt()), Charsets.UTF_8)) // BINUNICODE
                    'C'.code -> stack.add(readBytes(readU8())) // SHORT_BINBYTES
                    'B'.code -> stack.add(readBytes(readU32LE().toInt())) // BINBYTES
                    't'.code -> stack.add(popMark()) // TUPLE
                    0x85 -> stack.add(listOf(stack.removeAt(stack.lastIndex))) // TUPLE1
                    0x86 -> { // TUPLE2
                        val b = stack.removeAt(stack.lastIndex)
                        val a = stack.removeAt(stack.lastIndex)
                        stack.add(listOf(a, b))
                    }
                    0x87 -> { // TUPLE3
                        val c = stack.removeAt(stack.lastIndex)
                        val b = stack.removeAt(stack.lastIndex)
                        val a = stack.removeAt(stack.lastIndex)
                        stack.add(listOf(a, b, c))
                    }
                    'l'.code -> stack.add(ArrayList(popMark())) // LIST
                    'd'.code -> { // DICT
                        val items = popMark()
                        val map = LinkedHashMap<Any?, Any?>()
                        var i = 0
                        while (i + 1 < items.size) {
                            map[items[i]] = items[i + 1]
                            i += 2
                        }
                        stack.add(map)
                    }
                    'a'.code -> { // APPEND
                        val v = stack.removeAt(stack.lastIndex)
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as? MutableList<Any?>)?.add(v)
                    }
                    'e'.code -> { // APPENDS
                        val items = popMark()
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as? MutableList<Any?>)?.addAll(items)
                    }
                    's'.code -> { // SETITEM
                        val v = stack.removeAt(stack.lastIndex)
                        val k = stack.removeAt(stack.lastIndex)
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as? MutableMap<Any?, Any?>)?.put(k, v)
                    }
                    'u'.code -> { // SETITEMS
                        val items = popMark()
                        @Suppress("UNCHECKED_CAST")
                        val map = stack.last() as? MutableMap<Any?, Any?>
                        if (map != null) {
                            var i = 0
                            while (i + 1 < items.size) {
                                map[items[i]] = items[i + 1]
                                i += 2
                            }
                        }
                    }
                    'c'.code -> { // GLOBAL
                        val mod = readLine()
                        val name = readLine()
                        stack.add(GlobalRef(mod, name))
                    }
                    0x93 -> { // STACK_GLOBAL
                        val name = stack.removeAt(stack.lastIndex)?.toString().orEmpty()
                        val mod = stack.removeAt(stack.lastIndex)?.toString().orEmpty()
                        stack.add(GlobalRef(mod, name))
                    }
                    'Q'.code -> { // BINPERSID
                        val pid = stack.removeAt(stack.lastIndex)
                        stack.add(resolvePersistentId(pid))
                    }
                    'R'.code -> { // REDUCE
                        val args = stack.removeAt(stack.lastIndex) as? List<*> ?: emptyList<Any?>()
                        val fn = stack.removeAt(stack.lastIndex)
                        stack.add(applySafeReduce(fn, args))
                    }
                    'b'.code -> { // BUILD
                        val state = stack.removeAt(stack.lastIndex)
                        val inst = stack.lastOrNull()
                        if (inst is MutableMap<*, *> && state is Map<*, *>) {
                            @Suppress("UNCHECKED_CAST")
                            (inst as MutableMap<Any?, Any?>).putAll(state)
                        }
                    }
                    0x81 -> { // NEWOBJ
                        val args = stack.removeAt(stack.lastIndex) as? List<*> ?: emptyList<Any?>()
                        val cls = stack.removeAt(stack.lastIndex)
                        stack.add(applySafeReduce(cls, args))
                    }
                    'q'.code -> memo[readU8()] = stack.lastOrNull() // BINPUT
                    'r'.code -> memo[readU32LE().toInt()] = stack.lastOrNull() // LONG_BINPUT
                    0x94 -> memo[memo.size] = stack.lastOrNull() // MEMOIZE
                    'h'.code -> stack.add(memo[readU8()]) // BINGET
                    'j'.code -> stack.add(memo[readU32LE().toInt()]) // LONG_BINGET
                    '0'.code -> if (stack.isNotEmpty()) stack.removeAt(stack.lastIndex) // POP
                    '1'.code -> popMark() // POP_MARK
                    '2'.code -> stack.add(stack.lastOrNull()) // DUP
                    else -> error("Unsupported Pickle opcode 0x${op.toString(16)} at offset ${pos - 1}")
                }
            }
            return stack.lastOrNull()
        }

        private fun resolvePersistentId(pid: Any?): Any? {
            val list = pid as? List<*> ?: return pid
            if (list.size >= 5 && list[0] == "storage") {
                val storageClass = (list[1] as? GlobalRef)?.name ?: list[1].toString()
                val key = list[2].toString()
                val loc = list[3]?.toString() ?: "cpu"
                val size = (list[4] as? Number)?.toLong() ?: 0L
                val dtype = when (storageClass) {
                    "FloatStorage" -> DType.FLOAT32
                    "HalfStorage" -> DType.FLOAT16
                    "BFloat16Storage" -> DType.BFLOAT16
                    "DoubleStorage" -> DType.FLOAT32
                    "LongStorage" -> DType.INT64
                    "IntStorage" -> DType.INT32
                    "ByteStorage", "BoolStorage", "CharStorage" -> DType.UINT8
                    else -> DType.FLOAT32
                }
                return StorageRef(storageClass, key, loc, size, dtype)
            }
            return pid
        }

        private fun applySafeReduce(fn: Any?, args: List<*>): Any? {
            val ref = fn as? GlobalRef ?: return null
            return when {
                ref.name == "OrderedDict" -> {
                    val map = LinkedHashMap<Any?, Any?>()
                    val pairs = args.firstOrNull() as? List<*>
                    pairs?.forEach { pair ->
                        val p = pair as? List<*>
                        if (p != null && p.size >= 2) map[p[0]] = p[1]
                    }
                    map
                }
                ref.name == "_rebuild_tensor_v2" || ref.name == "_rebuild_tensor" || ref.name == "_rebuild_tensor_v3" -> {
                    val storage = args.getOrNull(0) as? StorageRef ?: return null
                    val offset = (args.getOrNull(1) as? Number)?.toLong() ?: 0L
                    val shape = (args.getOrNull(2) as? List<*>)?.map { (it as Number).toLong() }?.toLongArray() ?: LongArray(0)
                    val strides = (args.getOrNull(3) as? List<*>)?.map { (it as Number).toLong() }?.toLongArray() ?: LongArray(0)
                    TensorEntry("", storage, offset, shape, strides)
                }
                else -> LinkedHashMap<Any?, Any?>()
            }
        }
    }
}
