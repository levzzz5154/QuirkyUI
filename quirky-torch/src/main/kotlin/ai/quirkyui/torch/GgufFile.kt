package ai.quirkyui.torch

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.min

/**
 * GGML quantization tensor types supported by [GgufFile].
 */
enum class GgmlType(val id: Int, val blockSize: Int, val typeBytes: Int) {
    F32(0, 1, 4),
    F16(1, 1, 2),
    Q4_0(2, 32, 18),
    Q4_1(3, 32, 20),
    Q5_0(6, 32, 22),
    Q5_1(7, 32, 24),
    Q8_0(8, 32, 34),
    Q2_K(10, 256, 84),
    Q3_K(11, 256, 110),
    Q4_K(12, 256, 144),
    Q5_K(13, 256, 176),
    Q6_K(14, 256, 210),
    BF16(30, 1, 2);

    val isQuantized: Boolean get() = id in setOf(2, 3, 6, 7, 8, 10, 11, 12, 13, 14)

    companion object {
        private val byId = entries.associateBy { it.id }
        fun fromId(id: Int): GgmlType = byId[id] ?: error("Unsupported GGML quantization type id: $id")
        fun fromIdOrNull(id: Int): GgmlType? = byId[id]
    }
}

data class GgufTensorEntry(
    val name: String,
    /** PyTorch-order shape `[outer, ..., inner]` (reversed from GGUF's inner-first dimension order). */
    val shape: LongArray,
    val ggmlTypeId: Int,
    val offset: Long,
) {
    val numel: Long get() = shape.fold(1L) { acc, d -> acc * d }
    val ggmlType: GgmlType? get() = GgmlType.fromIdOrNull(ggmlTypeId)
}

/**
 * Pure-Kotlin GGUF v2/v3 reader & block dequantizer (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
 * `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) producing LibTorch [Tensor]s directly without Python/llama.cpp dependencies.
 */
class GgufFile(val file: File) : AutoCloseable {
    val version: Int
    val metadata: Map<String, Any?>
    val entries: Map<String, GgufTensorEntry>
    val dataBaseOffset: Long

    private val raf = RandomAccessFile(file, "r")
    private val channel: FileChannel = raf.channel

    init {
        require(file.isFile) { "GGUF file not found: ${file.absolutePath}" }
        val r = LittleEndianReader(raf)
        val magic = r.readBytes(4)
        require(magic[0] == 'G'.code.toByte() && magic[1] == 'G'.code.toByte() && magic[2] == 'U'.code.toByte() && magic[3] == 'F'.code.toByte()) {
            "Not a valid GGUF file: ${file.name}"
        }
        version = r.readUInt32().toInt()
        require(version in 2..3) { "Unsupported GGUF version $version in ${file.name}" }
        val tensorCount = r.readUInt64()
        val kvCount = r.readUInt64()

        val meta = LinkedHashMap<String, Any?>(kvCount.toInt().coerceAtMost(4096))
        for (i in 0 until kvCount) {
            val key = r.readString()
            val vType = r.readUInt32().toInt()
            meta[key] = r.readValue(vType)
        }
        metadata = meta

        val map = LinkedHashMap<String, GgufTensorEntry>(tensorCount.toInt().coerceAtMost(65536))
        for (i in 0 until tensorCount) {
            val name = r.readString()
            val nDims = r.readUInt32().toInt()
            val rawDims = LongArray(nDims) { r.readUInt64() }
            // GGUF stores dims innermost-first; reverse to standard PyTorch/row-major shape
            val shape = LongArray(nDims) { rawDims[nDims - 1 - it] }
            val ggmlTypeId = r.readUInt32().toInt()
            val offset = r.readUInt64()
            map[name] = GgufTensorEntry(name, shape, ggmlTypeId, offset)
        }
        entries = map

        val alignment = (meta["general.alignment"] as? Number)?.toLong()?.coerceAtLeast(1L) ?: 32L
        val pos = raf.filePointer
        val rem = pos % alignment
        dataBaseOffset = if (rem == 0L) pos else pos + (alignment - rem)
    }

    val keys: Set<String> get() = entries.keys

    /**
     * Loads the **raw compressed quantized bytes** of a GGUF tensor as a 1D `UINT8` [Tensor]
     * with ZERO dequantization (preserving 4-bit/5-bit/6-bit/8-bit compression in RAM and VRAM).
     */
    fun loadRawQuantizedTensor(
        name: String,
        device: Device = Device.CPU,
        autoTrack: Boolean = false,
    ): Tensor {
        val entry = entries[name] ?: throw NoSuchElementException("Tensor '$name' not found in ${file.name}")
        val gType = GgmlType.fromId(entry.ggmlTypeId)
        val numel = entry.numel
        require(numel % gType.blockSize == 0L) {
            "Tensor '$name' numel=$numel is not divisible by blockSize=${gType.blockSize} for $gType"
        }
        val numBlocks = (numel / gType.blockSize).toLong()
        val byteLen = (numBlocks * gType.typeBytes).toInt()
        val raw = ByteArray(byteLen)
        val buf = ByteBuffer.wrap(raw)
        var pos = dataBaseOffset + entry.offset
        while (buf.hasRemaining()) {
            val n = channel.read(buf, pos)
            if (n <= 0) error("Unexpected EOF reading tensor '$name' from ${file.name}")
            pos += n
        }
        val cpuRaw = untrackedScope { Tensor.fromByteArray(raw, byteLen.toLong()) }
        val result = if (device.isCpu) cpuRaw else {
            val moved = untrackedScope { cpuRaw.to(device = device) }
            cpuRaw.close()
            moved
        }
        if (autoTrack) TensorScope.currentOrNull()?.track(result)
        return result
    }

    fun loadTensor(
        name: String,
        device: Device = Device.CPU,
        dtype: DType = DType.BFLOAT16,
        autoTrack: Boolean = false,
    ): Tensor {
        val entry = entries[name] ?: throw NoSuchElementException("Tensor '$name' not found in ${file.name}")
        val gType = GgmlType.fromId(entry.ggmlTypeId)
        val numel = entry.numel
        require(numel % gType.blockSize == 0L) {
            "Tensor '$name' numel=$numel is not divisible by blockSize=${gType.blockSize} for $gType"
        }
        val numBlocks = (numel / gType.blockSize).toInt()
        val byteLen = numBlocks.toLong() * gType.typeBytes
        val raw = ByteArray(byteLen.toInt())
        val buf = ByteBuffer.wrap(raw)
        var pos = dataBaseOffset + entry.offset
        while (buf.hasRemaining()) {
            val n = channel.read(buf, pos)
            if (n <= 0) error("Unexpected EOF reading tensor '$name' from ${file.name}")
            pos += n
        }

        val floats = dequantize(raw, gType, numel.toInt())
        val out = untrackedScope {
            val cpuF32 = Tensor.fromFloatArray(floats, *entry.shape)
            if (device == Device.CPU && dtype == DType.FLOAT32) {
                cpuF32
            } else {
                val converted = cpuF32.to(device = device, dtype = dtype)
                cpuF32.close()
                converted
            }
        }
        if (autoTrack) TensorScope.currentOrNull()?.track(out)
        return out
    }

    override fun close() {
        runCatching { channel.close() }
        runCatching { raf.close() }
    }

    private class LittleEndianReader(private val raf: RandomAccessFile) {
        private val scratch = ByteArray(8)
        private val bb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)

        fun readBytes(n: Int): ByteArray = ByteArray(n).also { raf.readFully(it) }
        fun readUInt8(): Int = raf.readUnsignedByte()
        fun readInt8(): Int = raf.readByte().toInt()
        fun readUInt16(): Int { raf.readFully(scratch, 0, 2); bb.position(0); return bb.short.toInt() and 0xFFFF }
        fun readInt16(): Int { raf.readFully(scratch, 0, 2); bb.position(0); return bb.short.toInt() }
        fun readUInt32(): Long { raf.readFully(scratch, 0, 4); bb.position(0); return bb.int.toLong() and 0xFFFFFFFFL }
        fun readInt32(): Int { raf.readFully(scratch, 0, 4); bb.position(0); return bb.int }
        fun readUInt64(): Long { raf.readFully(scratch, 0, 8); bb.position(0); return bb.long }
        fun readInt64(): Long { raf.readFully(scratch, 0, 8); bb.position(0); return bb.long }
        fun readFloat32(): Float { raf.readFully(scratch, 0, 4); bb.position(0); return bb.float }
        fun readFloat64(): Double { raf.readFully(scratch, 0, 8); bb.position(0); return bb.double }
        fun readString(): String {
            val len = readUInt64().toInt()
            return if (len <= 0) "" else String(readBytes(len), Charsets.UTF_8)
        }

        fun readValue(vType: Int): Any? = when (vType) {
            0 -> readUInt8()
            1 -> readInt8()
            2 -> readUInt16()
            3 -> readInt16()
            4 -> readUInt32()
            5 -> readInt32()
            6 -> readFloat32()
            7 -> readUInt8() != 0
            8 -> readString()
            9 -> {
                val elemType = readUInt32().toInt()
                val count = readUInt64().toInt()
                List(count) { readValue(elemType) }
            }
            10 -> readUInt64()
            11 -> readInt64()
            12 -> readFloat64()
            else -> error("Unknown GGUF metadata value type: $vType")
        }
    }

    companion object {
        fun isGgufFile(file: File): Boolean {
            if (!file.isFile || file.length() < 4) return false
            if (file.extension.equals("gguf", ignoreCase = true)) return true
            return runCatching {
                RandomAccessFile(file, "r").use { r ->
                    val b = ByteArray(4)
                    r.readFully(b)
                    b[0] == 'G'.code.toByte() && b[1] == 'G'.code.toByte() && b[2] == 'U'.code.toByte() && b[3] == 'F'.code.toByte()
                }
            }.getOrDefault(false)
        }

        fun inspectKeys(file: File): Pair<Map<String, Any?>, Map<String, GgufTensorEntry>> =
            GgufFile(file).use { it.metadata to it.entries }

        private fun readLeShort(b: ByteArray, off: Int): Int =
            (b[off].toInt() and 0xFF) or ((b[off + 1].toInt() and 0xFF) shl 8)

        private fun readLeInt(b: ByteArray, off: Int): Int =
            (b[off].toInt() and 0xFF) or
                ((b[off + 1].toInt() and 0xFF) shl 8) or
                ((b[off + 2].toInt() and 0xFF) shl 16) or
                ((b[off + 3].toInt() and 0xFF) shl 24)

        /** IEEE 754 binary16 (FP16) -> Float32 conversion. */
        fun fp16ToFloat(h: Int): Float {
            val s = (h ushr 15) and 0x1
            val e = (h ushr 10) and 0x1F
            val m = h and 0x3FF
            val bits = when (e) {
                0 -> {
                    if (m == 0) {
                        s shl 31
                    } else {
                        var mant = m
                        var exp = -14
                        while ((mant and 0x400) == 0) {
                            mant = mant shl 1
                            exp--
                        }
                        mant = mant and 0x3FF
                        (s shl 31) or ((exp + 127) shl 23) or (mant shl 13)
                    }
                }
                31 -> (s shl 31) or (0xFF shl 23) or (m shl 13)
                else -> (s shl 31) or ((e + 112) shl 23) or (m shl 13)
            }
            return Float.fromBits(bits)
        }

        fun bf16ToFloat(h: Int): Float = Float.fromBits(h shl 16)

        fun dequantize(raw: ByteArray, type: GgmlType, numel: Int): FloatArray {
            val out = FloatArray(numel)
            when (type) {
                GgmlType.F32 -> {
                    for (i in 0 until numel) out[i] = Float.fromBits(readLeInt(raw, i * 4))
                }
                GgmlType.F16 -> {
                    for (i in 0 until numel) out[i] = fp16ToFloat(readLeShort(raw, i * 2))
                }
                GgmlType.BF16 -> {
                    for (i in 0 until numel) out[i] = bf16ToFloat(readLeShort(raw, i * 2))
                }
                GgmlType.Q8_0 -> {
                    val nb = numel / 32
                    for (b in 0 until nb) {
                        val base = b * 34
                        val d = fp16ToFloat(readLeShort(raw, base))
                        val outBase = b * 32
                        for (j in 0 until 32) {
                            out[outBase + j] = raw[base + 2 + j].toInt() * d
                        }
                    }
                }
                GgmlType.Q2_K, GgmlType.Q3_K -> {
                    untrackedScope {
                        val r = Tensor.fromByteArray(raw, raw.size.toLong())
                        try {
                            val deq = Tensor.ggufDequantize(r, type.id, longArrayOf(numel.toLong()), DType.FLOAT32)
                            try {
                                deq.toFloatArray().copyInto(out)
                            } finally {
                                deq.close()
                            }
                        } finally {
                            r.close()
                        }
                    }
                }
                GgmlType.Q4_0 -> {
                    val nb = numel / 32
                    for (b in 0 until nb) {
                        val base = b * 18
                        val d = fp16ToFloat(readLeShort(raw, base))
                        val outBase = b * 32
                        for (j in 0 until 16) {
                            val v = raw[base + 2 + j].toInt() and 0xFF
                            out[outBase + j] = ((v and 0x0F) - 8) * d
                            out[outBase + j + 16] = ((v ushr 4) - 8) * d
                        }
                    }
                }
                GgmlType.Q4_1 -> {
                    val nb = numel / 32
                    for (b in 0 until nb) {
                        val base = b * 20
                        val d = fp16ToFloat(readLeShort(raw, base))
                        val m = fp16ToFloat(readLeShort(raw, base + 2))
                        val outBase = b * 32
                        for (j in 0 until 16) {
                            val v = raw[base + 4 + j].toInt() and 0xFF
                            out[outBase + j] = (v and 0x0F) * d + m
                            out[outBase + j + 16] = (v ushr 4) * d + m
                        }
                    }
                }
                GgmlType.Q5_0 -> {
                    val nb = numel / 32
                    for (b in 0 until nb) {
                        val base = b * 22
                        val d = fp16ToFloat(readLeShort(raw, base))
                        val qh = readLeInt(raw, base + 2)
                        val outBase = b * 32
                        for (j in 0 until 16) {
                            val v = raw[base + 6 + j].toInt() and 0xFF
                            val xh0 = ((qh ushr j) and 1) shl 4
                            val xh1 = ((qh ushr (j + 16)) and 1) shl 4
                            out[outBase + j] = (((v and 0x0F) or xh0) - 16) * d
                            out[outBase + j + 16] = (((v ushr 4) or xh1) - 16) * d
                        }
                    }
                }
                GgmlType.Q5_1 -> {
                    val nb = numel / 32
                    for (b in 0 until nb) {
                        val base = b * 24
                        val d = fp16ToFloat(readLeShort(raw, base))
                        val m = fp16ToFloat(readLeShort(raw, base + 2))
                        val qh = readLeInt(raw, base + 4)
                        val outBase = b * 32
                        for (j in 0 until 16) {
                            val v = raw[base + 8 + j].toInt() and 0xFF
                            val xh0 = ((qh ushr j) and 1) shl 4
                            val xh1 = ((qh ushr (j + 16)) and 1) shl 4
                            out[outBase + j] = ((v and 0x0F) or xh0) * d + m
                            out[outBase + j + 16] = ((v ushr 4) or xh1) * d + m
                        }
                    }
                }
                GgmlType.Q4_K -> {
                    // llama.cpp block_q4_K: d(2) + dmin(2) + scales(12) + qs(128) = 144 bytes per 256 values
                    val nb = numel / 256
                    for (b in 0 until nb) {
                        val base = b * 144
                        val d = fp16ToFloat(readLeShort(raw, base))
                        val dmin = fp16ToFloat(readLeShort(raw, base + 2))
                        val scOff = base + 4
                        val qsOff = base + 16
                        var outIdx = b * 256
                        var isIdx = 0
                        for (j in 0 until 256 step 64) {
                            val (sc1, m1) = getScaleMinK4(isIdx, raw, scOff)
                            val (sc2, m2) = getScaleMinK4(isIdx + 1, raw, scOff)
                            val d1 = d * sc1; val min1 = dmin * m1
                            val d2 = d * sc2; val min2 = dmin * m2
                            val qBase = qsOff + (j / 2)
                            for (l in 0 until 32) {
                                out[outIdx++] = d1 * (raw[qBase + l].toInt() and 0x0F) - min1
                            }
                            for (l in 0 until 32) {
                                out[outIdx++] = d2 * ((raw[qBase + l].toInt() and 0xFF) ushr 4) - min2
                            }
                            isIdx += 2
                        }
                    }
                }
                GgmlType.Q5_K -> {
                    // llama.cpp block_q5_K: d(2) + dmin(2) + scales(12) + qh(32) + qs(128) = 176 bytes per 256 values
                    val nb = numel / 256
                    for (b in 0 until nb) {
                        val base = b * 176
                        val d = fp16ToFloat(readLeShort(raw, base))
                        val dmin = fp16ToFloat(readLeShort(raw, base + 2))
                        val scOff = base + 4
                        val qhOff = base + 16
                        val qsOff = base + 48
                        var outIdx = b * 256
                        var isIdx = 0
                        var u1 = 1
                        var u2 = 2
                        for (j in 0 until 256 step 64) {
                            val (sc1, m1) = getScaleMinK4(isIdx, raw, scOff)
                            val (sc2, m2) = getScaleMinK4(isIdx + 1, raw, scOff)
                            val d1 = d * sc1; val min1 = dmin * m1
                            val d2 = d * sc2; val min2 = dmin * m2
                            val qBase = qsOff + (j / 2)
                            for (l in 0 until 32) {
                                val ql = raw[qBase + l].toInt() and 0x0F
                                val qh = if ((raw[qhOff + l].toInt() and u1) != 0) 16 else 0
                                out[outIdx++] = d1 * (ql + qh) - min1
                            }
                            for (l in 0 until 32) {
                                val ql = (raw[qBase + l].toInt() and 0xFF) ushr 4
                                val qh = if ((raw[qhOff + l].toInt() and u2) != 0) 16 else 0
                                out[outIdx++] = d2 * (ql + qh) - min2
                            }
                            isIdx += 2
                            u1 = u1 shl 2
                            u2 = u2 shl 2
                        }
                    }
                }
                GgmlType.Q6_K -> {
                    // llama.cpp block_q6_K: ql(128) + qh(64) + scales(16) + d(2) = 210 bytes per 256 values
                    val nb = numel / 256
                    for (b in 0 until nb) {
                        val base = b * 210
                        val qlBase = base
                        val qhBase = base + 128
                        val scBase = base + 192
                        val d = fp16ToFloat(readLeShort(raw, base + 208))
                        var outBase = b * 256
                        for (n in 0 until 256 step 128) {
                            val qlOff = qlBase + n / 2
                            val qhOff = qhBase + n / 4
                            val scOff = scBase + n / 16
                            for (l in 0 until 32) {
                                val isIdx = l / 16
                                val ql0 = raw[qlOff + l].toInt() and 0xFF
                                val ql32 = raw[qlOff + l + 32].toInt() and 0xFF
                                val qh = raw[qhOff + l].toInt() and 0xFF
                                val q1 = ((ql0 and 0x0F) or (((qh shr 0) and 3) shl 4)) - 32
                                val q2 = ((ql32 and 0x0F) or (((qh shr 2) and 3) shl 4)) - 32
                                val q3 = ((ql0 ushr 4) or (((qh shr 4) and 3) shl 4)) - 32
                                val q4 = ((ql32 ushr 4) or (((qh shr 6) and 3) shl 4)) - 32
                                out[outBase + l + 0] = d * raw[scOff + isIdx + 0].toInt() * q1
                                out[outBase + l + 32] = d * raw[scOff + isIdx + 2].toInt() * q2
                                out[outBase + l + 64] = d * raw[scOff + isIdx + 4].toInt() * q3
                                out[outBase + l + 96] = d * raw[scOff + isIdx + 6].toInt() * q4
                            }
                            outBase += 128
                        }
                    }
                }
            }
            return out
        }

        private fun getScaleMinK4(j: Int, q: ByteArray, off: Int): Pair<Int, Int> {
            return if (j < 4) {
                val sc = q[off + j].toInt() and 63
                val m = q[off + j + 4].toInt() and 63
                sc to m
            } else {
                val sc = (q[off + j + 4].toInt() and 0x0F) or (((q[off + j - 4].toInt() and 0xFF) ushr 6) shl 4)
                val m = ((q[off + j + 4].toInt() and 0xFF) ushr 4) or (((q[off + j].toInt() and 0xFF) ushr 6) shl 4)
                sc to m
            }
        }
    }
}
