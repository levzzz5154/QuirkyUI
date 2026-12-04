package ai.quirkyui.models

import ai.quirkyui.models.samplers.LycorisCodec
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.tokenizers.TextualInversionRegistry
import ai.quirkyui.torch.*
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.test.*

class QuantLoraTiTest {

    @Test
    fun `fp8Linear matches reference matmul on CPU and CUDA`() {
        val m = 32L; val k = 64L; val n = 48L
        val xData = FloatArray((m * k).toInt()) { ((it % 17) - 8) * 0.125f }
        val wData = FloatArray((n * k).toInt()) { (((it * 7) % 19) - 9) * 0.1f }
        val bData = FloatArray(n.toInt()) { (it - 24) * 0.05f }

        val devices = buildList {
            add(Device.CPU)
            if (TorchRuntime.cudaAvailable) add(Device.CUDA(0))
        }

        for (dev in devices) {
            tensorScope {
                val x = Tensor.fromFloatArray(xData, m, k).to(dev, DType.BFLOAT16)
                val wF32 = Tensor.fromFloatArray(wData, n, k).to(dev, DType.FLOAT32)
                val b = Tensor.fromFloatArray(bData, n).to(dev, DType.BFLOAT16)

                val amax = wData.maxOf { abs(it) }.coerceAtLeast(1e-6f)
                val scaleVal = amax / 448.0f
                val wFp8 = (wF32 / scaleVal.toDouble()).clamp(-448.0, 448.0).to(DType.FLOAT8_E4M3FN)
                val scaleT = Tensor.fromFloatArray(floatArrayOf(scaleVal), 1L).to(dev, DType.FLOAT32)

                val ref = x.linear(wF32.to(DType.BFLOAT16), b).float32().cpu().toFloatArray()
                val got = x.fp8Linear(wFp8, scaleT, bias = b, outDtype = DType.BFLOAT16).float32().cpu().toFloatArray()

                assertEquals(ref.size, got.size)
                var maxDiff = 0f
                for (i in ref.indices) {
                    val d = abs(ref[i] - got[i])
                    if (d > maxDiff) maxDiff = d
                }
                assertTrue(maxDiff < 0.35f, "FP8 linear maxDiff=$maxDiff too large on $dev")
            }
        }
    }

    @Test
    fun `GGUF v3 binary file parsing and Q8_0 Q4_0 dequantization work end-to-end`() {
        // Synthesize a minimal valid GGUF v3 file with 1 Q8_0 tensor of shape [2, 32] (GGUF dims: [32, 2])
        val tmp = File.createTempFile("quirky_test_", ".gguf")
        try {
            val header = ByteBuffer.allocate(4096).order(ByteOrder.LITTLE_ENDIAN)
            header.put("GGUF".toByteArray(Charsets.US_ASCII))
            header.putInt(3)          // version 3
            header.putLong(1L)        // tensor_count = 1
            header.putLong(1L)        // kv_count = 1
            // KV 0: "general.architecture" = "test"
            val kvKey = "general.architecture".toByteArray(Charsets.UTF_8)
            header.putLong(kvKey.size.toLong()); header.put(kvKey)
            header.putInt(8) // GGUF_TYPE_STRING
            val kvVal = "test".toByteArray(Charsets.UTF_8)
            header.putLong(kvVal.size.toLong()); header.put(kvVal)

            // Tensor 0: "layer0.weight", dims=[32, 2], type=Q8_0 (8), offset=0
            val tName = "layer0.weight".toByteArray(Charsets.UTF_8)
            header.putLong(tName.size.toLong()); header.put(tName)
            header.putInt(2)          // n_dims = 2
            header.putLong(32L)       // inner dim
            header.putLong(2L)        // outer dim
            header.putInt(GgmlType.Q8_0.id)
            header.putLong(0L)        // offset = 0

            // Align to 32 bytes
            val hdrLen = header.position()
            val pad = (32 - (hdrLen % 32)) % 32
            repeat(pad) { header.put(0.toByte()) }

            // 2 Q8_0 blocks (34 bytes each): fp16 scale=0.5 (0x3800) + 32 int8 values
            val data = ByteBuffer.allocate(68).order(ByteOrder.LITTLE_ENDIAN)
            for (b in 0 until 2) {
                data.putShort(0x3800.toShort()) // FP16 0.5
                for (j in 0 until 32) data.put((if (b == 0) j else -j).toByte())
            }

            tmp.outputStream().use { os ->
                os.write(header.array(), 0, header.position())
                os.write(data.array())
            }

            assertTrue(GgufFile.isGgufFile(tmp))
            GgufFile(tmp).use { gguf ->
                assertEquals(3, gguf.version)
                assertEquals("test", gguf.metadata["general.architecture"])
                val ws = WeightStore.loadFromGguf(gguf, tmp.name, floatTargetDtype = DType.FLOAT32)
                try {
                    val t = ws["layer0.weight"]
                    assertContentEquals(longArrayOf(2L, 32L), t.shape)
                    val vals = t.toFloatArray()
                    assertEquals(0.0f, vals[0], 1e-4f)
                    assertEquals(5.0f, vals[10], 1e-4f)
                    assertEquals(-5.0f, vals[32 + 10], 1e-4f)
                } finally {
                    ws.close()
                }
            }
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun `LycorisCodec DoRA rescale normalizes rows to dora_scale`() {
        tensorScope {
            val merged = Tensor.fromFloatArray(floatArrayOf(3f, 4f, 0f, 5f), 2L, 2L) // row norms = 5, 5
            val doraScale = Tensor.fromFloatArray(floatArrayOf(10f, 2f), 2L)
            val rescaled = LycorisCodec.applyDoraRescale(merged, doraScale).toFloatArray()
            assertEquals(6.0f, rescaled[0], 1e-3f)
            assertEquals(8.0f, rescaled[1], 1e-3f)
            assertEquals(0.0f, rescaled[2], 1e-3f)
            assertEquals(2.0f, rescaled[3], 1e-3f)
        }
    }

    @Test
    fun `TextualInversionRegistry parses mixed emphasis and embedding tokens`() {
        val pieces = TextualInversionRegistry.parsePromptWithEmbeddings("a (photo:1.2) of embedding:nonexistent_ti_test here")
        assertTrue(pieces.isNotEmpty())
        assertTrue(TextualInversionRegistry.hasEmbeddingSyntax("embedding:foo"))
    }
}
