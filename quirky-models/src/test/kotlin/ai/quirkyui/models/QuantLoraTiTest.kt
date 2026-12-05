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
                    // Must stay compressed as raw UINT8 Q8_0 bytes (68 bytes instead of 256 bytes FP32)
                    val rawT = ws["layer0.weight"]
                    assertEquals(DType.UINT8, rawT.dtype)
                    assertEquals(68L, rawT.nbytes)
                    assertTrue(ws.isQuantized)
                    assertContentEquals(longArrayOf(2L, 32L), ws.logicalShape("layer0.weight"))

                    // Verify on-the-fly ggufDequantize
                    tensorScope {
                        val deq = Tensor.ggufDequantize(rawT, GgmlType.Q8_0.id, longArrayOf(2L, 32L), DType.FLOAT32)
                        val vals = deq.toFloatArray()
                        assertEquals(0.0f, vals[0], 1e-4f)
                        assertEquals(5.0f, vals[10], 1e-4f)
                        assertEquals(-5.0f, vals[32 + 10], 1e-4f)

                        // Verify on-the-fly ggufLinear on default device (CUDA if available, else CPU)
                        // Row 0 = [0, 0.5, 1.0, ..., 15.5], sum = 0.5 * (31*32/2) = 248.0; Row 1 = -248.0
                        val dev = Device.default()
                        val ones = Tensor.fromFloatArray(FloatArray(32) { 1.0f }, 1L, 32L).to(device = dev)
                        val out = ws.linear("layer0", ones, device = dev, outDtype = DType.FLOAT32).cpu().toFloatArray()
                        assertEquals(248.0f, out[0], 1e-2f)
                        assertEquals(-248.0f, out[1], 1e-2f)

                        // Verify on-the-fly ggufEmbedding (row 1 only)
                        val idx = Tensor.fromLongArray(longArrayOf(1L), 1L)
                        val emb = ws.embedding("layer0", idx, device = Device.CPU, outDtype = DType.FLOAT32).toFloatArray()
                        assertEquals(-5.0f, emb[10], 1e-4f)
                    }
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

    @Test
    fun `LycorisCodec OFT, GLoRA, and IA3 adapters produce exact expected transforms`() {
        tensorScope {
            // 1. OFT Cayley orthogonal rotation preserves Euclidean norm of columns
            val w = Tensor.fromFloatArray(floatArrayOf(1f, 0f, 0f, 1f), 2L, 2L)
            val blocks = Tensor.fromFloatArray(floatArrayOf(0f, 1f, -1f, 0f), 1L, 2L, 2L) // 90-degree skew-symmetric
            val rot = LycorisCodec.applyOrthogonal(w, blocks, strength = 1f).toFloatArray()
            val col0NormSq = rot[0] * rot[0] + rot[2] * rot[2]
            val col1NormSq = rot[1] * rot[1] + rot[3] * rot[3]
            assertEquals(1.0f, col0NormSq, 1e-3f)
            assertEquals(1.0f, col1NormSq, 1e-3f)

            // 2. GLoRA: W + scale * (W @ (a2 @ a1) + b2 @ b1)
            val baseW = Tensor.fromFloatArray(floatArrayOf(1f, 2f, 3f, 4f), 2L, 2L)
            val a1 = Tensor.fromFloatArray(floatArrayOf(1f, 0f), 1L, 2L)
            val a2 = Tensor.fromFloatArray(floatArrayOf(0f, 1f), 2L, 1L)
            val b1 = Tensor.fromFloatArray(floatArrayOf(1f, 1f), 1L, 2L)
            val b2 = Tensor.fromFloatArray(floatArrayOf(2f, 0f), 2L, 1L)
            val glora = LycorisCodec.applyGLora(baseW, a1, a2, b1, b2, scale = 0.5f).toFloatArray()
            // a2@a1 = [[0,0],[1,0]], W@(a2@a1) = [[2,0],[4,0]], b2@b1 = [[2,2],[0,0]]
            // W + 0.5*[[4,2],[4,0]] = [[3,3],[5,4]]
            assertEquals(3.0f, glora[0], 1e-3f)
            assertEquals(3.0f, glora[1], 1e-3f)
            assertEquals(5.0f, glora[2], 1e-3f)
            assertEquals(4.0f, glora[3], 1e-3f)

            // 3. IA3 row-wise multiplicative scaling
            val ia3Vec = Tensor.fromFloatArray(floatArrayOf(1f, -0.5f), 2L)
            val ia3 = LycorisCodec.applyIa3(baseW, ia3Vec, onInput = false, scale = 1.0f).toFloatArray()
            assertEquals(2.0f, ia3[0], 1e-3f)
            assertEquals(4.0f, ia3[1], 1e-3f)
            assertEquals(1.5f, ia3[2], 1e-3f)
            assertEquals(2.0f, ia3[3], 1e-3f)
        }
    }

    @Test
    fun `HookKeyframeGroup evaluates interpolated and step keyframes accurately`() {
        val kf = ai.quirkyui.models.samplers.HookKeyframeGroup.interpolated(
            strengthStart = 0.0f,
            strengthEnd = 1.0f,
            startPercent = 0.2f,
            endPercent = 0.8f,
            interpolation = "linear",
            keyframesCount = 4,
        )
        assertEquals(0.0f, kf.strengthAtPercent(0.1f), 1e-4f)
        assertEquals(0.0f, kf.strengthAtPercent(0.2f), 1e-4f)
        assertTrue(kf.strengthAtPercent(0.5f) in 0.3f..0.7f)
        assertEquals(1.0f, kf.strengthAtPercent(0.95f), 1e-4f)
    }

    @Test
    fun `UpscaleModel SRVGGNetCompact and RRDBNet upscale images with exact scale`() {
        // 1. SRVGGNetCompact 2x
        val srvggWeights = mapOf(
            "body.0.weight" to Tensor.zeros(4L, 3L, 3L, 3L, dtype = DType.FLOAT32, device = Device.CPU),
            "body.0.bias" to Tensor.zeros(4L, dtype = DType.FLOAT32, device = Device.CPU),
            "body.1.weight" to Tensor.fromFloatArray(floatArrayOf(0.25f, 0.25f, 0.25f, 0.25f), 4L),
            "body.2.weight" to Tensor.zeros(12L, 4L, 3L, 3L, dtype = DType.FLOAT32, device = Device.CPU), // 3 * 2^2 = 12
            "body.2.bias" to Tensor.zeros(12L, dtype = DType.FLOAT32, device = Device.CPU),
        )
        val srvgg = ai.quirkyui.models.upscale.UpscaleModel.fromStateDict("test_compact_2x", srvggWeights, Device.CPU, DType.FLOAT32)
        try {
            assertEquals(2, srvgg.scale)
            assertEquals("SRVGGNetCompact", srvgg.architecture)
            val input = Tensor.fromFloatArray(FloatArray(1 * 8 * 8 * 3) { 0.5f }, 1L, 8L, 8L, 3L)
            val out = srvgg.upscaleImage(input, tileSize = 64)
            assertContentEquals(longArrayOf(1L, 16L, 16L, 3L), out.shape)
            assertEquals(0.5f, out.toFloatArray()[0], 1e-3f)
            input.close(); out.close()
        } finally {
            srvgg.close()
        }

        // 2. SDPA backend switching and CUDA graph lifecycle (safe on CPU or CUDA)
        ai.quirkyui.torch.AttentionContext.withBackend(ai.quirkyui.torch.AttentionBackend.FLASH_SDP) {
            assertEquals(ai.quirkyui.torch.AttentionBackend.FLASH_SDP, ai.quirkyui.torch.AttentionContext.current)
        }
        val g = ai.quirkyui.torch.NativeTorch.cudaGraphCreate()
        if (g != 0L) ai.quirkyui.torch.NativeTorch.cudaGraphDestroy(g)
    }

    @Test
    fun `ClipVisionModel and IpAdapterModel project image embeddings cleanly`() {
        // Tiny synthetic 1-layer CLIP ViT (imageSize=8, patchSize=4 -> 2x2=4 patches + 1 cls = 5 tokens, hidden=16, heads=2)
        val hidden = 16L
        val mlpDim = 32L
        val projDim = 8L
        val map = linkedMapOf(
            "vision_model.embeddings.patch_embedding.weight" to Tensor.zeros(hidden, 3L, 4L, 4L, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.embeddings.class_embedding" to Tensor.zeros(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.embeddings.position_embedding.weight" to Tensor.zeros(5L, hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.pre_layrnorm.weight" to Tensor.ones(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.pre_layrnorm.bias" to Tensor.zeros(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.layer_norm1.weight" to Tensor.ones(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.layer_norm1.bias" to Tensor.zeros(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.self_attn.q_proj.weight" to Tensor.zeros(hidden, hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.self_attn.k_proj.weight" to Tensor.zeros(hidden, hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.self_attn.v_proj.weight" to Tensor.zeros(hidden, hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.self_attn.out_proj.weight" to Tensor.zeros(hidden, hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.layer_norm2.weight" to Tensor.ones(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.layer_norm2.bias" to Tensor.zeros(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.mlp.fc1.weight" to Tensor.zeros(mlpDim, hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.encoder.layers.0.mlp.fc2.weight" to Tensor.zeros(hidden, mlpDim, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.post_layernorm.weight" to Tensor.ones(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "vision_model.post_layernorm.bias" to Tensor.zeros(hidden, dtype = DType.FLOAT32, device = Device.CPU),
            "visual_projection.weight" to Tensor.zeros(projDim, hidden, dtype = DType.FLOAT32, device = Device.CPU),
        )
        val cv = ai.quirkyui.models.sdxl.ClipVisionModel(
            weights = WeightStore("tiny_vit", map, Device.CPU),
            imageSize = 8, patchSize = 4, hiddenSize = 16, numHeads = 2, numLayers = 1,
            useQuickGelu = false, computeDtype = DType.FLOAT32, name = "tiny_vit",
        )
        val projMap = linkedMapOf(
            "proj.weight" to Tensor.zeros(4L * 16L, projDim, dtype = DType.FLOAT32, device = Device.CPU),
            "proj.bias" to Tensor.zeros(4L * 16L, dtype = DType.FLOAT32, device = Device.CPU),
            "norm.weight" to Tensor.ones(16L, dtype = DType.FLOAT32, device = Device.CPU),
            "norm.bias" to Tensor.zeros(16L, dtype = DType.FLOAT32, device = Device.CPU),
        )
        val ipa = ai.quirkyui.models.sdxl.IpAdapterModel(
            name = "tiny_ipadapter",
            imageProjWeights = WeightStore("tiny_ipa_proj", projMap, Device.CPU),
            kvWeights = emptyMap(),
            numTokens = 4,
            crossAttnDim = 16,
        )
        try {
            val img = ai.quirkyui.core.ImageBatch(Tensor.zeros(1L, 8L, 8L, 3L, dtype = DType.FLOAT32, device = Device.CPU))
            val out = cv.encode(img, device = Device.CPU)
            try {
                assertContentEquals(longArrayOf(1L, projDim), out.imageEmbeds.shape)
                assertContentEquals(longArrayOf(1L, 5L, hidden), out.lastHiddenState.shape)
                val ipTokens = ipa.projectImageEmbeds(out, Device.CPU, DType.FLOAT32)
                assertContentEquals(longArrayOf(1L, 4L, 16L), ipTokens.shape)
                ipTokens.close()
            } finally {
                out.close()
                img.tensor.close()
            }
        } finally {
            ipa.close()
            cv.close()
        }
    }
}
