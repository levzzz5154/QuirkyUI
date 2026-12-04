package ai.quirkyui.torch

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File

class TorchBridgeTest {

    @Test
    fun `test basic tensor ops and RAII TensorScope`() {
        val result = tensorScope {
            val a = Tensor.fromFloatArray(floatArrayOf(1f, 2f, 3f, 4f), 2, 2)
            val b = Tensor.fromFloatArray(floatArrayOf(5f, 6f, 7f, 8f), 2, 2)
            val c = a.matmul(b)
            c.float32()
        }
        result.use {
            assertArrayEquals(longArrayOf(2, 2), it.shape)
            val data = it.toFloatArray()
            assertArrayEquals(floatArrayOf(19f, 22f, 43f, 50f), data, 1e-4f)
        }
    }

    @Test
    fun `test CUDA BF16 matmul, SDPA, and comfy-aimdo init`() {
        assertTrue(TorchRuntime.cudaAvailable, "CUDA should be available on RTX 4070 SUPER")
        val name = TorchRuntime.deviceName(0)
        println("Detected CUDA device: $name")
        assertTrue(name.contains("RTX") || name.contains("NVIDIA"))

        val aimdoOk = AimdoManager.init(0)
        println("comfy-aimdo initialized: $aimdoOk, vram usage=${AimdoManager.totalVramUsageBytes()}")
        assertTrue(aimdoOk, "comfy-aimdo should initialize against local aimdo.so")

        val out = tensorScope {
            val dev = Device.CUDA(0)
            val q = Tensor.randn(longArrayOf(1, 8, 16, 64), seed = 42L, dtype = DType.BFLOAT16, device = dev)
            val k = Tensor.randn(longArrayOf(1, 8, 16, 64), seed = 43L, dtype = DType.BFLOAT16, device = dev)
            val v = Tensor.randn(longArrayOf(1, 8, 16, 64), seed = 44L, dtype = DType.BFLOAT16, device = dev)
            Tensor.sdpa(q, k, v).float32().cpu()
        }
        out.use {
            assertArrayEquals(longArrayOf(1, 8, 16, 64), it.shape)
            val arr = it.toFloatArray()
            assertTrue(arr.all { v -> v.isFinite() })
        }
    }

    @Test
    fun `test fused CUDA INT8 ConvRot linear accuracy and speed vs BF16`() {
        if (!TorchRuntime.cudaAvailable) return
        val cuda = Device.CUDA(0)

        for (m in listOf(1L, 2L, 64L)) {
            val k = 2048L
            val n = 512L
            val (gpuVals, cpuVals) = tensorScope {
                val xCpu = Tensor.randn(longArrayOf(m, k), seed = 100L + m, dtype = DType.FLOAT32, device = Device.CPU)
                val wF = Tensor.randn(longArrayOf(n, k), seed = 200L + m, dtype = DType.FLOAT32, device = Device.CPU)
                val qWCpu = (wF * 30.0).round().clamp(-127.0, 127.0).to(dtype = DType.INT8)
                val wScaleCpu = (Tensor.randn(longArrayOf(n), seed = 300L + m, dtype = DType.FLOAT32, device = Device.CPU).abs() * 0.01 + 0.001)
                val biasCpu = Tensor.randn(longArrayOf(n), seed = 400L + m, dtype = DType.FLOAT32, device = Device.CPU) * 0.1

                val ref = xCpu.int8Linear(qWCpu, wScaleCpu, biasCpu, convrot = true, convrotGroupSize = 256, outDtype = DType.FLOAT32)
                val gpu = xCpu.to(device = cuda).int8Linear(
                    qWCpu.to(device = cuda),
                    wScaleCpu.to(device = cuda),
                    biasCpu.to(device = cuda),
                    convrot = true,
                    convrotGroupSize = 256,
                    outDtype = DType.FLOAT32,
                ).cpu()
                gpu.toFloatArray() to ref.toFloatArray()
            }
            var maxDiff = 0f
            var sumSq = 0.0
            for (i in gpuVals.indices) {
                val d = kotlin.math.abs(gpuVals[i] - cpuVals[i])
                if (d > maxDiff) maxDiff = d
                sumSq += d * d
            }
            val rmse = kotlin.math.sqrt(sumSq / gpuVals.size)
            println("Fused CUDA ConvRot INT8 M=$m: maxDiff=$maxDiff, rmse=$rmse")
            assertTrue(rmse < 1e-3, "Fused CUDA ConvRot M=$m RMSE too high: $rmse (maxDiff=$maxDiff)")
        }

        // Micro-benchmark M=4096, K=2048, N=8192 (Anima 1024x1024 FFN up-projection)
        tensorScope {
            val m = 4096L; val k = 2048L; val n = 8192L
            val x = Tensor.randn(longArrayOf(m, k), seed = 7L, dtype = DType.BFLOAT16, device = cuda)
            val wBf16 = Tensor.randn(longArrayOf(n, k), seed = 8L, dtype = DType.BFLOAT16, device = cuda)
            val qW = (Tensor.randn(longArrayOf(n, k), seed = 9L, dtype = DType.FLOAT32, device = cuda) * 30.0).round().clamp(-127.0, 127.0).to(dtype = DType.INT8)
            val wScale = Tensor.ones(n, dtype = DType.FLOAT32, device = cuda) * 0.01

            // Warmup
            repeat(5) {
                x.linear(wBf16).close()
                x.int8Linear(qW, wScale, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16).close()
            }
            TorchRuntime.synchronize()

            val iters = 30
            val t0 = System.nanoTime()
            repeat(iters) { x.linear(wBf16).close() }
            TorchRuntime.synchronize()
            val bf16Ms = (System.nanoTime() - t0) / 1e6 / iters

            val t1 = System.nanoTime()
            repeat(iters) { x.int8Linear(qW, wScale, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16).close() }
            TorchRuntime.synchronize()
            val int8Ms = (System.nanoTime() - t1) / 1e6 / iters

            println("Microbench [4096x2048x8192]: BF16=%.3f ms, INT8-ConvRot=%.3f ms (speedup=%.2fx)".format(bf16Ms, int8Ms, bf16Ms / int8Ms))
        }
    }

    @Test
    fun `test Comfy Kitchen native INT8 attention via dlopen accuracy and speed`() {
        if (!TorchRuntime.cudaAvailable) return
        assertTrue(TorchRuntime.int8AttentionAvailable, "comfy_kitchen native INT8 attention should load via dlopen")
        val cuda = Device.CUDA(0)

        val (refVals, int8Vals) = tensorScope {
            val q = Tensor.randn(longArrayOf(1, 16, 1024, 128), seed = 11L, dtype = DType.BFLOAT16, device = cuda)
            val k = Tensor.randn(longArrayOf(1, 16, 1024, 128), seed = 12L, dtype = DType.BFLOAT16, device = cuda)
            val v = Tensor.randn(longArrayOf(1, 16, 1024, 128), seed = 13L, dtype = DType.BFLOAT16, device = cuda)

            val ref = Tensor.sdpa(q, k, v).float32().cpu()
            val int8Out = AttentionContext.withBackend(AttentionBackend.COMFY_KITCHEN_INT8) {
                Tensor.sdpa(q, k, v).float32().cpu()
            }
            ref.toFloatArray() to int8Out.toFloatArray()
        }
        var sumSq = 0.0
        for (i in refVals.indices) {
            val d = (refVals[i] - int8Vals[i]).toDouble()
            sumSq += d * d
        }
        val rmse = kotlin.math.sqrt(sumSq / refVals.size)
        println("Comfy Kitchen INT8 attention [1, 16, 1024, 128]: rmse=$rmse")
        assertTrue(rmse < 0.05, "INT8 attention RMSE too high: $rmse")

        // Micro-benchmark Anima 1024x1024 self-attention [2, 16, 4096, 128]
        tensorScope {
            val q = Tensor.randn(longArrayOf(2, 16, 4096, 128), seed = 21L, dtype = DType.BFLOAT16, device = cuda)
            val k = Tensor.randn(longArrayOf(2, 16, 4096, 128), seed = 22L, dtype = DType.BFLOAT16, device = cuda)
            val v = Tensor.randn(longArrayOf(2, 16, 4096, 128), seed = 23L, dtype = DType.BFLOAT16, device = cuda)

            repeat(5) {
                Tensor.sdpa(q, k, v).close()
                Tensor.int8Sdpa(q, k, v).close()
            }
            TorchRuntime.synchronize()

            val iters = 20
            val t0 = System.nanoTime()
            repeat(iters) { Tensor.sdpa(q, k, v).close() }
            TorchRuntime.synchronize()
            val sdpaMs = (System.nanoTime() - t0) / 1e6 / iters

            val t1 = System.nanoTime()
            repeat(iters) { Tensor.int8Sdpa(q, k, v).close() }
            TorchRuntime.synchronize()
            val int8Ms = (System.nanoTime() - t1) / 1e6 / iters

            println("Attention Microbench [2, 16, 4096, 128]: PyTorch SDPA=%.3f ms, ComfyKitchen INT8=%.3f ms (speedup=%.2fx)".format(sdpaMs, int8Ms, sdpaMs / int8Ms))
        }
    }

    @Test
    fun `test fused RMSNorm+RoPE, AdaLN, GELU+INT8, and multi-output INT8 parity`() {
        if (!TorchRuntime.cudaAvailable) return
        val cuda = Device.CUDA(0)

        tensorScope {
            // 1. Fused rmsRopeSplitHalfQK vs separate rmsNorm + CPU RoPE
            val q = Tensor.randn(longArrayOf(2, 64, 16, 128), seed = 51L, dtype = DType.BFLOAT16, device = cuda)
            val k = Tensor.randn(longArrayOf(2, 64, 16, 128), seed = 52L, dtype = DType.BFLOAT16, device = cuda)
            val qw = Tensor.randn(longArrayOf(128), seed = 53L, dtype = DType.BFLOAT16, device = cuda)
            val kw = Tensor.randn(longArrayOf(128), seed = 54L, dtype = DType.BFLOAT16, device = cuda)
            val ang = Tensor.randn(longArrayOf(1, 64, 1, 64), seed = 55L, dtype = DType.FLOAT32, device = cuda)
            val c = ang.cos()
            val s = ang.sin()
            val rope = Tensor.stack(listOf(c, -s, s, c), dim = -1).reshape(1, 64, 1, 64, 2, 2).contiguous()

            val (fq, fk) = Tensor.rmsRopeSplitHalfQK(q, k, qw, kw, rope, 1e-6)
            val refQ = q.cpu().rmsNorm(qw.cpu(), 1e-6).applyRopeSplitHalf(rope.cpu()).float32().toFloatArray()
            val refK = k.cpu().rmsNorm(kw.cpu(), 1e-6).applyRopeSplitHalf(rope.cpu()).float32().toFloatArray()
            val gotQ = fq.float32().cpu().toFloatArray()
            val gotK = fk.float32().cpu().toFloatArray()
            val maxQ = refQ.indices.maxOf { kotlin.math.abs(refQ[it] - gotQ[it]) }
            val maxK = refK.indices.maxOf { kotlin.math.abs(refK[it] - gotK[it]) }
            val rmseQ = kotlin.math.sqrt(refQ.indices.sumOf { val d = (refQ[it] - gotQ[it]).toDouble(); d * d } / refQ.size)
            val rmseK = kotlin.math.sqrt(refK.indices.sumOf { val d = (refK[it] - gotK[it]).toDouble(); d * d } / refK.size)
            println("Fused rmsRopeSplitHalfQK parity: maxQ=$maxQ (rmse=$rmseQ), maxK=$maxK (rmse=$rmseK)")
            assertTrue(maxQ <= 0.1f && maxK <= 0.1f && rmseQ < 5e-3 && rmseK < 5e-3, "rmsRopeSplitHalfQK mismatch: maxQ=$maxQ (rmse=$rmseQ), maxK=$maxK (rmse=$rmseK)")

            // 2. Fused adaLayerNorm vs separate layerNorm * (1 + scale) + shift
            val x = Tensor.randn(longArrayOf(2, 1, 8, 8, 2048), seed = 61L, dtype = DType.BFLOAT16, device = cuda)
            val sc = Tensor.randn(longArrayOf(1, 1, 1, 1, 2048), seed = 62L, dtype = DType.BFLOAT16, device = cuda)
            val sh = Tensor.randn(longArrayOf(1, 1, 1, 1, 2048), seed = 63L, dtype = DType.BFLOAT16, device = cuda)
            val fusedLn = x.adaLayerNorm(sc, sh, 1e-6).float32().cpu().toFloatArray()
            val refLn = (x.layerNorm(longArrayOf(2048), eps = 1e-6) * (sc + 1.0) + sh).float32().cpu().toFloatArray()
            val maxLn = refLn.indices.maxOf { kotlin.math.abs(refLn[it] - fusedLn[it]) }
            println("Fused adaLayerNorm parity: maxDiff=$maxLn")
            assertTrue(maxLn < 0.15f, "adaLayerNorm mismatch: maxDiff=$maxLn")

            // 3. Fused GELU + int8LinearAct vs gelu + int8Linear, and int8LinearMulti vs separate calls
            val xm = Tensor.randn(longArrayOf(64, 2048), seed = 71L, dtype = DType.BFLOAT16, device = cuda)
            val qw1 = (Tensor.randn(longArrayOf(512, 2048), seed = 72L, dtype = DType.FLOAT32, device = cuda) * 30.0).round().clamp(-127.0, 127.0).to(dtype = DType.INT8)
            val qw2 = (Tensor.randn(longArrayOf(512, 2048), seed = 73L, dtype = DType.FLOAT32, device = cuda) * 30.0).round().clamp(-127.0, 127.0).to(dtype = DType.INT8)
            val ws1 = Tensor.ones(512, dtype = DType.FLOAT32, device = cuda) * 0.01
            val ws2 = Tensor.ones(512, dtype = DType.FLOAT32, device = cuda) * 0.02

            val actFused = xm.int8Linear(qw1, ws1, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16, inputAct = 1).float32().cpu().toFloatArray()
            val actRef = xm.gelu(approximate = false).int8Linear(qw1, ws1, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16).float32().cpu().toFloatArray()
            var actSq = 0.0
            var refSq = 0.0
            for (i in actFused.indices) {
                val d = (actFused[i] - actRef[i]).toDouble()
                actSq += d * d
                refSq += actRef[i].toDouble() * actRef[i].toDouble()
            }
            val actRelRmse = kotlin.math.sqrt(actSq / refSq.coerceAtLeast(1e-12))
            println("Fused GELU+int8Linear parity: relRmse=$actRelRmse")
            assertTrue(actRelRmse < 0.01, "Fused GELU+int8Linear relative RMSE too high: $actRelRmse")

            val multi = xm.int8LinearMulti(listOf(qw1, qw2), listOf(ws1, ws2), listOf(null, null), convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16)
            val sep1 = xm.int8Linear(qw1, ws1, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16).float32().cpu().toFloatArray()
            val sep2 = xm.int8Linear(qw2, ws2, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16).float32().cpu().toFloatArray()
            val m1 = multi[0].float32().cpu().toFloatArray()
            val m2 = multi[1].float32().cpu().toFloatArray()
            val maxM1 = sep1.indices.maxOf { kotlin.math.abs(sep1[it] - m1[it]) }
            val maxM2 = sep2.indices.maxOf { kotlin.math.abs(sep2[it] - m2[it]) }
            println("Shared-input int8LinearMulti parity: maxM1=$maxM1, maxM2=$maxM2")
            assertEquals(0f, maxM1, "int8LinearMulti[0] must be bit-exact vs single int8Linear")
            assertEquals(0f, maxM2, "int8LinearMulti[1] must be bit-exact vs single int8Linear")

            // 4. MOSS-Image fused adaRmsNorm, fused SiTU+ConvRot256 (inputAct=3), standalone strided SiTU, and strided Q/K RoPE
            val mx = Tensor.randn(longArrayOf(1, 64, 3072), seed = 81L, dtype = DType.BFLOAT16, device = cuda)
            val mw = Tensor.randn(longArrayOf(3072), seed = 82L, dtype = DType.BFLOAT16, device = cuda)
            val msc = Tensor.randn(longArrayOf(1, 1, 3072), seed = 83L, dtype = DType.BFLOAT16, device = cuda)
            val msh = Tensor.randn(longArrayOf(1, 1, 3072), seed = 84L, dtype = DType.BFLOAT16, device = cuda)
            val fusedRms = mx.adaRmsNorm(mw, msc, msh, 1e-6).float32().cpu().toFloatArray()
            val refRms = (mx.rmsNorm(mw, 1e-6) * (msc + 1.0) + msh).float32().cpu().toFloatArray()
            val maxRms = refRms.indices.maxOf { kotlin.math.abs(refRms[it] - fusedRms[it]) }
            println("Fused adaRmsNorm parity: maxDiff=$maxRms")
            assertTrue(maxRms < 0.25f, "adaRmsNorm mismatch: maxDiff=$maxRms")

            val upGate = Tensor.randn(longArrayOf(64, 4096), seed = 85L, dtype = DType.BFLOAT16, device = cuda)
            val (hHalf, gHalf) = upGate.chunk(2, dim = -1)
            val situFused = upGate.int8Linear(qw1, ws1, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16, inputAct = 3).float32().cpu().toFloatArray()
            val situRef = Tensor.situ(hHalf, gHalf).int8Linear(qw1, ws1, convrot = true, convrotGroupSize = 256, outDtype = DType.BFLOAT16).float32().cpu().toFloatArray()
            var sSq = 0.0; var sRefSq = 0.0
            for (i in situFused.indices) {
                val d = (situFused[i] - situRef[i]).toDouble()
                sSq += d * d
                sRefSq += situRef[i].toDouble() * situRef[i].toDouble()
            }
            val situRelRmse = kotlin.math.sqrt(sSq / sRefSq.coerceAtLeast(1e-12))
            println("Fused SiTU+int8Linear parity: relRmse=$situRelRmse")
            assertTrue(situRelRmse < 0.015, "Fused SiTU+int8Linear relRmse too high: $situRelRmse")

            // Strided Q/K out of packed [1, 64, 3*2048] QKV vs contiguous
            val packedQkv = Tensor.randn(longArrayOf(1, 64, 3 * 2048), seed = 86L, dtype = DType.BFLOAT16, device = cuda)
            val (pq, pk, _) = packedQkv.chunk(3, dim = -1)
            val (sq, sk) = Tensor.rmsRopeSplitHalfQK(pq.reshape(1, 64, 16, 128), pk.reshape(1, 64, 16, 128), qw, kw, rope, 1e-6)
            val (cq, ck) = Tensor.rmsRopeSplitHalfQK(pq.contiguous().reshape(1, 64, 16, 128), pk.contiguous().reshape(1, 64, 16, 128), qw, kw, rope, 1e-6)
            val diffSq = sq.float32().cpu().toFloatArray().zip(cq.float32().cpu().toFloatArray()).maxOf { kotlin.math.abs(it.first - it.second) }
            val diffSk = sk.float32().cpu().toFloatArray().zip(ck.float32().cpu().toFloatArray()).maxOf { kotlin.math.abs(it.first - it.second) }
            println("Strided QKV RMS+RoPE parity: diffQ=$diffSq, diffK=$diffSk")
            assertEquals(0f, diffSq, "Strided Q RMS+RoPE must be bit-exact vs contiguous")
            assertEquals(0f, diffSk, "Strided K RMS+RoPE must be bit-exact vs contiguous")
        }
    }

    @Test
    fun `test mmap safetensors loading on local Anima weights`() {
        val file = File(System.getProperty("user.home"), "ComfyUI/models/diffusion_models/anima-base-v1.0.safetensors")
        if (!file.isFile) return
        SafetensorsFile(file).use { st ->
            assertTrue("net.x_embedder.proj.1.weight" in st.keys)
            val t = st.loadTensor("net.x_embedder.proj.1.weight", device = Device.default(), dtype = DType.BFLOAT16)
            t.use {
                assertArrayEquals(longArrayOf(2048, 68), it.shape)
                assertEquals(DType.BFLOAT16, it.dtype)
            }
        }
    }
}
