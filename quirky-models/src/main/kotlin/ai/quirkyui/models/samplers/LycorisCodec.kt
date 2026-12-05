package ai.quirkyui.models.samplers

import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File
import kotlin.math.sqrt

/**
 * Unified LoRA / LyCORIS patch parser supporting:
 * - Standard LoRA (`lora_down`/`lora_up`, `lora_A`/`lora_B`) — 2D Linear & 4D Conv2d
 * - **DoRA** (`dora_scale` weight-decomposed rescaling)
 * - **LoHa** (Hadamard product `hada_w1_a/b`, `hada_w2_a/b`, optional Tucker `hada_t1/t2`)
 * - **LoKr** (Kronecker product `lokr_w1`/`lokr_w1_a+b`, `lokr_w2`/`lokr_w2_a+b`)
 * - **OFT / BOFT** (block-diagonal Cayley orthogonal fine-tuning `oft_blocks`/`oft_diag`)
 * - Direct weight/bias diff patches (`diff`, `diff_b`)
 */
object LycorisCodec {
    private val logger = LoggerFactory.getLogger(LycorisCodec::class.java)

    sealed class ParsedLayerPatch(val baseKey: String, val scale: Float) {
        class LowRank(
            baseKey: String,
            val down: Tensor,
            val up: Tensor,
            scale: Float,
            val doraScale: Tensor? = null,
        ) : ParsedLayerPatch(baseKey, scale)

        class DenseDelta(
            baseKey: String,
            val delta: Tensor,
            scale: Float,
            val doraScale: Tensor? = null,
            val isBias: Boolean = false,
        ) : ParsedLayerPatch(baseKey, scale)

        class Orthogonal(
            baseKey: String,
            val blocks: Tensor,
            val rescale: Tensor? = null,
            scale: Float,
        ) : ParsedLayerPatch(baseKey, scale)

        class GLora(
            baseKey: String,
            val a1: Tensor,
            val a2: Tensor,
            val b1: Tensor,
            val b2: Tensor,
            scale: Float,
        ) : ParsedLayerPatch(baseKey, scale)

        class Multiplicative(
            baseKey: String,
            val vector: Tensor,
            val onInput: Boolean = false,
            scale: Float,
        ) : ParsedLayerPatch(baseKey, scale)
    }

    /**
     * Parses all LoRA / LyCORIS layers from a `.safetensors` file on CPU.
     * Caller owns the returned CPU tensors (or transfers ownership into a [WeightStore]).
     */
    fun parseSafetensors(
        loraFile: File,
        strengthResolver: (baseKey: String) -> Float?,
    ): List<ParsedLayerPatch> {
        val patches = mutableListOf<ParsedLayerPatch>()
        SafetensorsFile(loraFile).use { st ->
            val keys = st.keys
            val handledBases = HashSet<String>()

            fun readAlpha(base: String, defaultRank: Double): Double {
                val ak = "$base.alpha"
                return if (ak in keys) {
                    st.loadTensor(ak, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false).use { it.itemDouble() }
                } else defaultRank
            }

            fun readDoraScale(base: String): Tensor? {
                val dk = "$base.dora_scale"
                return if (dk in keys) {
                    st.loadTensor(dk, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                } else null
            }

            // 1. Standard LoRA / DoRA (`lora_down`/`lora_up` and `lora_A`/`lora_B`)
            for (k in keys) {
                val (base, upKey) = when {
                    k.endsWith(".lora_down.weight") -> {
                        val b = k.removeSuffix(".lora_down.weight")
                        b to "$b.lora_up.weight"
                    }
                    k.endsWith(".lora_A.weight") -> {
                        val b = k.removeSuffix(".lora_A.weight")
                        b to "$b.lora_B.weight"
                    }
                    else -> continue
                }
                if (upKey !in keys || !handledBases.add(base)) continue
                val strength = strengthResolver(base) ?: continue
                if (strength == 0f) continue

                val down = st.loadTensor(k, device = Device.CPU, dtype = DType.BFLOAT16, autoTrack = false)
                val up = st.loadTensor(upKey, device = Device.CPU, dtype = DType.BFLOAT16, autoTrack = false)
                val rank = down.size(0).toDouble().coerceAtLeast(1.0)
                val alpha = readAlpha(base, rank)
                val scale = ((alpha / rank) * strength).toFloat()
                val dora = readDoraScale(base)
                patches.add(ParsedLayerPatch.LowRank(base, down, up, scale, dora))
            }

            // 2. LoHa (Hadamard product: (w1_a @ w1_b) * (w2_a @ w2_b))
            for (k in keys) {
                if (!k.endsWith(".hada_w1_a")) continue
                val base = k.removeSuffix(".hada_w1_a")
                if (!handledBases.add(base)) continue
                val w1bKey = "$base.hada_w1_b"
                val w2aKey = "$base.hada_w2_a"
                val w2bKey = "$base.hada_w2_b"
                if (w1bKey !in keys || w2aKey !in keys || w2bKey !in keys) continue
                val strength = strengthResolver(base) ?: continue
                if (strength == 0f) continue

                val dora = readDoraScale(base)
                val delta = untrackedScope {
                    tensorScope {
                        val w1a = st.loadTensor(k, Device.CPU, DType.FLOAT32, autoTrack = true)
                        val w1b = st.loadTensor(w1bKey, Device.CPU, DType.FLOAT32, autoTrack = true)
                        val w2a = st.loadTensor(w2aKey, Device.CPU, DType.FLOAT32, autoTrack = true)
                        val w2b = st.loadTensor(w2bKey, Device.CPU, DType.FLOAT32, autoTrack = true)
                        val rank = w1b.size(0).toDouble().coerceAtLeast(1.0)
                        val alpha = readAlpha(base, rank)
                        val scale = ((alpha / rank) * strength).toFloat()

                        val m1 = if ("$base.hada_t1" in keys) {
                            val t1 = st.loadTensor("$base.hada_t1", Device.CPU, DType.FLOAT32, autoTrack = true)
                            reconstructTucker(t1, w1a, w1b)
                        } else {
                            w1a.matmul(w1b)
                        }
                        val m2 = if ("$base.hada_t2" in keys) {
                            val t2 = st.loadTensor("$base.hada_t2", Device.CPU, DType.FLOAT32, autoTrack = true)
                            reconstructTucker(t2, w2a, w2b)
                        } else {
                            w2a.matmul(w2b)
                        }
                        val prod = (m1 * m2).to(DType.BFLOAT16)
                        keep(prod)
                        prod to scale
                    }
                }
                patches.add(ParsedLayerPatch.DenseDelta(base, delta.first, delta.second, dora))
            }

            // 3. LoKr (Kronecker product: kron(w1, w2))
            for (k in keys) {
                val base = when {
                    k.endsWith(".lokr_w1") -> k.removeSuffix(".lokr_w1")
                    k.endsWith(".lokr_w1_a") -> k.removeSuffix(".lokr_w1_a")
                    else -> continue
                }
                if (!handledBases.add(base)) continue
                val strength = strengthResolver(base) ?: continue
                if (strength == 0f) continue

                val dora = readDoraScale(base)
                val built = untrackedScope {
                    tensorScope {
                        var rank = 1.0
                        val w1 = if ("$base.lokr_w1" in keys) {
                            st.loadTensor("$base.lokr_w1", Device.CPU, DType.FLOAT32, autoTrack = true)
                        } else if ("$base.lokr_w1_a" in keys && "$base.lokr_w1_b" in keys) {
                            val a = st.loadTensor("$base.lokr_w1_a", Device.CPU, DType.FLOAT32, autoTrack = true)
                            val b = st.loadTensor("$base.lokr_w1_b", Device.CPU, DType.FLOAT32, autoTrack = true)
                            rank = b.size(0).toDouble().coerceAtLeast(1.0)
                            a.matmul(b)
                        } else return@tensorScope null

                        val w2 = if ("$base.lokr_w2" in keys) {
                            st.loadTensor("$base.lokr_w2", Device.CPU, DType.FLOAT32, autoTrack = true)
                        } else if ("$base.lokr_w2_a" in keys && "$base.lokr_w2_b" in keys) {
                            val a = st.loadTensor("$base.lokr_w2_a", Device.CPU, DType.FLOAT32, autoTrack = true)
                            val b = st.loadTensor("$base.lokr_w2_b", Device.CPU, DType.FLOAT32, autoTrack = true)
                            rank = b.size(0).toDouble().coerceAtLeast(1.0)
                            if ("$base.lokr_t2" in keys) {
                                val t2 = st.loadTensor("$base.lokr_t2", Device.CPU, DType.FLOAT32, autoTrack = true)
                                reconstructTucker(t2, a, b)
                            } else {
                                a.matmul(b)
                            }
                        } else return@tensorScope null

                        val alpha = readAlpha(base, rank)
                        val scale = ((alpha / rank) * strength).toFloat()
                        val kron = kronecker2d(w1, w2).to(DType.BFLOAT16)
                        keep(kron)
                        kron to scale
                    }
                }
                if (built != null) {
                    patches.add(ParsedLayerPatch.DenseDelta(base, built.first, built.second, dora))
                } else {
                    dora?.close()
                }
            }

            // 4. OFT / BOFT (block-diagonal Cayley orthogonal fine-tuning: oft_blocks / oft_diag)
            for (k in keys) {
                val base = when {
                    k.endsWith(".oft_blocks") -> k.removeSuffix(".oft_blocks")
                    k.endsWith(".oft_diag") -> k.removeSuffix(".oft_diag")
                    else -> continue
                }
                if (!handledBases.add(base)) continue
                val strength = strengthResolver(base) ?: continue
                if (strength == 0f) continue
                val blocks = st.loadTensor(k, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                val rescaleKey = "$base.rescale"
                val rescale = if (rescaleKey in keys) {
                    st.loadTensor(rescaleKey, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                } else null
                patches.add(ParsedLayerPatch.Orthogonal(base, blocks, rescale, strength))
            }

            // 5. GLoRA (a1.weight, a2.weight, b1.weight, b2.weight)
            for (k in keys) {
                if (!k.endsWith(".a1.weight")) continue
                val base = k.removeSuffix(".a1.weight")
                val a2Key = "$base.a2.weight"
                val b1Key = "$base.b1.weight"
                val b2Key = "$base.b2.weight"
                if (a2Key !in keys || b1Key !in keys || b2Key !in keys) continue
                if (!handledBases.add(base)) continue
                val strength = strengthResolver(base) ?: continue
                if (strength == 0f) continue
                val a1 = st.loadTensor(k, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                val a2 = st.loadTensor(a2Key, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                val b1 = st.loadTensor(b1Key, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                val b2 = st.loadTensor(b2Key, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                val rank = a1.size(0).toDouble().coerceAtLeast(1.0)
                val alpha = readAlpha(base, rank)
                val scale = ((alpha / rank) * strength).toFloat()
                patches.add(ParsedLayerPatch.GLora(base, a1, a2, b1, b2, scale))
            }

            // 6. IA3 (multiplicative scaling vector: `.weight` + `.on_input`)
            for (k in keys) {
                if (!k.endsWith(".on_input")) continue
                val base = k.removeSuffix(".on_input")
                val wKey = "$base.weight"
                if (wKey !in keys || !handledBases.add(base)) continue
                val strength = strengthResolver(base) ?: continue
                if (strength == 0f) continue
                val onInput = st.loadTensor(k, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false).use {
                    it.itemDouble() != 0.0
                }
                val vec = st.loadTensor(wKey, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                patches.add(ParsedLayerPatch.Multiplicative(base, vec, onInput, strength))
            }

            // 7. Direct diff / diff_b patches
            for (k in keys) {
                when {
                    k.endsWith(".diff") -> {
                        val base = k.removeSuffix(".diff")
                        if (!handledBases.add("$base#diff")) continue
                        val strength = strengthResolver(base) ?: continue
                        if (strength == 0f) continue
                        val diff = st.loadTensor(k, Device.CPU, DType.BFLOAT16, autoTrack = false)
                        patches.add(ParsedLayerPatch.DenseDelta(base, diff, strength, isBias = false))
                    }
                    k.endsWith(".diff_b") -> {
                        val base = k.removeSuffix(".diff_b")
                        if (!handledBases.add("$base#diff_b")) continue
                        val strength = strengthResolver(base) ?: continue
                        if (strength == 0f) continue
                        val diffB = st.loadTensor(k, Device.CPU, DType.BFLOAT16, autoTrack = false)
                        patches.add(ParsedLayerPatch.DenseDelta(base, diffB, strength, isBias = true))
                    }
                }
            }
        }
        return patches
    }

    /** Reconstructs 4D Conv Tucker factorization `t [r1, r2, kH, kW]`, `wa [r1, out]`, `wb [r2, in]`. */
    private fun reconstructTucker(t: Tensor, wa: Tensor, wb: Tensor): Tensor {
        val r1 = t.size(0)
        val r2 = t.size(1)
        val kh = t.size(2)
        val kw = t.size(3)
        // wa is [r1, out] or [out, r1]; handle standard LyCORIS [r1, out] and [r2, in]
        val wa2 = if (wa.size(0) == r1) wa.transpose(0, 1) else wa // [out, r1]
        val wb2 = if (wb.size(0) == r2) wb.transpose(0, 1) else wb // [in, r2]
        val outDim = wa2.size(0)
        val inDim = wb2.size(0)
        // Step 1: wa2 [out, r1] @ t.reshape(r1, r2*kh*kw) -> [out, r2, kh*kw]
        val step1 = wa2.matmul(t.reshape(r1, r2 * kh * kw)).reshape(outDim, r2, kh * kw)
        // Step 2: contract r2 with wb2 [in, r2] -> [out, in, kh, kw]
        val step2 = step1.transpose(1, 2).reshape(outDim * kh * kw, r2).matmul(wb2.transpose(0, 1))
        return step2.reshape(outDim, kh * kw, inDim).transpose(1, 2).contiguous().reshape(outDim, inDim, kh, kw)
    }

    /** Exact Kronecker product `kron(a, b)` for 2D (or 4D b) tensors. */
    private fun kronecker2d(a: Tensor, b: Tensor): Tensor {
        val a0 = a.size(0); val a1 = a.size(1)
        return if (b.ndim == 2) {
            val b0 = b.size(0); val b1 = b.size(1)
            val prod = a.reshape(a0, 1, a1, 1) * b.reshape(1, b0, 1, b1)
            prod.reshape(a0 * b0, a1 * b1).contiguous()
        } else if (b.ndim == 4) {
            val b0 = b.size(0); val b1 = b.size(1); val kh = b.size(2); val kw = b.size(3)
            val prod = a.reshape(a0, 1, a1, 1, 1, 1) * b.reshape(1, b0, 1, b1, kh, kw)
            prod.reshape(a0 * b0, a1 * b1, kh, kw).contiguous()
        } else {
            val b2 = b.reshape(b.size(0), -1)
            val b0 = b2.size(0); val b1 = b2.size(1)
            (a.reshape(a0, 1, a1, 1) * b2.reshape(1, b0, 1, b1)).reshape(a0 * b0, a1 * b1).contiguous()
        }
    }

    /**
     * Applies DoRA (Weight-Decomposed Low-Rank Adaptation) rescaling onto a merged dense weight:
     * `W_dora = dora_scale * (W_merged / ||W_merged||_row)` (matching ComfyUI `weight_decompose`).
     */
    fun applyDoraRescale(mergedWeight: Tensor, doraScale: Tensor): Tensor = tensorScope {
        val origDtype = mergedWeight.dtype
        val w32 = mergedWeight.float32()
        val flat = w32.reshape(w32.size(0), -1)
        val norm = ((flat * flat).sum(longArrayOf(-1), keepDim = true) + 1e-12).sqrt() // [out, 1]
        val scale = doraScale.to(device = w32.device, dtype = DType.FLOAT32).reshape(w32.size(0), 1)
        val rescaled = (flat * (scale / norm)).reshape(*w32.shape).to(origDtype)
        keep(rescaled)
        rescaled
    }

    /**
     * Applies OFT / BOFT block-diagonal Cayley orthogonal rotation onto a dense weight matrix:
     * `R_i = (I + Q_i)(I - Q_i)^{-1}` where `Q_i = (B_i - B_i^T) / 2` (skew-symmetric).
     * Supports both 3D OFT `[num_blocks, r, r]` and 4D BOFT `[boft_m, num_blocks, r, r]`.
     */
    fun applyOrthogonal(
        baseWeight: Tensor,
        blocks: Tensor,
        rescale: Tensor? = null,
        strength: Float = 1f,
    ): Tensor = tensorScope {
        val origDtype = baseWeight.dtype
        val origDevice = baseWeight.device
        val origShape = baseWeight.shape
        val outDim = origShape[0].toInt()
        val wCpu = baseWeight.to(Device.CPU, DType.FLOAT32).also { track(it) }
        val flat = wCpu.reshape(outDim.toLong(), -1L).also { track(it) }
        val inDim = flat.size(1).toInt()
        val wArr = flat.toFloatArray()

        val bCpu = blocks.to(Device.CPU, DType.FLOAT32).also { track(it) }
        val bShape = bCpu.shape
        val bArr = bCpu.toFloatArray()

        val factorList: List<Pair<Int, FloatArray>> = when (bShape.size) {
            3 -> listOf(bShape[0].toInt() to bArr) // [numBlocks, r, r]
            4 -> {
                val m = bShape[0].toInt()
                val nb = bShape[1].toInt()
                val r = bShape[2].toInt()
                val stride = nb * r * r
                (0 until m).map { fi ->
                    nb to bArr.copyOfRange(fi * stride, (fi + 1) * stride)
                }
            }
            else -> return@tensorScope keep(baseWeight.clone())
        }
        val r = bShape.last().toInt()
        var cur = wArr.copyOf()

        for ((numBlocks, fArr) in factorList) {
            val expectedDim = numBlocks * r
            if (expectedDim != outDim || r <= 0) continue
            val next = FloatArray(cur.size)
            for (bi in 0 until numBlocks) {
                val off = bi * r * r
                // Compute skew-symmetric Q = (B - B^T) / 2 and Cayley transform R = (I + Q)(I - Q)^{-1}
                val q = Array(r) { i ->
                    DoubleArray(r) { j ->
                        0.5 * (fArr[off + i * r + j].toDouble() - fArr[off + j * r + i].toDouble())
                    }
                }
                val iMinusQ = Array(r) { i -> DoubleArray(r) { j -> (if (i == j) 1.0 else 0.0) - q[i][j] } }
                val inv = invertSmallMatrix(iMinusQ)
                val rot = Array(r) { i ->
                    DoubleArray(r) { j ->
                        var s = 0.0
                        for (k in 0 until r) {
                            val ipq = (if (i == k) 1.0 else 0.0) + q[i][k]
                            s += ipq * inv[k][j]
                        }
                        // Interpolate with identity by strength
                        val id = if (i == j) 1.0 else 0.0
                        id + (s - id) * strength.toDouble()
                    }
                }
                // Apply R_bi [r, r] to rows [bi*r .. (bi+1)*r) of cur [outDim, inDim]
                val rowBase = bi * r
                for (i in 0 until r) {
                    val dstRow = (rowBase + i) * inDim
                    for (k in 0 until r) {
                        val rk = rot[i][k].toFloat()
                        val srcRow = (rowBase + k) * inDim
                        for (c in 0 until inDim) {
                            next[dstRow + c] += rk * cur[srcRow + c]
                        }
                    }
                }
            }
            cur = next
        }

        if (rescale != null) {
            val rs = rescale.to(Device.CPU, DType.FLOAT32).also { track(it) }.toFloatArray()
            if (rs.size == outDim) {
                for (row in 0 until outDim) {
                    val factor = 1f + (rs[row] - 1f) * strength
                    val base = row * inDim
                    for (c in 0 until inDim) cur[base + c] *= factor
                }
            }
        }

        val outCpu = Tensor.fromFloatArray(cur, *origShape).also { track(it) }
        keep(outCpu.to(device = origDevice, dtype = origDtype))
    }

    /**
     * Applies GLoRA weight patch: `W' = W + scale * (W @ (a2 @ a1) + (b2 @ b1))`.
     */
    fun applyGLora(
        baseWeight: Tensor,
        a1: Tensor,
        a2: Tensor,
        b1: Tensor,
        b2: Tensor,
        scale: Float,
    ): Tensor = tensorScope {
        val origDtype = baseWeight.dtype
        val origDevice = baseWeight.device
        val origShape = baseWeight.shape
        val w32 = baseWeight.to(origDevice, DType.FLOAT32).also { track(it) }
        val w2d = w32.reshape(origShape[0], -1L).also { track(it) }
        val a1d = a1.to(origDevice, DType.FLOAT32).also { track(it) }
        val a2d = a2.to(origDevice, DType.FLOAT32).also { track(it) }
        val b1d = b1.to(origDevice, DType.FLOAT32).also { track(it) }
        val b2d = b2.to(origDevice, DType.FLOAT32).also { track(it) }

        val aMat = a2d.matmul(a1d).also { track(it) }
        val bMat = b2d.matmul(b1d).also { track(it) }
        val delta = ((w2d.matmul(aMat) + bMat) * scale.toDouble()).also { track(it) }
        val merged = (w2d + delta).reshape(*origShape).to(origDtype)
        keep(merged)
    }

    /**
     * Applies IA3 multiplicative scaling: `W' = W * (1 + scale * v)`.
     */
    fun applyIa3(
        baseWeight: Tensor,
        vector: Tensor,
        onInput: Boolean,
        scale: Float,
    ): Tensor = tensorScope {
        val origDtype = baseWeight.dtype
        val origDevice = baseWeight.device
        val w32 = baseWeight.to(origDevice, DType.FLOAT32).also { track(it) }
        val v32 = vector.to(origDevice, DType.FLOAT32).also { track(it) }
        val mult = if (onInput) {
            val shape = LongArray(w32.ndim) { d -> if (d == 1) v32.numel else 1L }
            ((v32.reshape(*shape) * scale.toDouble()) + 1.0).also { track(it) }
        } else {
            val shape = LongArray(w32.ndim) { d -> if (d == 0) v32.numel else 1L }
            ((v32.reshape(*shape) * scale.toDouble()) + 1.0).also { track(it) }
        }
        keep((w32 * mult).to(origDtype))
    }

    private fun invertSmallMatrix(a: Array<DoubleArray>): Array<DoubleArray> {
        val n = a.size
        val aug = Array(n) { i ->
            DoubleArray(2 * n) { j ->
                if (j < n) a[i][j] else if (j - n == i) 1.0 else 0.0
            }
        }
        for (col in 0 until n) {
            var pivot = col
            for (r in col + 1 until n) {
                if (kotlin.math.abs(aug[r][col]) > kotlin.math.abs(aug[pivot][col])) pivot = r
            }
            if (pivot != col) {
                val tmp = aug[col]; aug[col] = aug[pivot]; aug[pivot] = tmp
            }
            val diag = aug[col][col].let { if (kotlin.math.abs(it) < 1e-12) 1e-12 else it }
            for (j in 0 until 2 * n) aug[col][j] /= diag
            for (r in 0 until n) {
                if (r == col) continue
                val f = aug[r][col]
                for (j in 0 until 2 * n) aug[r][j] -= f * aug[col][j]
            }
        }
        return Array(n) { i -> DoubleArray(n) { j -> aug[i][j + n] } }
    }
}
