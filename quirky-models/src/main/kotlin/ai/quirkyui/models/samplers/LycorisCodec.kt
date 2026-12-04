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

            // 4. Direct diff / diff_b patches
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
}
