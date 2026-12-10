package ai.quirkyui.models.flux2

import ai.quirkyui.torch.*
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sin

/**
 * Shared Flux-style interleaved-pair N-D Rotary Positional Embedding (RoPE)
 * and sinusoidal timestep embedding, matching ComfyUI `comfy/ldm/flux/math.py` and `layers.py`.
 *
 * Reused by Flux 2 Klein, Qwen-Image 2.1, and PiD (PixelDiT).
 */
object FluxRope {

    /**
     * Sinusoidal timestep embedding: `t_scaled = timeFactor * t`,
     * `freqs = exp(-ln(maxPeriod) * arange(0, dim/2) / (dim/2))`,
     * `cat([cos(t_scaled * freqs), sin(t_scaled * freqs)], dim=-1)`.
     */
    fun timestepEmbedding(
        t: FloatArray,
        dim: Int = 256,
        maxPeriod: Double = 10000.0,
        timeFactor: Double = 1000.0,
        device: Device,
        dtype: DType,
    ): Tensor = tensorScope {
        val batch = t.size
        val half = dim / 2
        val freqs = DoubleArray(half) { i ->
            exp(-ln(maxPeriod) * i.toDouble() / half.toDouble())
        }
        val out = FloatArray(batch * dim)
        for (b in 0 until batch) {
            val ts = t[b].toDouble() * timeFactor
            val base = b * dim
            for (i in 0 until half) {
                val arg = ts * freqs[i]
                out[base + i] = cos(arg).toFloat()
                out[base + half + i] = sin(arg).toFloat()
            }
        }
        Tensor.fromFloatArray(out, batch.toLong(), dim.toLong()).to(device = device, dtype = dtype)
    }

    /**
     * Computes interleaved-pair `(cos, sin)` tensors of shape `[1, 1, N, totalHalf]` in float32
     * for N-D position IDs `ids` of shape `[N][axesDim.size]`, matching ComfyUI `EmbedND` + `rope()`.
     *
     * For each axis `a` with dimension `d = axesDim[a]` (even):
     *   `omega[k] = 1.0 / theta^(2*k / d)` for `k in 0 until d/2`
     *   `angle = pos[n, a] * omega[k]`
     */
    fun computeNdCosSin(
        ids: Array<FloatArray>,
        axesDim: IntArray,
        theta: Double,
        device: Device,
    ): Pair<Tensor, Tensor> = tensorScope {
        val n = ids.size
        val totalHalf = axesDim.sum() / 2
        val cosArr = FloatArray(n * totalHalf)
        val sinArr = FloatArray(n * totalHalf)

        val omegas = Array(axesDim.size) { a ->
            val d = axesDim[a]
            val half = d / 2
            DoubleArray(half) { k ->
                1.0 / theta.pow((2.0 * k) / d.toDouble())
            }
        }

        for (i in 0 until n) {
            val row = ids[i]
            var off = i * totalHalf
            for (a in axesDim.indices) {
                val pos = row[a].toDouble()
                val om = omegas[a]
                for (k in om.indices) {
                    val angle = pos * om[k]
                    cosArr[off] = cos(angle).toFloat()
                    sinArr[off] = sin(angle).toFloat()
                    off++
                }
            }
        }

        val cosT = Tensor.fromFloatArray(cosArr, 1L, 1L, n.toLong(), totalHalf.toLong()).to(device)
        val sinT = Tensor.fromFloatArray(sinArr, 1L, 1L, n.toLong(), totalHalf.toLong()).to(device)
        Pair(keep(cosT), keep(sinT))
    }

    /**
     * Applies interleaved-pair 2D rotation `[[cos, -sin], [sin, cos]]` to `x` of shape `[B, H, N, D]`
     * using `cos` and `sin` of shape `[1, 1, N, D/2]` (float32).
     */
    fun applyInterleavedRope(x: Tensor, cos: Tensor, sin: Tensor): Tensor = tensorScope {
        val b = x.size(0)
        val h = x.size(1)
        val n = x.size(2)
        val d = x.size(3)
        val half = d / 2
        val xf = x.float32().reshape(b, h, n, half, 2)
        val x0 = xf.select(-1, 0) // [B, H, N, half]
        val x1 = xf.select(-1, 1) // [B, H, N, half]
        val y0 = tensorScope {
            val a = x0 * cos
            val c = x1 * sin
            a - c
        }
        val y1 = tensorScope {
            val a = x0 * sin
            val c = x1 * cos
            a + c
        }
        // Release FP32 input view before allocating stacked output (saves ~258 MiB peak at 1024x1024)
        x0.close(); x1.close(); xf.close()
        val stacked = Tensor.stack(listOf(y0, y1), dim = -1)
        y0.close(); y1.close()
        stacked.reshape(b, h, n, d).to(dtype = x.dtype)
    }
}
