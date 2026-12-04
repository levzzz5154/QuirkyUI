package ai.quirkyui.models.moss

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.TextEncoderModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.tokenizers.Qwen35Tokenizer
import ai.quirkyui.torch.*
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch Qwen3.5-9B Text Encoder for MOSS-Image (`qwen3.5_9b_int8_convrot.safetensors`).
 *
 * Hybrid Architecture (32 layers):
 * - 24 GatedDeltaNet linear-attention layers (`(i + 1) % 4 != 0`) using native C++ `chunkGatedDeltaRule`
 * - 8 GatedAttention full-attention layers (`(i + 1) % 4 == 0`) with partial RoPE (rotary_dim=64, theta=1e7) + sigmoid output gate
 * - Full INT8 W8A8 ConvRot hardware TensorCore GEMM + sparse INT8 embedding lookup
 * - Automatic `comfy-aimdo` VBAR per-layer streaming on 12 GB VRAM!
 */
class Qwen35MossTextEncoder(
    val weights: WeightStore,
    val tokenizer: Qwen35Tokenizer = Qwen35Tokenizer(),
    val numLayers: Int = 32,
    val hiddenSize: Int = 4096,
    val numHeads: Int = 16,
    val numKvHeads: Int = 4,
    val headDim: Int = 256,
    val rotaryDim: Int = 64,
    val linearNumKeyHeads: Int = 16,
    val linearNumValueHeads: Int = 32,
    val linearHeadDim: Int = 128,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "MOSS Qwen3.5-9B INT8-ConvRot",
) : TextEncoderModel {

    override val weightStore: WeightStore get() = weights

    private val rmsEps = 1e-6
    private val ropeTheta = 10_000_000.0
    private val keyDim = linearNumKeyHeads * linearHeadDim // 2048
    private val valueDim = linearNumValueHeads * linearHeadDim // 4096

    /** Qwen3.5 RMSNorm uses `weight + 1.0` (`rms_norm_add = true`). */
    private fun rmsNormAdd1(x: Tensor, weightKey: String, device: Device): Tensor = tensorScope {
        val w = weights.weight(weightKey, device, computeDtype) + 1.0
        x.rmsNorm(w, rmsEps)
    }

    private fun computePartialRopeCosSin(seqLen: Int, device: Device): Pair<Tensor, Tensor> = tensorScope {
        val half = rotaryDim / 2 // 32
        val invFreq = FloatArray(half) { i ->
            (1.0 / ropeTheta.pow((2.0 * i) / rotaryDim.toDouble())).toFloat()
        }
        val pos = Tensor.arange(seqLen.toLong(), dtype = DType.FLOAT32, device = device).unsqueeze(1)
        val freq = Tensor.fromFloatArray(invFreq, 1L, half.toLong()).to(device)
        val angles = pos * freq
        val emb = Tensor.cat(listOf(angles, angles), dim = -1)
        Pair(
            emb.cos().unsqueeze(0).unsqueeze(0).to(dtype = computeDtype),
            emb.sin().unsqueeze(0).unsqueeze(0).to(dtype = computeDtype),
        )
    }

    private fun applyPartialRope(x: Tensor, cos: Tensor, sin: Tensor): Tensor = tensorScope {
        val r = rotaryDim.toLong()
        val xRot = x.slice(-1, 0, r)
        val xPass = x.slice(-1, r, headDim.toLong())
        val half = r / 2
        val x1 = xRot.slice(-1, 0, half)
        val x2 = xRot.slice(-1, half, r)
        val rotated = xRot * cos + Tensor.cat(listOf(-x2, x1), dim = -1) * sin
        Tensor.cat(listOf(rotated, xPass), dim = -1)
    }

    private fun runGatedDeltaNet(lp: String, h: Tensor, seqLen: Int, device: Device): Tensor = tensorScope {
        val ap = "$lp.linear_attn"
        val proj = weights.linear("$ap.in_proj_qkv", h, device, computeDtype) // [1, L, 8192]
        val z = weights.linear("$ap.in_proj_z", h, device, computeDtype)      // [1, L, 4096]
        val a = weights.linear("$ap.in_proj_a", h, device, computeDtype)      // [1, L, 32]
        val b = weights.linear("$ap.in_proj_b", h, device, computeDtype)      // [1, L, 32]

        // Causal depthwise Conv1d (kernel=4, padding=3, groups=8192) -> slice :seqLen -> SiLU
        val convW = weights.weight("$ap.conv1d.weight", device, computeDtype)
        val convDim = (keyDim * 2 + valueDim)
        val convOut = proj.transpose(1, 2)
            .conv1d(convW, padding = 3, groups = convDim)
            .slice(2, 0, seqLen.toLong())
            .silu()
            .transpose(1, 2)

        val qRaw = convOut.slice(-1, 0, keyDim.toLong())
            .reshape(1, seqLen.toLong(), linearNumKeyHeads.toLong(), linearHeadDim.toLong())
        val kRaw = convOut.slice(-1, keyDim.toLong(), (keyDim * 2).toLong())
            .reshape(1, seqLen.toLong(), linearNumKeyHeads.toLong(), linearHeadDim.toLong())
        val v = convOut.slice(-1, (keyDim * 2).toLong(), convDim.toLong())
            .reshape(1, seqLen.toLong(), linearNumValueHeads.toLong(), linearHeadDim.toLong())

        val rep = (linearNumValueHeads / linearNumKeyHeads).toLong()
        val q = if (rep > 1L) qRaw.repeatInterleave(rep, dim = 2) else qRaw
        val k = if (rep > 1L) kRaw.repeatInterleave(rep, dim = 2) else kRaw

        val aLog = weights.weight("$ap.A_log", device, DType.FLOAT32)
        val dtBias = weights.weight("$ap.dt_bias", device, DType.FLOAT32)
        val gDecay = -aLog.exp()
        val g = gDecay * (a.float32() + dtBias).softplus()
        val beta = b.sigmoid()

        val core = Tensor.chunkGatedDeltaRule(q, k, v, g, beta, chunkSize = 64) // [1, L, 32, 128]
        // RMSNormGated: standard RMSNorm (add=False!) * SiLU(z)
        val normW = weights.weight("$ap.norm.weight", device, computeDtype)
        val normed = core.reshape(-1, linearHeadDim.toLong()).rmsNorm(normW, rmsEps) *
            z.reshape(-1, linearHeadDim.toLong()).silu()
        weights.linear("$ap.out_proj", normed.reshape(1, seqLen.toLong(), valueDim.toLong()), device, computeDtype)
    }

    private fun runGatedAttention(lp: String, h: Tensor, seqLen: Int, cos: Tensor, sin: Tensor, device: Device): Tensor = tensorScope {
        val ap = "$lp.self_attn"
        val innerSize = numHeads.toLong() * headDim.toLong()
        val qg = weights.linear("$ap.q_proj", h, device, computeDtype)
            .reshape(1, seqLen.toLong(), numHeads.toLong(), (headDim * 2).toLong())
        val qRaw = qg.slice(-1, 0, headDim.toLong())
        val gate = qg.slice(-1, headDim.toLong(), (headDim * 2).toLong()).reshape(1, seqLen.toLong(), innerSize)

        val kRaw = weights.linear("$ap.k_proj", h, device, computeDtype)
            .reshape(1, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
        val v = weights.linear("$ap.v_proj", h, device, computeDtype)
            .reshape(1, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
            .transpose(1, 2)

        val qNorm = rmsNormAdd1(qRaw, "$ap.q_norm.weight", device).transpose(1, 2)
        val kNorm = rmsNormAdd1(kRaw, "$ap.k_norm.weight", device).transpose(1, 2)

        val q = applyPartialRope(qNorm, cos, sin)
        val k = applyPartialRope(kNorm, cos, sin)

        val attn = Tensor.sdpa(q, k, v, isCausal = true)
            .transpose(1, 2).contiguous().reshape(1, seqLen.toLong(), innerSize)
        val gated = attn * gate.sigmoid()
        weights.linear("$ap.o_proj", gated, device, computeDtype)
    }

    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning {
        val device = Device.default()
        // If Qwen3.5-9B fits in GPU VRAM, load whole model; otherwise automatically stream each layer via comfy-aimdo VBAR!
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_500_000_000L)

        val tokenIds = tokenizer.encodeMossPrompt(prompt)
        val seqLen = tokenIds.size

        val hidden = untrackedScope {
            tensorScope {
                val idsCpu = Tensor.fromIntArray(tokenIds, 1L, seqLen.toLong()).to(dtype = DType.INT64)
                var x = weights.embedding("model.embed_tokens", idsCpu, device, computeDtype)
                val (cos, sin) = computePartialRopeCosSin(seqLen, device)

                for (i in 0 until numLayers) {
                    val lp = "model.layers.$i"
                    val isFullAttn = (i + 1) % 4 == 0
                    val nextX = weights.withLayerOnDevice("$lp.", device) {
                        tensorScope {
                            val h1 = rmsNormAdd1(x, "$lp.input_layernorm.weight", device)
                            val attnOut = if (isFullAttn) {
                                runGatedAttention(lp, h1, seqLen, cos, sin, device)
                            } else {
                                runGatedDeltaNet(lp, h1, seqLen, device)
                            }
                            val x1 = x + attnOut

                            val h2 = rmsNormAdd1(x1, "$lp.post_attention_layernorm.weight", device)
                            val gate = weights.linear("$lp.mlp.gate_proj", h2, device, computeDtype).silu()
                            val up = weights.linear("$lp.mlp.up_proj", h2, device, computeDtype)
                            val mlpOut = weights.linear("$lp.mlp.down_proj", gate * up, device, computeDtype)
                            x1 + mlpOut
                        }
                    }
                    release(x)
                    x = nextX
                }

                rmsNormAdd1(x, "model.norm.weight", device).float32().cpu()
            }
        }

        // Release streaming VBAR cleanly once encoding finishes
        if (weights.currentDevice.isCpu) {
            weights.releaseStreamingVbar()
            TorchRuntime.emptyCache()
        }

        return listOf(ConditioningEntry(cond = hidden, metadata = LinkedHashMap(extraOptions)))
    }
}
