package ai.quirkyui.models.anima

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.TextEncoderModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.tokenizers.QwenBpeTokenizer
import ai.quirkyui.models.tokenizers.T5UnigramTokenizer
import ai.quirkyui.torch.*
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch Qwen3-0.6B Text Encoder for Anima (`qwen_3_06b_base.safetensors`).
 *
 * Config (matching ComfyUI `Qwen3_06BConfig`):
 * - vocab_size=151936, hidden_size=1024, intermediate_size=3072
 * - num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8, head_dim=128
 * - rms_norm_eps=1e-6, rope_theta=1_000_000.0, q_norm & k_norm RMSNorm(128), final_norm=true
 */
class Qwen3AnimaTextEncoder(
    val weights: WeightStore,
    val qwenTokenizer: QwenBpeTokenizer = QwenBpeTokenizer(),
    val t5Tokenizer: T5UnigramTokenizer = T5UnigramTokenizer(),
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Anima Qwen3-0.6B",
) : TextEncoderModel {

    override val weightStore: WeightStore get() = weights

    private val numLayers = 28
    private val numHeads = 16L
    private val numKvHeads = 8L
    private val headDim = 128L
    private val rmsEps = 1e-6
    private val ropeTheta = 1_000_000.0

    private fun computeRopeCosSin(seqLen: Int, device: Device, dtype: DType): Pair<Tensor, Tensor> = tensorScope {
        val half = (headDim / 2).toInt()
        val invFreq = FloatArray(half) { i ->
            (1.0 / ropeTheta.pow((2.0 * i) / headDim.toDouble())).toFloat()
        }
        val pos = Tensor.arange(seqLen.toLong(), dtype = DType.FLOAT32, device = device).unsqueeze(1) // [L, 1]
        val freq = Tensor.fromFloatArray(invFreq, 1L, half.toLong()).to(device) // [1, half]
        val angles = pos * freq // [L, half]
        val emb = Tensor.cat(listOf(angles, angles), dim = -1) // [L, headDim]
        val cos = emb.cos().unsqueeze(0).unsqueeze(0).to(dtype = dtype) // [1, 1, L, headDim]
        val sin = emb.sin().unsqueeze(0).unsqueeze(0).to(dtype = dtype)
        Pair(cos, sin)
    }

    private fun applyRope(x: Tensor, cos: Tensor, sin: Tensor): Tensor = tensorScope {
        val half = x.size(-1) / 2
        val x1 = x.slice(-1, 0, half)
        val x2 = x.slice(-1, half, half * 2)
        val rot = Tensor.cat(listOf(-x2, x1), dim = -1)
        x * cos + rot * sin
    }

    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning {
        val device = Device.default()
        VramCoordinator.ensureOnDevice(weights, device)

        val qwenIds = qwenTokenizer.encodePrompt(prompt)
        val (t5Ids, t5Weights) = t5Tokenizer.tokenizeWithWeights(prompt)

        val hidden = untrackedScope {
            tensorScope {
                val seqLen = qwenIds.size
                val tokIds = Tensor.fromIntArray(qwenIds, 1L, seqLen.toLong()).to(device = device, dtype = DType.INT64)
                var x = Tensor.embedding(weights.weight("model.embed_tokens.weight", device, computeDtype), tokIds)
                val (cos, sin) = computeRopeCosSin(seqLen, device, computeDtype)

                for (i in 0 until numLayers) {
                    x = tensorScope {
                        val lp = "model.layers.$i"
                        val h = x.rmsNorm(weights.weight("$lp.input_layernorm.weight", device, computeDtype), rmsEps)

                        val qRaw = h.linear(weights.weight("$lp.self_attn.q_proj.weight", device, computeDtype))
                            .reshape(1, seqLen.toLong(), numHeads, headDim)
                        val kRaw = h.linear(weights.weight("$lp.self_attn.k_proj.weight", device, computeDtype))
                            .reshape(1, seqLen.toLong(), numKvHeads, headDim)
                        val v = h.linear(weights.weight("$lp.self_attn.v_proj.weight", device, computeDtype))
                            .reshape(1, seqLen.toLong(), numKvHeads, headDim).transpose(1, 2)

                        val qNorm = qRaw.rmsNorm(weights.weight("$lp.self_attn.q_norm.weight", device, computeDtype), rmsEps).transpose(1, 2)
                        val kNorm = kRaw.rmsNorm(weights.weight("$lp.self_attn.k_norm.weight", device, computeDtype), rmsEps).transpose(1, 2)

                        val q = applyRope(qNorm, cos, sin)
                        val k = applyRope(kNorm, cos, sin)

                        val attn = Tensor.sdpa(q, k, v, isCausal = true)
                            .transpose(1, 2).contiguous().reshape(1, seqLen.toLong(), numHeads * headDim)
                        val attnOut = attn.linear(weights.weight("$lp.self_attn.o_proj.weight", device, computeDtype))
                        val x1 = x + attnOut

                        val h2 = x1.rmsNorm(weights.weight("$lp.post_attention_layernorm.weight", device, computeDtype), rmsEps)
                        val gate = h2.linear(weights.weight("$lp.mlp.gate_proj.weight", device, computeDtype)).silu()
                        val up = h2.linear(weights.weight("$lp.mlp.up_proj.weight", device, computeDtype))
                        val mlpOut = (gate * up).linear(weights.weight("$lp.mlp.down_proj.weight", device, computeDtype))
                        x1 + mlpOut
                    }
                }

                x.rmsNorm(weights.weight("model.norm.weight", device, computeDtype), rmsEps).float32().cpu()
            }
        }

        val t5IdsTensor = untrackedScope { Tensor.fromIntArray(t5Ids, t5Ids.size.toLong()) }
        val t5WeightsTensor = untrackedScope { Tensor.fromFloatArray(t5Weights, t5Weights.size.toLong()) }

        val meta = LinkedHashMap<String, Any?>(extraOptions)
        meta["t5xxl_ids"] = t5IdsTensor
        meta["t5xxl_weights"] = t5WeightsTensor
        return listOf(ConditioningEntry(cond = hidden, metadata = meta))
    }
}
