package ai.quirkyui.models.krea2

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.TextEncoderModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.tokenizers.QwenBpeTokenizer
import ai.quirkyui.torch.*
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch Qwen3-VL-4B 12-Layer Tap Text Encoder for Krea 2 (K2),
 * matching ComfyUI `comfy/text_encoders/krea2.py` + `qwen3vl.py` bit-for-bit.
 *
 * Config (`Qwen3VL_4BConfig`):
 * - vocab_size=151936, hidden_size=2560, intermediate_size=9728
 * - num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128
 * - rms_norm_eps=1e-6, rope_theta=5_000_000.0, standard RMSNorm (add=False), q_norm/k_norm RMSNorm(128)
 * - Taps un-normalized hidden states BEFORE layers [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35],
 *   strips the system + user-opening prefix, and flattens (B, 12, seq, 2560) -> (B, seq, 30720).
 * - Supports both BF16/FP16 and INT8 (`qwen3vl_4b_int8_convrot.safetensors`) + `comfy-aimdo` VBAR streaming.
 */
class Qwen3VLKrea2TextEncoder(
    val weights: WeightStore,
    val tokenizer: QwenBpeTokenizer = QwenBpeTokenizer(),
    val numLayers: Int = 36,
    val hiddenSize: Int = 2560,
    val numHeads: Int = 32,
    val numKvHeads: Int = 8,
    val headDim: Int = 128,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Krea 2 Qwen3-VL-4B",
) : TextEncoderModel {

    override val weightStore: WeightStore get() = weights

    private val rmsEps = 1e-6
    private val ropeTheta = 5_000_000.0
    private val tapLayers = intArrayOf(2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
    private val tapSet = tapLayers.toSet()
    private val maxTapLayer = tapLayers.max() // 35 (tapped BEFORE layer 35 executes!)

    private fun computeRopeCosSin(seqLen: Int, device: Device): Pair<Tensor, Tensor> = tensorScope {
        val half = headDim / 2
        val invFreq = FloatArray(half) { i ->
            (1.0 / ropeTheta.pow((2.0 * i) / headDim.toDouble())).toFloat()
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

    private fun applyRope(x: Tensor, cos: Tensor, sin: Tensor): Tensor = tensorScope {
        val half = x.size(-1) / 2
        val x1 = x.slice(-1, 0, half)
        val x2 = x.slice(-1, half, half * 2)
        x * cos + Tensor.cat(listOf(-x2, x1), dim = -1) * sin
    }

    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning {
        val device = Device.default()
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_200_000_000L)

        val (tokenIds, templateEnd) = tokenizer.encodeKrea2Prompt(prompt)
        val seqLen = tokenIds.size

        val flattened = untrackedScope {
            tensorScope {
                val ids = Tensor.fromIntArray(tokenIds, 1L, seqLen.toLong()).to(device = device, dtype = DType.INT64)
                var x = weights.embedding("model.embed_tokens", ids, device, computeDtype)
                val (cos, sin) = computeRopeCosSin(seqLen, device)
                val tapped = ArrayList<Tensor>(tapLayers.size)
                val kvRep = (numHeads / numKvHeads).toLong()

                for (i in 0 until numLayers) {
                    // Exact ComfyUI Llama2_.forward tap: record hidden_states[i] BEFORE layer i executes
                    if (i in tapSet) {
                        val sliced = x.slice(1, templateEnd.toLong(), seqLen.toLong()).float32().cpu()
                        tapped.add(sliced)
                    }
                    if (i >= maxTapLayer) break

                    val lp = "model.layers.$i"
                    val nextX = weights.withLayerOnDevice("$lp.", device) {
                        tensorScope {
                            val h1 = x.rmsNorm(weights.weight("$lp.input_layernorm.weight", device, computeDtype), rmsEps)

                            val qRaw = weights.linear("$lp.self_attn.q_proj", h1, device, computeDtype)
                                .reshape(1, seqLen.toLong(), numHeads.toLong(), headDim.toLong())
                            val kRaw = weights.linear("$lp.self_attn.k_proj", h1, device, computeDtype)
                                .reshape(1, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
                            var v = weights.linear("$lp.self_attn.v_proj", h1, device, computeDtype)
                                .reshape(1, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
                                .transpose(1, 2)

                            val qNorm = qRaw.rmsNorm(weights.weight("$lp.self_attn.q_norm.weight", device, computeDtype), rmsEps).transpose(1, 2)
                            val kNorm = kRaw.rmsNorm(weights.weight("$lp.self_attn.k_norm.weight", device, computeDtype), rmsEps).transpose(1, 2)

                            val q = applyRope(qNorm, cos, sin)
                            var k = applyRope(kNorm, cos, sin)
                            if (kvRep > 1L) {
                                k = k.repeatInterleave(kvRep, dim = 1)
                                v = v.repeatInterleave(kvRep, dim = 1)
                            }

                            val attn = Tensor.sdpa(q, k, v, isCausal = true)
                                .transpose(1, 2).contiguous().reshape(1, seqLen.toLong(), numHeads.toLong() * headDim.toLong())
                            val x1 = x + weights.linear("$lp.self_attn.o_proj", attn, device, computeDtype)

                            val h2 = x1.rmsNorm(weights.weight("$lp.post_attention_layernorm.weight", device, computeDtype), rmsEps)
                            val gate = weights.linear("$lp.mlp.gate_proj", h2, device, computeDtype).silu()
                            val up = weights.linear("$lp.mlp.up_proj", h2, device, computeDtype)
                            x1 + weights.linear("$lp.mlp.down_proj", gate * up, device, computeDtype)
                        }
                    }
                    release(x)
                    x = nextX
                }

                // Stack 12 taps: list of [1, keptSeq, 2560] -> cat along dim=-1 -> [1, keptSeq, 12*2560]!
                // Mathematically identical to stack(dim=1) [1, 12, keptSeq, 2560] -> permute(0, 2, 1, 3) -> reshape(1, keptSeq, 12*2560).
                Tensor.cat(tapped, dim = -1).contiguous()
            }
        }

        if (weights.currentDevice.isCpu) {
            weights.releaseStreamingVbar()
            TorchRuntime.emptyCache()
        }

        return listOf(ConditioningEntry(cond = flattened, metadata = LinkedHashMap(extraOptions)))
    }
}
