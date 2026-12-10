package ai.quirkyui.models.qwenimage21

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.TextEncoderModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.tokenizers.QwenBpeTokenizer
import ai.quirkyui.torch.*
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch Qwen3-VL-8B Text Encoder for Qwen-Image 2.1,
 * matching ComfyUI `comfy/text_encoders/qwen_image21.py` bit-for-bit.
 *
 * - Template: `<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n`
 * - Runs all 36 layers (`hidden=4096`, `heads=32`, `kv_heads=8`, `head_dim=128`, `rope_theta=5_000_000.0`)
 * - Drops the system turn (everything before the second `<|im_start|>` token `151644`)
 * - Returns the **un-normalized** final layer output (`layer_norm_hidden_state = false`)
 * - Supports BF16, FP8, INT8-ConvRot (`qwen3vl_8b_int8_convrot.safetensors`), and GGUF + VBAR streaming
 */
class QwenImage21TextEncoder(
    val weights: WeightStore,
    val tokenizer: QwenBpeTokenizer = QwenBpeTokenizer(),
    val numLayers: Int = 36,
    val hiddenSize: Int = 4096,
    val numHeads: Int = 32,
    val numKvHeads: Int = 8,
    val headDim: Int = 128,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Qwen-Image 2.1 Qwen3-VL-8B",
) : TextEncoderModel {

    override val weightStore: WeightStore get() = weights

    private val rmsEps = 1e-6
    private val ropeTheta = 5_000_000.0
    private val imStartId = 151644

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
            keep(emb.cos().unsqueeze(0).unsqueeze(0).to(dtype = computeDtype)),
            keep(emb.sin().unsqueeze(0).unsqueeze(0).to(dtype = computeDtype)),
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
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_400_000_000L)

        val formatted = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n" +
            "<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n"
        val tokenIds = tokenizer.encode(formatted, allowSpecialTokens = true)
        val seqLen = tokenIds.size

        // Find index of second <|im_start|> (drop system turn)
        var dropUntil = 0
        var seenImStarts = 0
        for (i in tokenIds.indices) {
            if (tokenIds[i] == imStartId) {
                seenImStarts++
                if (seenImStarts == 2) {
                    dropUntil = i
                    break
                }
            }
        }

        val hidden = untrackedScope {
            tensorScope {
                val ids = Tensor.fromIntArray(tokenIds, 1L, seqLen.toLong()).to(device = device, dtype = DType.INT64)
                var x = weights.embedding("model.embed_tokens", ids, device, computeDtype)
                val (cos, sin) = computeRopeCosSin(seqLen, device)
                val kvRep = (numHeads / numKvHeads).toLong()

                for (i in 0 until numLayers) {
                    val lp = "model.layers.$i"
                    x = weights.withLayerOnDevice("$lp.", device) {
                        tensorScope {
                            val h = x.rmsNorm(weights.weight("$lp.input_layernorm.weight", device, computeDtype), rmsEps)
                            var q = weights.linear("$lp.self_attn.q_proj", h, device, computeDtype)
                                .reshape(1L, seqLen.toLong(), numHeads.toLong(), headDim.toLong())
                            var k = weights.linear("$lp.self_attn.k_proj", h, device, computeDtype)
                                .reshape(1L, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
                            var v = weights.linear("$lp.self_attn.v_proj", h, device, computeDtype)
                                .reshape(1L, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
                                .transpose(1, 2)

                            q = q.rmsNorm(weights.weight("$lp.self_attn.q_norm.weight", device, computeDtype), rmsEps).transpose(1, 2)
                            k = k.rmsNorm(weights.weight("$lp.self_attn.k_norm.weight", device, computeDtype), rmsEps).transpose(1, 2)

                            q = applyRope(q, cos, sin)
                            k = applyRope(k, cos, sin)

                            if (kvRep > 1L) {
                                k = k.repeatInterleave(kvRep, dim = 1)
                                v = v.repeatInterleave(kvRep, dim = 1)
                            }

                            val attn = Tensor.sdpa(q, k, v, isCausal = true)
                                .transpose(1, 2).contiguous()
                                .reshape(1L, seqLen.toLong(), (numHeads * headDim).toLong())

                            val x1 = x + weights.linear("$lp.self_attn.o_proj", attn, device, computeDtype)
                            val h2 = x1.rmsNorm(weights.weight("$lp.post_attention_layernorm.weight", device, computeDtype), rmsEps)
                            val gate = weights.linear("$lp.mlp.gate_proj", h2, device, computeDtype).siluInplace()
                            val up = weights.linear("$lp.mlp.up_proj", h2, device, computeDtype)
                            val down = weights.linear("$lp.mlp.down_proj", gate * up, device, computeDtype)
                            keep(x1 + down)
                        }
                    }
                }

                // Un-normalized final layer output, with system turn sliced off
                keep(x.slice(1, dropUntil.toLong(), seqLen.toLong()).float32().cpu())
            }
        }

        weights.releaseStreamingVbar()
        return listOf(ConditioningEntry(cond = hidden))
    }

    override fun withWeightStore(newWeights: WeightStore, suffix: String): TextEncoderModel =
        QwenImage21TextEncoder(
            weights = newWeights,
            tokenizer = tokenizer,
            numLayers = numLayers,
            hiddenSize = hiddenSize,
            numHeads = numHeads,
            numKvHeads = numKvHeads,
            headDim = headDim,
            computeDtype = computeDtype,
            name = "$name$suffix",
        )
}
