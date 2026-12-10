package ai.quirkyui.models.flux2

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.TextEncoderModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.tokenizers.QwenBpeTokenizer
import ai.quirkyui.torch.*
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch Qwen3-8B / Qwen3-4B Multi-Layer Text Encoder for Flux 2 Klein,
 * matching ComfyUI `comfy/text_encoders/flux.py` (`KleinTokenizer` + `KleinTokenizer8B` + `klein_te`) bit-for-bit.
 *
 * - Chat template: `<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
 * - Right-padded to `minLength = 512` with pad token `151643` (`<|endoftext|>`), with attention mask enabled.
 * - Taps un-normalized hidden states BEFORE layers `[9, 18, 27]` and concatenates along the hidden dim:
 *   `[B, seq, 3 * hiddenSize]` (`12288` for Qwen3-8B, `7680` for Qwen3-4B).
 * - Supports BF16, FP8 mixed (`qwen_3_8b_fp8mixed.safetensors`), INT8-ConvRot, and GGUF + VBAR streaming.
 */
class Qwen3KleinTextEncoder(
    val weights: WeightStore,
    val tokenizer: QwenBpeTokenizer = QwenBpeTokenizer(),
    val numLayers: Int = 36,
    val hiddenSize: Int = 4096,
    val numHeads: Int = 32,
    val numKvHeads: Int = 8,
    val headDim: Int = 128,
    val minLength: Int = 512,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "Flux 2 Klein Qwen3-8B",
) : TextEncoderModel {

    override val weightStore: WeightStore get() = weights

    private val rmsEps = 1e-6
    private val ropeTheta = 1_000_000.0
    private val tapLayers = intArrayOf(9, 18, 27)
    private val tapSet = tapLayers.toSet()
    private val maxTapLayer = tapLayers.max() // 27 (tapped BEFORE layer 27 executes)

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

    private fun buildCausalMask(seqLen: Int, realLen: Int, device: Device): Tensor = tensorScope {
        val mask = FloatArray(seqLen * seqLen)
        val negInf = -1e9f
        for (q in 0 until seqLen) {
            val row = q * seqLen
            for (k in 0 until seqLen) {
                val allowed = (k <= q) && (k < realLen || k == q)
                mask[row + k] = if (allowed) 0f else negInf
            }
        }
        Tensor.fromFloatArray(mask, 1L, 1L, seqLen.toLong(), seqLen.toLong()).to(device = device, dtype = computeDtype)
    }

    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning {
        val device = Device.default()
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_400_000_000L)

        val formatted = "<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        val rawIds = tokenizer.encode(formatted, allowSpecialTokens = true)
        val realLen = rawIds.size
        val seqLen = maxOf(realLen, minLength)
        val paddedIds = if (seqLen > realLen) {
            IntArray(seqLen) { i -> if (i < realLen) rawIds[i] else tokenizer.padTokenId }
        } else rawIds

        val concat = untrackedScope {
            tensorScope {
                val ids = Tensor.fromIntArray(paddedIds, 1L, seqLen.toLong()).to(device = device, dtype = DType.INT64)
                var x = weights.embedding("model.embed_tokens", ids, device, computeDtype)
                val (cos, sin) = computeRopeCosSin(seqLen, device)
                val attnMask = if (seqLen > realLen) buildCausalMask(seqLen, realLen, device) else null
                val tapped = ArrayList<Tensor>(tapLayers.size)
                val kvRep = (numHeads / numKvHeads).toLong()

                for (i in 0 until numLayers) {
                    if (i in tapSet) {
                        tapped.add(x.float32().cpu())
                    }
                    if (i >= maxTapLayer) break

                    val lp = "model.layers.$i"
                    val nextX = weights.withLayerOnDevice("$lp.", device) {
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

                            val attn = if (attnMask != null) {
                                Tensor.sdpa(q, k, v, attnMask = attnMask, isCausal = false)
                            } else {
                                Tensor.sdpa(q, k, v, isCausal = true)
                            }.transpose(1, 2).contiguous().reshape(1L, seqLen.toLong(), (numHeads * headDim).toLong())

                            val x1 = x + weights.linear("$lp.self_attn.o_proj", attn, device, computeDtype)
                            val h2 = x1.rmsNorm(weights.weight("$lp.post_attention_layernorm.weight", device, computeDtype), rmsEps)
                            val gate = weights.linear("$lp.mlp.gate_proj", h2, device, computeDtype).siluInplace()
                            val up = weights.linear("$lp.mlp.up_proj", h2, device, computeDtype)
                            val down = weights.linear("$lp.mlp.down_proj", gate * up, device, computeDtype)
                            keep(x1 + down)
                        }
                    }
                    x = nextX
                }

                // Concat [B, seq, hidden] x 3 along dim -1 -> [B, seq, 3 * hidden]
                keep(Tensor.cat(tapped, dim = -1))
            }
        }

        weights.releaseStreamingVbar()
        return listOf(ConditioningEntry(cond = concat))
    }

    override fun withWeightStore(newWeights: WeightStore, suffix: String): TextEncoderModel =
        Qwen3KleinTextEncoder(
            weights = newWeights,
            tokenizer = tokenizer,
            numLayers = numLayers,
            hiddenSize = hiddenSize,
            numHeads = numHeads,
            numKvHeads = numKvHeads,
            headDim = headDim,
            minLength = minLength,
            computeDtype = computeDtype,
            name = "$name$suffix",
        )
}
