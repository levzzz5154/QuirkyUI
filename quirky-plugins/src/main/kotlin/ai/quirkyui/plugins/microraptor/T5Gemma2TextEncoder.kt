package ai.quirkyui.plugins.microraptor

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Pure Kotlin + QuirkyTorch T5Gemma 2 270M Bidirectional Encoder (`t5gemma2_270m_encoder.safetensors`)
 * matching `microraptor_comfyui_custom_node/text_encoder.py` bit-for-bit.
 *
 * - Runs in BF16 (matching training & reference) including rotary tables & embedding scale `bf16(sqrt(640))`
 * - 18 layers, hidden=640, intermediate=2048, 4 Q heads / 1 KV head (GQA), head_dim=256
 * - Dual RoPE (`theta=[1000000.0, 10000.0]`, `scale=[8.0, 1.0]`) for full vs sliding layers (`[S,S,S,S,S,F] * 3`)
 * - Gemma3 fp32 `1.0 + weight` RMSNorm (eps=1e-6) on Q/K and 4 layer norms per block
 * - GeGLU MLP (`gelu_pytorch_tanh(gate_proj(x)) * up_proj(x) -> down_proj`)
 * - Emits `ConditioningEntry(states, mapOf("attention_mask" to mask, "emphasis" to emphasis))`
 */
class T5Gemma2TextEncoder(
    val weights: WeightStore,
    val tokenizer: GemmaMetaspaceTokenizer,
    val vocabSize: Int = 262144,
    val hiddenSize: Int = 640,
    val intermediateSize: Int = 2048,
    val numLayers: Int = 18,
    val numHeads: Int = 4,
    val numKvHeads: Int = 1,
    val headDim: Int = 256,
    override val name: String = "T5Gemma2-270M",
) : TextEncoderModel {

    override val weightStore: WeightStore get() = weights

    // Gemma3 pattern: 5 sliding layers followed by 1 full-attention layer
    private val slidingPattern = booleanArrayOf(true, true, true, true, true, false)

    // Embedding scale rounded to bf16 like `torch.tensor(640 ** 0.5, dtype=torch.bfloat16).item()`
    private val embedScale: Double = run {
        val f = sqrt(hiddenSize.toDouble()).toFloat()
        val bits = java.lang.Float.floatToRawIntBits(f)
        // Round-to-nearest-even to bfloat16 (top 16 bits)
        val lsb = (bits ushr 16) and 1
        val rounded = (bits + 0x7FFF + lsb) and 0xFFFF0000.toInt()
        java.lang.Float.intBitsToFloat(rounded).toDouble()
    }

    override fun withWeightStore(newWeights: WeightStore, suffix: String): TextEncoderModel =
        T5Gemma2TextEncoder(newWeights, tokenizer, vocabSize, hiddenSize, intermediateSize, numLayers, numHeads, numKvHeads, headDim, "$name$suffix")

    /** Gemma3 fp32 RMSNorm: `(rms_norm(x.float32) * (1.0 + weight.float32)).to(x.dtype)` */
    private fun gemmaNorm(x: Tensor, weightKey: String, device: Device): Tensor = tensorScope {
        val h = x.float32().rmsNorm(weight = null, eps = 1e-6)
        val w = weights.weight(weightKey, device, DType.FLOAT32) + 1.0
        (h * w).to(dtype = x.dtype)
    }

    private fun precomputeRopePair(
        seqLen: Int,
        theta: Double,
        ropeScale: Double,
        device: Device,
    ): Pair<Tensor, Tensor> = tensorScope {
        val half = headDim / 2
        val invFreq = FloatArray(half) { i ->
            (1.0 / theta.pow((2.0 * i) / headDim.toDouble()) / ropeScale).toFloat()
        }
        val pos = Tensor.arange(seqLen.toLong(), dtype = DType.FLOAT32, device = device).unsqueeze(1) // [L, 1]
        val inv = Tensor.fromFloatArray(invFreq, 1L, half.toLong()).to(device) // [1, half]
        val freqs = pos * inv // [L, half]
        val emb = Tensor.cat(listOf(freqs, freqs), dim = -1) // [L, headDim]
        val cos = emb.cos().unsqueeze(0).unsqueeze(0).to(dtype = DType.BFLOAT16) // [1, 1, L, headDim]
        val sin = emb.sin().unsqueeze(0).unsqueeze(0).to(dtype = DType.BFLOAT16) // [1, 1, L, headDim]
        cos to sin
    }

    private fun rotateHalf(x: Tensor, cos: Tensor, sin: Tensor): Tensor = tensorScope {
        val parts = x.chunk(2, dim = -1)
        val rotated = Tensor.cat(listOf(-parts[1], parts[0]), dim = -1)
        x * cos + rotated * sin
    }

    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning {
        val device = Device.default()
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 800_000_000L)

        val weighted = tokenizer.tokenizeWithWeights(prompt)
        val maxTok = GemmaMetaspaceTokenizer.DEFAULT_MAX_TOKENS
        val validCount = weighted.size.coerceAtMost(maxTok)

        val ids = LongArray(maxTok) { i ->
            if (i < validCount) weighted[i].id.toLong() else tokenizer.padTokenId.toLong()
        }
        // Empty prompt (only <bos>): no token is visible, as in unconditional training
        val isUncondEmpty = (validCount <= 1)
        val maskVals = FloatArray(maxTok) { i ->
            if (i < validCount) 1.0f else 0.0f
        }
        val outMaskVals = FloatArray(maxTok) { i ->
            if (!isUncondEmpty && i < validCount) 1.0f else 0.0f
        }
        val emphasisVals = FloatArray(maxTok) { i ->
            if (i < validCount) {
                val w = weighted[i].weight
                if (w > 0f) ln(w.toDouble()).toFloat() else Float.NEGATIVE_INFINITY
            } else {
                0.0f
            }
        }

        val (statesCpu, maskCpu, emphasisCpu) = tensorScope {
            val idxTensor = Tensor.fromLongArray(ids, 1L, maxTok.toLong()).to(device)
            var x = (weights.embedding("embed_tokens", idxTensor, device, DType.BFLOAT16) * embedScale).to(dtype = DType.BFLOAT16)

            // Dual RoPE: index 0 = full attention (theta=1e6, scale=8.0), index 1 = sliding (theta=1e4, scale=1.0)
            val (cosFull, sinFull) = precomputeRopePair(maxTok, 1_000_000.0, 8.0, device)
            val (cosSlide, sinSlide) = precomputeRopePair(maxTok, 10_000.0, 1.0, device)

            // Additive logit attention mask: 0.0 for valid tokens, -inf for padding [1, 1, L, L]
            val allValid = (validCount == maxTok)
            val additiveMask1D = FloatArray(maxTok) { i -> if (maskVals[i] > 0.5f) 0.0f else Float.NEGATIVE_INFINITY }
            val maskTensor = Tensor.fromFloatArray(additiveMask1D, 1L, 1L, 1L, maxTok.toLong())
                .to(device = device, dtype = DType.BFLOAT16)
                .expand(1L, 1L, maxTok.toLong(), maxTok.toLong())
            val fullMask: Tensor? = if (allValid) null else maskTensor

            for (i in 0 until numLayers) {
                val isSliding = slidingPattern[i % slidingPattern.size]
                val lp = "layers.$i"
                x = weights.withLayerOnDevice(lp, device) {
                    tensorScope {
                        val h1 = gemmaNorm(x, "$lp.pre_self_attn_layernorm.weight", device)
                        val qRaw = weights.linear("$lp.self_attn.q_proj", h1, device, DType.BFLOAT16)
                            .reshape(1L, maxTok.toLong(), numHeads.toLong(), headDim.toLong()).transpose(1, 2)
                        val kRaw = weights.linear("$lp.self_attn.k_proj", h1, device, DType.BFLOAT16)
                            .reshape(1L, maxTok.toLong(), numKvHeads.toLong(), headDim.toLong()).transpose(1, 2)
                        val v = weights.linear("$lp.self_attn.v_proj", h1, device, DType.BFLOAT16)
                            .reshape(1L, maxTok.toLong(), numKvHeads.toLong(), headDim.toLong()).transpose(1, 2)

                        val cos = if (isSliding) cosSlide else cosFull
                        val sin = if (isSliding) sinSlide else sinFull
                        val q = rotateHalf(gemmaNorm(qRaw, "$lp.self_attn.q_norm.weight", device), cos, sin)
                        val k = rotateHalf(gemmaNorm(kRaw, "$lp.self_attn.k_norm.weight", device), cos, sin)

                        val attnMask = if (isSliding) maskTensor else fullMask
                        // Always use exact PyTorch SDPA for the tiny 256-token text encoder
                        val attnOut = AttentionContext.withBackend(AttentionBackend.PYTORCH) {
                            Tensor.sdpa(q, k, v, attnMask = attnMask, isCausal = false)
                        }.transpose(1, 2).contiguous().reshape(1L, maxTok.toLong(), (numHeads * headDim).toLong())

                        val o = weights.linear("$lp.self_attn.o_proj", attnOut, device, DType.BFLOAT16)
                        val x1 = x + gemmaNorm(o, "$lp.post_self_attn_layernorm.weight", device)

                        // GeGLU MLP
                        val h2 = gemmaNorm(x1, "$lp.pre_feedforward_layernorm.weight", device)
                        val gate = weights.linear("$lp.mlp.gate_proj", h2, device, DType.BFLOAT16).gelu(approximate = true)
                        val up = weights.linear("$lp.mlp.up_proj", h2, device, DType.BFLOAT16)
                        val mlpOut = weights.linear("$lp.mlp.down_proj", gate * up, device, DType.BFLOAT16)
                        x1 + gemmaNorm(mlpOut, "$lp.post_feedforward_layernorm.weight", device)
                    }
                }
            }

            val finalStates = gemmaNorm(x, "norm.weight", device).cpu()
            val outMask = Tensor.fromFloatArray(outMaskVals, 1L, maxTok.toLong())
            val outEmph = Tensor.fromFloatArray(emphasisVals, 1L, maxTok.toLong())
            Triple(finalStates.detachFromScope(), outMask.detachFromScope(), outEmph.detachFromScope())
        }

        return listOf(
            ConditioningEntry(
                cond = statesCpu,
                metadata = mapOf(
                    "attention_mask" to maskCpu,
                    "emphasis" to emphasisCpu,
                ),
            )
        )
    }

    companion object {
        private val logger = LoggerFactory.getLogger(T5Gemma2TextEncoder::class.java)
        const val TOKENIZER_KEY = "t5gemma2_tokenizer_json"

        fun load(file: File): T5Gemma2TextEncoder {
            logger.info("Loading Microraptor T5Gemma2-270M text encoder: {}", file.name)
            SafetensorsFile(file).use { st ->
                val tokBytes = st.loadTensor(TOKENIZER_KEY, device = Device.CPU, autoTrack = false).use { it.toByteArray() }
                val tokJson = String(tokBytes, Charsets.UTF_8)
                val tokenizer = GemmaMetaspaceTokenizer.fromJsonString(tokJson, GemmaMetaspaceTokenizer.DEFAULT_MAX_TOKENS)

                val weights = WeightStore.loadFromSafetensors(
                    st = st,
                    name = file.name,
                    keyFilter = { it != TOKENIZER_KEY },
                    floatTargetDtype = DType.BFLOAT16,
                )
                val layerIndices = weights.keys
                    .filter { it.startsWith("layers.") }
                    .mapNotNull { it.removePrefix("layers.").substringBefore('.').toIntOrNull() }
                val numLayers = (layerIndices.maxOrNull() ?: 17) + 1
                val hiddenSize = weights.opt("norm.weight")?.size(0)?.toInt() ?: 640
                val vocabSize = weights.opt("embed_tokens.weight")?.size(0)?.toInt() ?: 262144
                val intermediateSize = weights.opt("layers.0.mlp.gate_proj.weight")?.size(0)?.toInt() ?: 2048

                logger.info(
                    "Loaded T5Gemma2 '{}': layers={}, hidden={}, inter={}, vocab={} ({} MB)",
                    file.name, numLayers, hiddenSize, intermediateSize, vocabSize,
                    weights.estimatedVramBytes / (1024 * 1024),
                )
                return T5Gemma2TextEncoder(
                    weights = weights,
                    tokenizer = tokenizer,
                    vocabSize = vocabSize,
                    hiddenSize = hiddenSize,
                    intermediateSize = intermediateSize,
                    numLayers = numLayers,
                    name = "${file.name} (T5Gemma2-270M)",
                )
            }
        }
    }
}
