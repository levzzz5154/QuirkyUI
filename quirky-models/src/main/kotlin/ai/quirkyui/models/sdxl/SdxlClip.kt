package ai.quirkyui.models.sdxl

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.TextEncoderModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.tokenizers.ClipBpeTokenizer
import ai.quirkyui.models.tokenizers.TextualInversionRegistry
import ai.quirkyui.torch.*
import kotlin.math.sqrt

/**
 * Pure Kotlin + QuirkyTorch Dual-CLIP Text Encoder for SDXL:
 * - CLIP-L (`conditioner.embedders.0.transformer.text_model.*`): 12 layers, 768 dim, 12 heads, QuickGELU, penultimate `-2`
 * - OpenCLIP-G (`conditioner.embedders.1.model.*`): 32 layers, 1280 dim, 20 heads, GELU, penultimate `-2` + pooled `text_projection`
 */
class SdxlClipEncoder(
    val clipLWeights: WeightStore,
    val clipGWeights: WeightStore,
    val tokenizer: ClipBpeTokenizer = ClipBpeTokenizer(),
    val computeDtype: DType = DType.FLOAT16,
    override val name: String = "SDXL Dual-CLIP",
    val clipSkip: Int = -2,
) : TextEncoderModel {

    override val weightStore: WeightStore get() = clipGWeights
    override val isClosed: Boolean get() = clipLWeights.isClosed || clipGWeights.isClosed
    override fun releaseWeights() {
        clipLWeights.close()
        clipGWeights.close()
    }

    override fun withClipSkip(stopAtLayer: Int): TextEncoderModel =
        SdxlClipEncoder(clipLWeights, clipGWeights, tokenizer, computeDtype, "$name(skip=$stopAtLayer)", clipSkip = stopAtLayer.coerceIn(-12, -1))

    private fun buildCausalMask(seqLen: Int, device: Device, dtype: DType): Tensor {
        val mask = FloatArray(seqLen * seqLen) { idx ->
            val r = idx / seqLen
            val c = idx % seqLen
            if (c > r) -1e9f else 0f
        }
        return Tensor.fromFloatArray(mask, 1L, 1L, seqLen.toLong(), seqLen.toLong()).to(device = device, dtype = dtype)
    }

    private fun quickGelu(x: Tensor): Tensor = x * (x * 1.702).sigmoid()

    private data class EmbeddedChunk(
        val ids: IntArray,
        val weights: FloatArray,
        val tiOverrides: Map<Int, Tensor>, // token position -> [1, dim] CPU float32 vector
    )

    private fun tokenizeChunksWithEmbeddings(prompt: String, padTokenId: Int, hiddenDim: Int): List<EmbeddedChunk> {
        if (!TextualInversionRegistry.hasEmbeddingSyntax(prompt)) {
            return tokenizer.tokenizeWithWeights(prompt, padTokenId = padTokenId).map { (ids, w) ->
                EmbeddedChunk(ids, w, emptyMap())
            }
        }
        val pieces = TextualInversionRegistry.parsePromptWithEmbeddings(prompt)
        val flatTokens = mutableListOf<Triple<Int, Float, Tensor?>>() // (id, weight, optional TiVec[1, D])
        for (piece in pieces) {
            when (piece) {
                is TextualInversionRegistry.PromptPiece.Text -> {
                    val subIds = tokenizer.encodeRaw(piece.text)
                    for (tid in subIds) flatTokens.add(Triple(tid, piece.weight, null))
                }
                is TextualInversionRegistry.PromptPiece.Embedding -> {
                    val vecs = piece.embedding.vectorsForDim(hiddenDim)
                    if (vecs != null) {
                        val nVecs = vecs.size(0).toInt()
                        for (vi in 0 until nVecs) {
                            flatTokens.add(Triple(0, piece.weight, vecs.slice(0, vi.toLong(), vi.toLong() + 1L)))
                        }
                    } else {
                        val fallback = tokenizer.encodeRaw(piece.embedding.name)
                        for (tid in fallback) flatTokens.add(Triple(tid, piece.weight, null))
                    }
                }
            }
        }
        val maxContent = 75
        val chunks = mutableListOf<EmbeddedChunk>()
        var offset = 0
        do {
            val ids = IntArray(77) { padTokenId }
            val weights = FloatArray(77) { 1.0f }
            val overrides = LinkedHashMap<Int, Tensor>()
            ids[0] = tokenizer.bosTokenId
            var pos = 1
            while (pos <= maxContent && offset < flatTokens.size) {
                val (tid, w, vec) = flatTokens[offset++]
                ids[pos] = tid
                weights[pos] = w
                if (vec != null) overrides[pos] = vec
                pos++
            }
            ids[pos.coerceAtMost(76)] = tokenizer.eosTokenId
            chunks.add(EmbeddedChunk(ids, weights, overrides))
        } while (offset < flatTokens.size)
        return chunks
    }

    private fun buildTokenEmbeddingsWithOverrides(
        embWeight: Tensor,
        ids: IntArray,
        overrides: Map<Int, Tensor>,
        device: Device,
    ): Tensor {
        val tokIds = Tensor.fromIntArray(ids, 1L, ids.size.toLong()).to(device = device, dtype = DType.INT64)
        val base = Tensor.embedding(embWeight, tokIds)
        if (overrides.isEmpty()) return base
        val parts = mutableListOf<Tensor>()
        var cursor = 0
        for (pos in overrides.keys.sorted()) {
            if (pos > cursor) {
                parts.add(base.slice(1, cursor.toLong(), pos.toLong()))
            }
            val vec = overrides[pos]!!.to(device = device, dtype = computeDtype).unsqueeze(0) // [1, 1, D]
            parts.add(vec)
            cursor = pos + 1
        }
        if (cursor < ids.size) {
            parts.add(base.slice(1, cursor.toLong(), ids.size.toLong()))
        }
        return Tensor.cat(parts, dim = 1)
    }

    private fun encodeClipL(ids: IntArray, overrides: Map<Int, Tensor>, device: Device): Tensor = tensorScope {
        val seqLen = ids.size
        val numHeads = 12L
        val headDim = 64L
        val p = "conditioner.embedders.0.transformer.text_model"
        val posIds = Tensor.arange(seqLen.toLong(), dtype = DType.INT64, device = device).unsqueeze(0)

        val tokEmb = buildTokenEmbeddingsWithOverrides(
            clipLWeights.weight("$p.embeddings.token_embedding.weight", device, computeDtype),
            ids, overrides, device,
        )
        val posEmb = Tensor.embedding(clipLWeights.weight("$p.embeddings.position_embedding.weight", device, computeDtype), posIds)
        var x = tokEmb + posEmb
        val causalMask = buildCausalMask(seqLen, device, computeDtype)

        // Configurable CLIP skip (default -2 -> layer index 10 out of 0..11)
        val targetLayer = (12 + clipSkip).coerceIn(0, 11)
        for (i in 0..targetLayer) {
            x = tensorScope {
                val lp = "$p.encoder.layers.$i"
                val h = x.layerNorm(
                    weight = clipLWeights.weight("$lp.layer_norm1.weight", device, computeDtype),
                    bias = clipLWeights.weight("$lp.layer_norm1.bias", device, computeDtype),
                    eps = 1e-5,
                )
                val q = h.linear(clipLWeights.weight("$lp.self_attn.q_proj.weight", device, computeDtype), clipLWeights.weight("$lp.self_attn.q_proj.bias", device, computeDtype))
                    .reshape(1, seqLen.toLong(), numHeads, headDim).transpose(1, 2)
                val k = h.linear(clipLWeights.weight("$lp.self_attn.k_proj.weight", device, computeDtype), clipLWeights.weight("$lp.self_attn.k_proj.bias", device, computeDtype))
                    .reshape(1, seqLen.toLong(), numHeads, headDim).transpose(1, 2)
                val v = h.linear(clipLWeights.weight("$lp.self_attn.v_proj.weight", device, computeDtype), clipLWeights.weight("$lp.self_attn.v_proj.bias", device, computeDtype))
                    .reshape(1, seqLen.toLong(), numHeads, headDim).transpose(1, 2)

                val attn = Tensor.sdpa(q, k, v, attnMask = causalMask)
                    .transpose(1, 2).contiguous().reshape(1, seqLen.toLong(), 768)
                val attnOut = attn.linear(clipLWeights.weight("$lp.self_attn.out_proj.weight", device, computeDtype), clipLWeights.weight("$lp.self_attn.out_proj.bias", device, computeDtype))
                val x1 = x + attnOut

                val h2 = x1.layerNorm(
                    weight = clipLWeights.weight("$lp.layer_norm2.weight", device, computeDtype),
                    bias = clipLWeights.weight("$lp.layer_norm2.bias", device, computeDtype),
                    eps = 1e-5,
                )
                val fc1 = quickGelu(h2.linear(clipLWeights.weight("$lp.mlp.fc1.weight", device, computeDtype), clipLWeights.weight("$lp.mlp.fc1.bias", device, computeDtype)))
                val fc2 = fc1.linear(clipLWeights.weight("$lp.mlp.fc2.weight", device, computeDtype), clipLWeights.weight("$lp.mlp.fc2.bias", device, computeDtype))
                x1 + fc2
            }
        }
        x.float32()
    }

    /** Returns `(clipSkippedHidden [1, 77, 1280], pooledProjected [1, 1280])`. */
    private fun encodeClipG(ids: IntArray, overrides: Map<Int, Tensor>, device: Device): Pair<Tensor, Tensor> = tensorScope {
        val seqLen = ids.size
        val numHeads = 20L
        val headDim = 64L
        val p = "conditioner.embedders.1.model"

        val tokEmb = buildTokenEmbeddingsWithOverrides(
            clipGWeights.weight("$p.token_embedding.weight", device, computeDtype),
            ids, overrides, device,
        )
        val posEmb = clipGWeights.weight("$p.positional_embedding", device, computeDtype).slice(0, 0, seqLen.toLong()).unsqueeze(0)
        var x = tokEmb + posEmb
        val causalMask = buildCausalMask(seqLen, device, computeDtype)

        var selectedHidden: Tensor? = null
        val numLayers = 32
        val targetLayerG = (numLayers + clipSkip).coerceIn(0, numLayers - 1)
        for (i in 0 until numLayers) {
            x = tensorScope {
                val lp = "$p.transformer.resblocks.$i"
                val h = x.layerNorm(
                    weight = clipGWeights.weight("$lp.ln_1.weight", device, computeDtype),
                    bias = clipGWeights.weight("$lp.ln_1.bias", device, computeDtype),
                    eps = 1e-5,
                )
                val inProjW = clipGWeights.weight("$lp.attn.in_proj_weight", device, computeDtype)
                val inProjB = clipGWeights.weight("$lp.attn.in_proj_bias", device, computeDtype)
                val qkv = h.linear(inProjW, inProjB).chunk(3, dim = -1)
                val q = qkv[0].reshape(1, seqLen.toLong(), numHeads, headDim).transpose(1, 2)
                val k = qkv[1].reshape(1, seqLen.toLong(), numHeads, headDim).transpose(1, 2)
                val v = qkv[2].reshape(1, seqLen.toLong(), numHeads, headDim).transpose(1, 2)

                val attn = Tensor.sdpa(q, k, v, attnMask = causalMask)
                    .transpose(1, 2).contiguous().reshape(1, seqLen.toLong(), 1280)
                val attnOut = attn.linear(
                    clipGWeights.weight("$lp.attn.out_proj.weight", device, computeDtype),
                    clipGWeights.weight("$lp.attn.out_proj.bias", device, computeDtype),
                )
                val x1 = x + attnOut

                val h2 = x1.layerNorm(
                    weight = clipGWeights.weight("$lp.ln_2.weight", device, computeDtype),
                    bias = clipGWeights.weight("$lp.ln_2.bias", device, computeDtype),
                    eps = 1e-5,
                )
                val fc1 = h2.linear(
                    clipGWeights.weight("$lp.mlp.c_fc.weight", device, computeDtype),
                    clipGWeights.weight("$lp.mlp.c_fc.bias", device, computeDtype),
                ).gelu(approximate = false)
                val fc2 = fc1.linear(
                    clipGWeights.weight("$lp.mlp.c_proj.weight", device, computeDtype),
                    clipGWeights.weight("$lp.mlp.c_proj.bias", device, computeDtype),
                )
                x1 + fc2
            }
            if (i == targetLayerG) {
                selectedHidden = x.float32()
            }
        }

        val finalNorm = x.layerNorm(
            weight = clipGWeights.weight("$p.ln_final.weight", device, computeDtype),
            bias = clipGWeights.weight("$p.ln_final.bias", device, computeDtype),
            eps = 1e-5,
        )
        // Gather at EOS token position (first occurrence of 49407)
        val eosPos = ids.indexOfFirst { it == tokenizer.eosTokenId }.let { if (it >= 0) it else seqLen - 1 }
        val pooledRaw = finalNorm.select(1, eosPos.toLong()) // [1, 1280]
        val textProj = clipGWeights.weight("$p.text_projection", device, computeDtype)
        val pooled = pooledRaw.matmul(textProj).float32() // OpenCLIP text_projection is [in, out]

        Pair(selectedHidden!!, pooled)
    }

    private fun applyTokenWeights(hidden: Tensor, weights: FloatArray, emptyBaseline: Tensor? = null): Tensor = tensorScope {
        if (weights.all { it == 1.0f }) return@tensorScope hidden.clone()
        val w = Tensor.fromFloatArray(weights, 1L, weights.size.toLong(), 1L).to(device = hidden.device, dtype = hidden.dtype)
        if (emptyBaseline != null) {
            emptyBaseline + (hidden - emptyBaseline) * w
        } else {
            val origMean = hidden.mean()
            val weighted = hidden * w
            val newMean = weighted.mean()
            weighted * (origMean / (newMean + 1e-6))
        }
    }

    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning {
        val device = Device.default()
        VramCoordinator.ensureOnDevice(clipLWeights, device)
        VramCoordinator.ensureOnDevice(clipGWeights, device)

        val chunksL = tokenizeChunksWithEmbeddings(prompt, padTokenId = tokenizer.eosTokenId, hiddenDim = 768)
        val chunksG = tokenizeChunksWithEmbeddings(prompt, padTokenId = 0, hiddenDim = 1280)
        val numChunks = maxOf(chunksL.size, chunksG.size)

        val (combinedCond, pooledOut) = untrackedScope {
            tensorScope {
                val condPieces = mutableListOf<Tensor>()
                var firstPooled: Tensor? = null
                for (ci in 0 until numChunks) {
                    val chL = chunksL.getOrElse(ci) { chunksL.last() }
                    val chG = chunksG.getOrElse(ci) { chunksG.last() }
                    val hL = applyTokenWeights(encodeClipL(chL.ids, chL.tiOverrides, device), chL.weights)
                    val (hGRaw, pooled) = encodeClipG(chG.ids, chG.tiOverrides, device)
                    val hG = applyTokenWeights(hGRaw, chG.weights)
                    if (ci == 0) firstPooled = pooled
                    condPieces.add(Tensor.cat(listOf(hL, hG), dim = -1)) // [1, 77, 2048]
                }
                val fullCond = if (condPieces.size == 1) condPieces[0] else Tensor.cat(condPieces, dim = 1)
                Pair(fullCond.cpu(), firstPooled!!.cpu())
            }
        }

        val meta = LinkedHashMap<String, Any?>(extraOptions)
        meta["pooled_output"] = pooledOut
        return listOf(ConditioningEntry(cond = combinedCond, metadata = meta))
    }
}
