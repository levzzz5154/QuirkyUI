package ai.komfyui.models.sdxl

import ai.komfyui.core.Conditioning
import ai.komfyui.core.ConditioningEntry
import ai.komfyui.models.samplers.TextEncoderModel
import ai.komfyui.models.samplers.WeightStore
import ai.komfyui.models.tokenizers.ClipBpeTokenizer
import ai.komfyui.torch.*
import kotlin.math.sqrt

/**
 * Pure Kotlin + KomfyTorch Dual-CLIP Text Encoder for SDXL:
 * - CLIP-L (`conditioner.embedders.0.transformer.text_model.*`): 12 layers, 768 dim, 12 heads, QuickGELU, penultimate `-2`
 * - OpenCLIP-G (`conditioner.embedders.1.model.*`): 32 layers, 1280 dim, 20 heads, GELU, penultimate `-2` + pooled `text_projection`
 */
class SdxlClipEncoder(
    val clipLWeights: WeightStore,
    val clipGWeights: WeightStore,
    val tokenizer: ClipBpeTokenizer = ClipBpeTokenizer(),
    val computeDtype: DType = DType.FLOAT16,
    override val name: String = "SDXL Dual-CLIP",
) : TextEncoderModel {

    override val weightStore: WeightStore get() = clipGWeights
    override val isClosed: Boolean get() = clipLWeights.isClosed || clipGWeights.isClosed
    override fun releaseWeights() {
        clipLWeights.close()
        clipGWeights.close()
    }

    private fun buildCausalMask(seqLen: Int, device: Device, dtype: DType): Tensor {
        val mask = FloatArray(seqLen * seqLen) { idx ->
            val r = idx / seqLen
            val c = idx % seqLen
            if (c > r) -1e9f else 0f
        }
        return Tensor.fromFloatArray(mask, 1L, 1L, seqLen.toLong(), seqLen.toLong()).to(device = device, dtype = dtype)
    }

    private fun quickGelu(x: Tensor): Tensor = x * (x * 1.702).sigmoid()

    private fun encodeClipL(ids: IntArray, device: Device): Tensor = tensorScope {
        val seqLen = ids.size
        val numHeads = 12L
        val headDim = 64L
        val p = "conditioner.embedders.0.transformer.text_model"
        val tokIds = Tensor.fromIntArray(ids, 1L, seqLen.toLong()).to(device = device, dtype = DType.INT64)
        val posIds = Tensor.arange(seqLen.toLong(), dtype = DType.INT64, device = device).unsqueeze(0)

        val tokEmb = Tensor.embedding(clipLWeights.weight("$p.embeddings.token_embedding.weight", device, computeDtype), tokIds)
        val posEmb = Tensor.embedding(clipLWeights.weight("$p.embeddings.position_embedding.weight", device, computeDtype), posIds)
        var x = tokEmb + posEmb
        val causalMask = buildCausalMask(seqLen, device, computeDtype)

        // Penultimate layer (-2) = after layer index 10 (out of 0..11)
        val targetLayer = 10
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

    /** Returns `(penultimateHidden [1, 77, 1280], pooledProjected [1, 1280])`. */
    private fun encodeClipG(ids: IntArray, device: Device): Pair<Tensor, Tensor> = tensorScope {
        val seqLen = ids.size
        val numHeads = 20L
        val headDim = 64L
        val p = "conditioner.embedders.1.model"
        val tokIds = Tensor.fromIntArray(ids, 1L, seqLen.toLong()).to(device = device, dtype = DType.INT64)

        val tokEmb = Tensor.embedding(clipGWeights.weight("$p.token_embedding.weight", device, computeDtype), tokIds)
        val posEmb = clipGWeights.weight("$p.positional_embedding", device, computeDtype).slice(0, 0, seqLen.toLong()).unsqueeze(0)
        var x = tokEmb + posEmb
        val causalMask = buildCausalMask(seqLen, device, computeDtype)

        var penultimate: Tensor? = null
        val numLayers = 32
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
            if (i == numLayers - 2) {
                penultimate = x.float32()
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

        Pair(penultimate!!, pooled)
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

        val chunksL = tokenizer.tokenizeWithWeights(prompt, padTokenId = tokenizer.eosTokenId)
        val chunksG = tokenizer.tokenizeWithWeights(prompt, padTokenId = 0)
        val numChunks = maxOf(chunksL.size, chunksG.size)

        val (combinedCond, pooledOut) = untrackedScope {
            tensorScope {
                val condPieces = mutableListOf<Tensor>()
                var firstPooled: Tensor? = null
                for (ci in 0 until numChunks) {
                    val (idsL, wL) = chunksL.getOrElse(ci) { chunksL.last() }
                    val (idsG, wG) = chunksG.getOrElse(ci) { chunksG.last() }
                    val hL = applyTokenWeights(encodeClipL(idsL, device), wL)
                    val (hGRaw, pooled) = encodeClipG(idsG, device)
                    val hG = applyTokenWeights(hGRaw, wG)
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
