package ai.quirkyui.models.acemusic

import ai.quirkyui.core.Conditioning
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import kotlin.math.ln
import kotlin.math.min
import kotlin.math.pow

/**
 * Pure Kotlin + QuirkyTorch port of ComfyUI's `AceMusicFlashDiT` (`comfy/ldm/ace/music_flash.py`).
 *
 * 24-layer Qwen3.5-2B hybrid flow-matching audio DiT:
 * - Layers `0..17`: `Qwen35TransformerBlock` (18 linear DeltaNet layers + 6 bidirectional GatedAttention layers),
 *   with alternating backward DeltaNet scans on `i % 4 == 1` (`flip(1)` -> block -> `flip(1)`).
 * - Layers `18..23`: `RefinerBlock` adding 16-slot cross-attention memory bank (`refiner_key`, `refiner_value`,
 *   `refiner_scale`) onto the audio token span `[audio_start:]`.
 * - Full INT8 W8A8 ConvRot hardware TensorCore linear dispatch + automatic `VramCoordinator` / `aimdo` VBAR streaming.
 */
class AceMusicFlashModel(
    val weights: WeightStore,
    override val modelSampling: ModelSampling = ModelSamplingDiscreteFlow(shift = 1.0f, multiplier = 1.0f),
    override val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "ACE Music v1 Flash DiT",
) : DiffusionModel {

    private val logger = LoggerFactory.getLogger(AceMusicFlashModel::class.java)

    override val latentFormat: LatentFormat = LatentFormat.AceMusicFlash
    override val weightStore: WeightStore get() = weights
    override val supportsBatchedCfg: Boolean get() = false

    private val p = "model.diffusion_model"
    private val numLayers = 24
    private val hiddenSize = 2048
    private val numHeads = 8
    private val numKvHeads = 2
    private val headDim = 256
    private val rotaryDim = 64
    private val linearNumKeyHeads = 16
    private val linearNumValueHeads = 16
    private val linearHeadDim = 128
    private val keyDim = linearNumKeyHeads * linearHeadDim // 2048
    private val valueDim = linearNumValueHeads * linearHeadDim // 2048
    private val convDim = keyDim * 2 + valueDim // 6144
    private val rmsEps = 1e-6
    private val ropeTheta = 10_000_000.0

    // Cache prepared (text, fixed, music) conditioning tensors across sampling steps for the same (cond, frames, batch)
    private data class PreparedCondKey(val condIdentity: Int, val frames: Int, val batchSize: Int, val device: Device)
    private class PreparedCondCache(
        val key: PreparedCondKey,
        val text: Tensor,
        val fixed: Tensor,
        val music: Tensor,
    ) : AutoCloseable {
        override fun close() {
            if (!text.isClosed) text.close()
            if (!fixed.isClosed) fixed.close()
            if (!music.isClosed) music.close()
        }
    }

    @Volatile
    private var preparedCache: PreparedCondCache? = null

    init {
        weights.onReleaseDeviceResources {
            clearPreparedCache()
        }
    }

    private fun clearPreparedCache() {
        val old = preparedCache
        preparedCache = null
        old?.close()
    }

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_000_000_000L)
    }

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
        val xRot = x.slice(-1, 0L, r)
        val xPass = x.slice(-1, r, headDim.toLong())
        val half = r / 2
        val x1 = xRot.slice(-1, 0L, half)
        val x2 = xRot.slice(-1, half, r)
        val rotated = xRot * cos + Tensor.cat(listOf(-x2, x1), dim = -1) * sin
        Tensor.cat(listOf(rotated, xPass), dim = -1)
    }

    /** Exact ComfyUI `timestep_embedding(timesteps, dim=256, max_period=10000)`. */
    private fun timestepEmbedding(timestep: Float, batchSize: Int, device: Device): Tensor = tensorScope {
        val half = 128
        val logMax = ln(10000.0)
        val emb = FloatArray(256)
        for (i in 0 until half) {
            val freq = kotlin.math.exp(-logMax * i.toDouble() / half.toDouble())
            val arg = timestep.toDouble() * freq
            emb[i] = kotlin.math.cos(arg).toFloat()
            emb[half + i] = kotlin.math.sin(arg).toFloat()
        }
        val single = Tensor.fromFloatArray(emb, 1L, 256L).to(device = device, dtype = computeDtype)
        if (batchSize > 1) single.expand(batchSize.toLong(), 256L).contiguous() else single
    }

    private fun getOrPrepareCond(
        cond: Conditioning,
        frames: Int,
        batchSize: Int,
        device: Device,
    ): PreparedCondCache {
        val entry = cond.firstOrNull() ?: error("ACE Music Flash requires non-empty conditioning")
        val key = PreparedCondKey(System.identityHashCode(entry.cond), frames, batchSize, device)
        preparedCache?.let { cur ->
            if (cur.key == key && !cur.text.isClosed && !cur.fixed.isClosed && !cur.music.isClosed) {
                return cur
            }
        }
        clearPreparedCache()

        val promptRaw = entry.cond
        val lyricsRaw = entry.metadata["lyrics"] as? Tensor
            ?: error("ACE Music Flash conditioning missing 'lyrics' tensor (use TextEncodeAceMusicFlash)")
        val codesRaw = entry.metadata["audio_codes"] as? Tensor
            ?: error("ACE Music Flash conditioning missing 'audio_codes' tensor (use TextEncodeAceMusicFlash)")

        val prepared = untrackedScope {
            tensorScope {
                val prompt = promptRaw.to(device = device, dtype = computeDtype)
                val lyrics = lyricsRaw.to(device = device, dtype = computeDtype)
                val codes = codesRaw.to(device = device, dtype = DType.INT64)

                val paddedFrames = frames + (frames % 2)
                val silenceLatents = weights.weight("$p.silence_latents", device, computeDtype) // [1, 10000, 128]
                val silenceLen = silenceLatents.size(1).toInt()

                val silPosArr = LongArray(paddedFrames) { (it % silenceLen).toLong() }
                val maskArr = LongArray(paddedFrames) { if (it < frames) 1L else 0L }
                val markArr = LongArray(paddedFrames) { if (it % 5 == 0) min(it / 5 + 1, 4095).toLong() else 0L }
                val codeLen = codes.size(1).toInt().coerceAtLeast(1)
                val codePosArr = LongArray(paddedFrames) { min(it, codeLen - 1).toLong() }

                val silIdx = Tensor.fromLongArray(silPosArr, paddedFrames.toLong()).to(device)
                val source = silenceLatents.indexSelect(1, silIdx) // [1, paddedFrames, 128]

                val maskIdx = Tensor.fromLongArray(maskArr, paddedFrames.toLong()).to(device)
                val markIdx = Tensor.fromLongArray(markArr, paddedFrames.toLong()).to(device)
                val maskEmb = Tensor.embedding(weights.weight("$p.embeddings.mask_embed.weight", device, computeDtype), maskIdx).unsqueeze(0)
                val timeEmb = Tensor.embedding(weights.weight("$p.embeddings.time_embed.weight", device, computeDtype), markIdx).unsqueeze(0)

                val srcProj = weights.linear("$p.src_proj", source, device, computeDtype)
                var fixed = Tensor.cat(listOf(srcProj, maskEmb, timeEmb), dim = -1) // [1, paddedFrames, 6144]
                if (batchSize > 1) fixed = fixed.expand(batchSize.toLong(), -1L, -1L).contiguous()

                val codeIdx = Tensor.fromLongArray(codePosArr, paddedFrames.toLong()).to(device)
                val selectedCodes = codes.indexSelect(1, codeIdx) // [B_c, paddedFrames]
                val musicEmb = Tensor.embedding(
                    weights.weight("$p.embeddings.hk_music_token_embed.weight", device, computeDtype),
                    selectedCodes,
                )
                var music = weights.linear("$p.embeddings.hk_music_token_pair_proj", musicEmb, device, computeDtype)
                if (music.size(0) != batchSize.toLong()) {
                    music = music.expand(batchSize.toLong(), -1L, -1L).contiguous()
                }

                val pProj = weights.linear("$p.prompt_proj", prompt, device, computeDtype)
                val lProj = weights.linear("$p.lyric_proj", lyrics, device, computeDtype)
                val nullTok = weights.weight("$p.vocal_ref_encoder.null_token", device, computeDtype)
                    .expand(pProj.size(0), -1L, -1L)
                var text = Tensor.cat(listOf(pProj, lProj, nullTok), dim = 1)
                if (text.size(0) != batchSize.toLong()) {
                    text = text.expand(batchSize.toLong(), -1L, -1L).contiguous()
                }

                keep(text); keep(fixed); keep(music)
                PreparedCondCache(key, text, fixed, music)
            }
        }
        preparedCache = prepared
        return prepared
    }

    /** Runs GatedDeltaNet linear attention, optionally also returning post-conv+silu `q [B, L, 16, 128]` for RefinerBlock. */
    private fun runLinearAttn(
        lp: String,
        h: Tensor,
        batchSize: Long,
        seqLen: Long,
        device: Device,
        returnQuery: Boolean,
    ): Pair<Tensor, Tensor?> = tensorScope {
        val ap = "$lp.linear_attn"
        val (proj, z) = weights.linearMulti(listOf("$ap.in_proj_qkv", "$ap.in_proj_z"), h, device, computeDtype)
        val a = weights.linear("$ap.in_proj_a", h, device, computeDtype)
        val b = weights.linear("$ap.in_proj_b", h, device, computeDtype)

        val convW = weights.weight("$ap.conv1d.weight", device, computeDtype)
        val convOut = proj.transpose(1, 2)
            .conv1d(convW, padding = 3, groups = convDim)
            .slice(2, 0L, seqLen)
            .silu()
            .transpose(1, 2) // [B, L, 6144]

        val q = convOut.slice(-1, 0L, keyDim.toLong())
            .reshape(batchSize, seqLen, linearNumKeyHeads.toLong(), linearHeadDim.toLong())
        val k = convOut.slice(-1, keyDim.toLong(), (keyDim * 2).toLong())
            .reshape(batchSize, seqLen, linearNumKeyHeads.toLong(), linearHeadDim.toLong())
        val v = convOut.slice(-1, (keyDim * 2).toLong(), convDim.toLong())
            .reshape(batchSize, seqLen, linearNumValueHeads.toLong(), linearHeadDim.toLong())

        val aLog = weights.weight("$ap.A_log", device, DType.FLOAT32)
        val dtBias = weights.weight("$ap.dt_bias", device, DType.FLOAT32)
        val g = (-aLog.exp()) * (a.float32() + dtBias).softplus()
        val beta = b.sigmoid()

        val core = Tensor.chunkGatedDeltaRule(q, k, v, g, beta, chunkSize = 64)
        val normW = weights.weight("$ap.norm.weight", device, computeDtype)
        val normed = core.reshape(-1L, linearHeadDim.toLong()).rmsNorm(normW, rmsEps) *
            z.reshape(-1L, linearHeadDim.toLong()).silu()
        val out = weights.linear("$ap.out_proj", normed.reshape(batchSize, seqLen, valueDim.toLong()), device, computeDtype)

        keep(out)
        val qKeep = if (returnQuery) q.clone().also { keep(it) } else null
        out to qKeep
    }

    /** Runs bidirectional GatedAttention, optionally returning rotated `q [B, 8, L, 256]` for RefinerBlock. */
    private fun runFullAttn(
        lp: String,
        h: Tensor,
        batchSize: Long,
        seqLen: Long,
        cos: Tensor,
        sin: Tensor,
        device: Device,
        returnQuery: Boolean,
    ): Pair<Tensor, Tensor?> = tensorScope {
        val ap = "$lp.self_attn"
        val innerSize = numHeads.toLong() * headDim.toLong()
        val (qgRaw, kProj, vProj) = weights.linearMulti(
            listOf("$ap.q_proj", "$ap.k_proj", "$ap.v_proj"),
            h,
            device,
            computeDtype,
        )
        val qg = qgRaw.reshape(batchSize, seqLen, numHeads.toLong(), (headDim * 2).toLong())
        val qRaw = qg.slice(-1, 0L, headDim.toLong())
        val gate = qg.slice(-1, headDim.toLong(), (headDim * 2).toLong()).reshape(batchSize, seqLen, innerSize)

        val kRaw = kProj.reshape(batchSize, seqLen, numKvHeads.toLong(), headDim.toLong())
        val v = vProj.reshape(batchSize, seqLen, numKvHeads.toLong(), headDim.toLong()).transpose(1, 2)

        val qNorm = rmsNormAdd1(qRaw, "$ap.q_norm.weight", device).transpose(1, 2)
        val kNorm = rmsNormAdd1(kRaw, "$ap.k_norm.weight", device).transpose(1, 2)

        val q = applyPartialRope(qNorm, cos, sin)
        val k = applyPartialRope(kNorm, cos, sin)

        // DiT full attention is bidirectional (no causal mask!)
        val attn = Tensor.sdpa(q, k, v, isCausal = false)
            .transpose(1, 2).contiguous().reshape(batchSize, seqLen, innerSize)
        val out = weights.linear("$ap.o_proj", attn * gate.sigmoid(), device, computeDtype)

        keep(out)
        val qKeep = if (returnQuery) q.clone().also { keep(it) } else null
        out to qKeep
    }

    private fun runMlp(lp: String, x: Tensor, device: Device): Tensor = tensorScope {
        val h2 = rmsNormAdd1(x, "$lp.post_attention_layernorm.weight", device)
        val (gateRaw, up) = weights.linearMulti(listOf("$lp.mlp.gate_proj", "$lp.mlp.up_proj"), h2, device, computeDtype)
        weights.linear("$lp.mlp.down_proj", gateRaw.silu() * up, device, computeDtype)
    }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = tensorScope {
        val batchSize = x.size(0)
        val origFrames = x.size(2).toInt()
        val prep = getOrPrepareCond(cond, origFrames, batchSize.toInt(), device)

        var audio = x.to(device = device, dtype = computeDtype).transpose(1, 2) // [B, frames, 128]
        if (origFrames % 2 != 0) {
            val sil = weights.weight("$p.silence_latents", device, computeDtype)
            val tailIdx = (origFrames % sil.size(1).toInt()).toLong()
            val tail = sil.slice(1, tailIdx, tailIdx + 1L).expand(batchSize, 1L, 128L)
            audio = Tensor.cat(listOf(audio, tail), dim = 1)
        }

        val audioProj = weights.linear("$p.target_proj", audio, device, computeDtype)
        val audioIn = weights.linear("$p.proj_in", Tensor.cat(listOf(audioProj, prep.fixed), dim = -1), device, computeDtype) + prep.music

        val timestep = modelSampling.timestep(sigma)
        val tEmb = timestepEmbedding(timestep, batchSize.toInt(), device)
        val tMid = weights.linear("$p.t_embed.mlp.0", tEmb, device, computeDtype).silu()
        val timeTok = weights.linear("$p.t_embed.mlp.2", tMid, device, computeDtype).unsqueeze(1) // [B, 1, 2048]

        var h = Tensor.cat(listOf(prep.text, timeTok, audioIn), dim = 1)
        val totalLen = h.size(1)
        val audioStart = prep.text.size(1) + 1L
        val audioLen = totalLen - audioStart
        val (cos, sin) = computePartialRopeCosSin(totalLen.toInt(), device)

        for (i in 0 until numLayers) {
            val lp = "$p.layers.$i"
            val reverse = (i % 4 == 1)
            val isFullAttn = ((i + 1) % 4 == 0)
            val isRefiner = (i >= 18)

            val nextH = weights.withLayerOnDevice("$lp.", device) {
                tensorScope {
                    val xIn = if (!isRefiner && reverse) h.flip(1L) else h
                    val hNorm = rmsNormAdd1(xIn, "$lp.input_layernorm.weight", device)

                    val (attnOutRaw, qRefRaw) = if (isFullAttn) {
                        runFullAttn(lp, hNorm, batchSize, totalLen, cos, sin, device, returnQuery = isRefiner)
                    } else {
                        val scan = if (isRefiner && reverse) hNorm.flip(1L) else hNorm
                        val (linOut, linQ) = runLinearAttn(lp, scan, batchSize, totalLen, device, returnQuery = isRefiner)
                        if (isRefiner && reverse) {
                            linOut.flip(1L) to linQ?.flip(1L)
                        } else {
                            linOut to linQ
                        }
                    }

                    val attnOut = if (isRefiner) {
                        val qAudio = if (isFullAttn) {
                            // qRefRaw is [B, 8, L, 256]
                            qRefRaw!!.slice(2, audioStart, totalLen)
                        } else {
                            // qRefRaw is [B, L, 16, 128] -> [B, 16, L_audio, 128]
                            qRefRaw!!.slice(1, audioStart, totalLen).transpose(1, 2)
                        }
                        val heads = qAudio.size(1)
                        val width = qAudio.size(3)
                        val rKey = weights.weight("$lp.refiner_key", device, computeDtype)
                            .reshape(16L, heads, width).transpose(0, 1).unsqueeze(0).expand(batchSize, heads, 16L, width)
                        val rVal = weights.weight("$lp.refiner_value", device, computeDtype)
                            .reshape(16L, heads, width).transpose(0, 1).unsqueeze(0).expand(batchSize, heads, 16L, width)
                        val update = Tensor.sdpa(qAudio, rKey, rVal, isCausal = false)
                            .transpose(1, 2).contiguous().reshape(batchSize, audioLen, hiddenSize.toLong())
                        val scale = weights.weight("$lp.refiner_scale", Device.CPU, DType.FLOAT32).itemDouble()
                        val modAttn = attnOutRaw.clone()
                        modAttn.sliceAddInPlace(1L, audioStart, update, alpha = scale)
                        modAttn
                    } else {
                        attnOutRaw
                    }

                    val x1 = xIn + attnOut
                    val x2 = x1 + runMlp(lp, x1, device)
                    if (!isRefiner && reverse) x2.flip(1L) else x2
                }
            }
            release(h)
            h = nextH
        }

        val audioSlice = h.slice(1, audioStart, audioStart + origFrames.toLong())
        val finalNormed = rmsNormAdd1(audioSlice, "$p.final_norm.weight", device)
        val projOut = weights.linear("$p.proj_out", finalNormed, device, computeDtype)
        weights.linear("$p.flow_head", projOut, device, computeDtype).transpose(1, 2).contiguous()
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        AceMusicFlashModel(weights, newSampling, computeDtype, name)

    override fun withWeightStore(newWeights: WeightStore, suffix: String): DiffusionModel =
        AceMusicFlashModel(newWeights, modelSampling, computeDtype, "$name$suffix")
}
