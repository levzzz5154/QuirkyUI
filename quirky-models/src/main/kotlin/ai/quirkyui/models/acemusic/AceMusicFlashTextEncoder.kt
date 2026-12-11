package ai.quirkyui.models.acemusic

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.models.samplers.TextEncoderModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import org.yaml.snakeyaml.Yaml
import java.util.SplittableRandom
import kotlin.math.*

data class AceFlashStageSampling(
    val topK: Int,
    val topP: Double,
    val temperature: Double,
    val penaltyWindow: Int,
    val repetitionPenalty: Double,
)

/**
 * Pure Kotlin + QuirkyTorch port of ComfyUI's `AceMusicFlashTextEncoder` + `FlashLM`
 * (`comfy/text_encoders/ace_music_flash.py`).
 *
 * Houses three Qwen3.5 sub-models from the single checkpoint:
 * 1. `lm` (Looped 24-layer Qwen3.5-2B with `loop_depth` passes over layers `8..15`,
 *    orthogonalized loop-state injection, and tied 280,845-token embedding/LM head)
 *    for autoregressive `plan` (YAML), `abc` (score), and `music` (25 Hz semantic codes).
 * 2. `prompt_encoder` (24-layer Qwen3.5-0.8B) encoding formatted caption + YAML metadata.
 * 3. `lyrics_encoder` (24-layer Qwen3.5-0.8B) encoding detected language + lyrics.
 */
class AceMusicFlashTextEncoder(
    val lmWeights: WeightStore,
    val promptWeights: WeightStore,
    val lyricsWeights: WeightStore,
    val lmTokenizer: HfBpeTokenizer,
    val ditTokenizer: HfBpeTokenizer,
    val computeDtype: DType = DType.BFLOAT16,
    override val name: String = "ACE Music v1 Flash Text Encoder & LM",
) : TextEncoderModel {

    private val logger = LoggerFactory.getLogger(AceMusicFlashTextEncoder::class.java)

    override val weightStore: WeightStore get() = lmWeights
    override val isClosed: Boolean get() = lmWeights.isClosed || promptWeights.isClosed || lyricsWeights.isClosed

    override fun releaseWeights() {
        runCatching { lmWeights.close() }
        runCatching { promptWeights.close() }
        runCatching { lyricsWeights.close() }
    }

    companion object {
        const val INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
        const val MUSIC_START = 248077
        const val VOCAB = MUSIC_START + 32768 // 280845
        val STOPS = intArrayOf(248044, 248046)
        const val THINK_END = 248069
        const val FRAMES_PER_SECOND = 25
        const val INITIAL_STATE_CAPACITY = 24576

        val SAMPLING_DEFAULTS: Map<String, AceFlashStageSampling> = mapOf(
            "plan" to AceFlashStageSampling(topK = 30, topP = 0.9, temperature = 1.0, penaltyWindow = 0, repetitionPenalty = 1.0),
            "abc" to AceFlashStageSampling(topK = 30, topP = 0.9, temperature = 0.7, penaltyWindow = 100, repetitionPenalty = 1.005),
            "music" to AceFlashStageSampling(topK = 100, topP = 0.95, temperature = 1.0, penaltyWindow = 50, repetitionPenalty = 1.2),
        )

        private val BRACKET_TAG_RE = Regex("""\[[^\]]*]""")
        private val DURATION_LINE_RE = Regex("""(?m)^duration:.*$""")
        private val PLAN_BOUNDARY_RE = Regex("""(?m)^(keyscale|language|timesignature):|</think>""")
        private val ABC_KEY_HEADER_RE = Regex("""(?m)^K:[^\n]*\n""")

        /** Python-compatible `splitlines()` + per-line strip. */
        private fun splitLinesPython(text: String): List<String> {
            if (text.isEmpty()) return emptyList()
            val out = ArrayList<String>()
            var start = 0
            var i = 0
            val n = text.length
            while (i < n) {
                val c = text[i]
                if (c == '\n' || c == '\r') {
                    out.add(text.substring(start, i))
                    if (c == '\r' && i + 1 < n && text[i + 1] == '\n') i++
                    start = i + 1
                }
                i++
            }
            if (start < n) out.add(text.substring(start))
            return out
        }

        /** Matches Python `f"{duration:.15g}"`. */
        internal fun formatG15(v: Double): String {
            val raw = String.format(java.util.Locale.US, "%.15g", v)
            return if ('.' in raw && 'e' !in raw && 'E' !in raw) {
                raw.trimEnd('0').trimEnd('.')
            } else raw
        }

        fun buildChatPrompt(caption: String, lyrics: String, useAbc: Boolean, abc: String): Pair<String, Boolean> {
            val effUseAbc = useAbc || abc.isNotBlank()
            var normalized = splitLinesPython(lyrics).joinToString("\n") { it.trim() }
            if (BRACKET_TAG_RE.replace(normalized, "").trim().isEmpty()) {
                normalized = "[Instrumental]"
            }
            val userFull = "# Caption\n${caption.trim()}\n\n# Lyric\n$normalized\n"
            val user = if (userFull.length > 4096) userFull.substring(0, 4096) else userFull
            val chat = "<|im_start|>system\n# Instruction\n$INSTRUCTION<|im_end|>\n" +
                "<|im_start|>user\n$user\n\n# Reference\nnone\nuse_abc: $effUseAbc<|im_end|>\n<|im_start|>assistant\n"
            return chat to effUseAbc
        }
    }

    private val rmsEps = 1e-6
    private val ropeTheta = 10_000_000.0
    private val rotaryDim = 64
    private val headDim = 256
    private val numHeads = 8
    private val numKvHeads = 2
    private val linearNumKeyHeads = 16
    private val linearNumValueHeads = 16
    private val linearHeadDim = 128
    private val keyDim = linearNumKeyHeads * linearHeadDim // 2048
    private val valueDim = linearNumValueHeads * linearHeadDim // 2048
    private val convDim = keyDim * 2 + valueDim // 6144
    private val convKernelSize = 4

    private fun rmsNormAdd1(store: WeightStore, x: Tensor, weightKey: String, device: Device): Tensor = tensorScope {
        val w = store.weight(weightKey, device, computeDtype) + 1.0
        x.rmsNorm(w, rmsEps)
    }

    private fun computePartialRopeTable(capacity: Int, device: Device): Pair<Tensor, Tensor> = tensorScope {
        val half = rotaryDim / 2 // 32
        val invFreq = FloatArray(half) { i ->
            (1.0 / ropeTheta.pow((2.0 * i) / rotaryDim.toDouble())).toFloat()
        }
        val pos = Tensor.arange(capacity.toLong(), dtype = DType.FLOAT32, device = device).unsqueeze(1)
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

    // ---- Cached autoregressive FlashLM ----

    private sealed class VisitCache : AutoCloseable {
        class Linear(
            val convState: Tensor,      // [1, 6144, 3] computeDtype
            val recurrentState: Tensor, // [1, 16, 128, 128] FLOAT32
        ) : VisitCache() {
            override fun close() {
                if (!convState.isClosed) convState.close()
                if (!recurrentState.isClosed) recurrentState.close()
            }
        }

        class FullAttn(
            val kCache: Tensor, // [1, 2, capacity, 256] computeDtype
            val vCache: Tensor, // [1, 2, capacity, 256] computeDtype
        ) : VisitCache() {
            override fun close() {
                if (!kCache.isClosed) kCache.close()
                if (!vCache.isClosed) vCache.close()
            }
        }
    }

    private fun lmLayerStep(
        layerIdx: Int,
        x: Tensor,
        startPos: Int,
        seqLen: Int,
        cosSlice: Tensor,
        sinSlice: Tensor,
        cache: VisitCache,
        device: Device,
    ): Tensor {
        val lp = "text_encoders.lm.layers.$layerIdx"
        val isFullAttn = ((layerIdx + 1) % 4 == 0)
        return lmWeights.withLayerOnDevice("$lp.", device) {
            tensorScope {
                val h1 = rmsNormAdd1(lmWeights, x, "$lp.input_layernorm.weight", device)
                val attnOut = if (!isFullAttn) {
                    val linCache = cache as VisitCache.Linear
                    val ap = "$lp.linear_attn"
                    val (proj, z) = lmWeights.linearMulti(listOf("$ap.in_proj_qkv", "$ap.in_proj_z"), h1, device, computeDtype)
                    val a = lmWeights.linear("$ap.in_proj_a", h1, device, computeDtype)
                    val b = lmWeights.linear("$ap.in_proj_b", h1, device, computeDtype)
                    val convW = lmWeights.weight("$ap.conv1d.weight", device, computeDtype)
                    val aLog = lmWeights.weight("$ap.A_log", device, DType.FLOAT32)
                    val dtBias = lmWeights.weight("$ap.dt_bias", device, DType.FLOAT32)
                    val normW = lmWeights.weight("$ap.norm.weight", device, computeDtype)

                    if (startPos > 0 && seqLen == 1) {
                        val normed = Tensor.deltanetDecodeStep(
                            qkvProj = proj,
                            z = z,
                            a = a,
                            b = b,
                            convWeight = convW,
                            aLog = aLog,
                            dtBias = dtBias,
                            normWeight = normW,
                            convState = linCache.convState,
                            recurrentState = linCache.recurrentState,
                            numKeyHeads = linearNumKeyHeads,
                            numValueHeads = linearNumValueHeads,
                            keyHeadDim = linearHeadDim,
                            valueHeadDim = linearHeadDim,
                            eps = rmsEps,
                        )
                        lmWeights.linear("$ap.out_proj", normed, device, computeDtype)
                    } else {
                        // Prefill: save conv_state + recurrent_state
                        val mixedT = proj.transpose(1, 2) // [1, 6144, L]
                        val needPad = (convKernelSize - 1) - seqLen
                        val convInit = if (needPad > 0) {
                            mixedT.pad(longArrayOf(needPad.toLong(), 0L))
                        } else {
                            mixedT.slice(2, (seqLen - (convKernelSize - 1)).toLong(), seqLen.toLong())
                        }
                        linCache.convState.copyFromInPlace(convInit)

                        val convOut = mixedT.conv1d(convW, padding = convKernelSize - 1, groups = convDim)
                            .slice(2, 0L, seqLen.toLong())
                            .silu()
                            .transpose(1, 2) // [1, L, 6144]

                        val q = convOut.slice(-1, 0L, keyDim.toLong())
                            .reshape(1L, seqLen.toLong(), linearNumKeyHeads.toLong(), linearHeadDim.toLong())
                        val k = convOut.slice(-1, keyDim.toLong(), (keyDim * 2).toLong())
                            .reshape(1L, seqLen.toLong(), linearNumKeyHeads.toLong(), linearHeadDim.toLong())
                        val v = convOut.slice(-1, (keyDim * 2).toLong(), convDim.toLong())
                            .reshape(1L, seqLen.toLong(), linearNumValueHeads.toLong(), linearHeadDim.toLong())

                        val g = (-aLog.exp()) * (a.float32() + dtBias).softplus()
                        val beta = b.sigmoid()

                        val (core, finalState) = Tensor.chunkGatedDeltaRuleWithState(
                            q, k, v, g, beta, initialState = null, chunkSize = 64,
                        )
                        linCache.recurrentState.copyFromInPlace(finalState)
                        val normed = core.reshape(-1L, linearHeadDim.toLong()).rmsNorm(normW, rmsEps) *
                            z.reshape(-1L, linearHeadDim.toLong()).silu()
                        lmWeights.linear("$ap.out_proj", normed.reshape(1L, seqLen.toLong(), valueDim.toLong()), device, computeDtype)
                    }
                } else {
                    val attnCache = cache as VisitCache.FullAttn
                    val ap = "$lp.self_attn"
                    val innerSize = numHeads.toLong() * headDim.toLong()
                    val (qgRaw, kProj, vProj) = lmWeights.linearMulti(
                        listOf("$ap.q_proj", "$ap.k_proj", "$ap.v_proj"),
                        h1,
                        device,
                        computeDtype,
                    )
                    val qg = qgRaw.reshape(1L, seqLen.toLong(), numHeads.toLong(), (headDim * 2).toLong())
                    val qRaw = qg.slice(-1, 0L, headDim.toLong())
                    val gate = qg.slice(-1, headDim.toLong(), (headDim * 2).toLong()).reshape(1L, seqLen.toLong(), innerSize)

                    val kRaw = kProj.reshape(1L, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
                    val v = vProj.reshape(1L, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong()).transpose(1, 2)

                    val qNorm = rmsNormAdd1(lmWeights, qRaw, "$ap.q_norm.weight", device).transpose(1, 2)
                    val kNorm = rmsNormAdd1(lmWeights, kRaw, "$ap.k_norm.weight", device).transpose(1, 2)
                    val q = applyPartialRope(qNorm, cosSlice, sinSlice)
                    val k = applyPartialRope(kNorm, cosSlice, sinSlice)

                    attnCache.kCache.sliceCopyInPlace(2L, startPos.toLong(), k)
                    attnCache.vCache.sliceCopyInPlace(2L, startPos.toLong(), v)

                    val totalKvLen = (startPos + seqLen).toLong()
                    val kAll = attnCache.kCache.slice(2, 0L, totalKvLen)
                    val vAll = attnCache.vCache.slice(2, 0L, totalKvLen)

                    val isCausal = (seqLen > 1)
                    val attn = Tensor.sdpa(q, kAll, vAll, isCausal = isCausal)
                        .transpose(1, 2).contiguous().reshape(1L, seqLen.toLong(), innerSize)
                    lmWeights.linear("$ap.o_proj", attn * gate.sigmoid(), device, computeDtype)
                }

                val x1 = x + attnOut
                val h2 = rmsNormAdd1(lmWeights, x1, "$lp.post_attention_layernorm.weight", device)
                val (gateRaw, up) = lmWeights.linearMulti(
                    listOf("$lp.mlp.gate_proj", "$lp.mlp.up_proj"),
                    h2,
                    device,
                    computeDtype,
                )
                val mlpOut = lmWeights.linear("$lp.mlp.down_proj", gateRaw.silu() * up, device, computeDtype)
                x1 + mlpOut
            }
        }
    }

    private fun generateStage(
        prefix: String,
        limit: Int,
        stage: String,
        seed: Long,
        sampling: AceFlashStageSampling,
        loopDepth: Int,
        device: Device,
        checkCancelled: () -> Unit = {},
        onProgress: ((step: Int, total: Int) -> Unit)? = null,
    ): List<Int> {
        val prefixIds = lmTokenizer.encode(prefix)
        val isMusic = (stage == "music")
        val depth = loopDepth.coerceIn(1, 3)

        // Visited layers: 0..7 + (8..15)*depth + 16..23
        val visitedLayers = buildList {
            for (i in 0 until 8) add(i)
            repeat(depth) { for (i in 8 until 16) add(i) }
            for (i in 16 until 24) add(i)
        }
        val coreStarts = HashSet<Int>().apply {
            var v = 8
            while (v < visitedLayers.size - 8) {
                add(v)
                v += 8
            }
        }

        val capacity = min(prefixIds.size + limit, INITIAL_STATE_CAPACITY)
        require(prefixIds.size < capacity) {
            "ACE Music Flash prompt (${prefixIds.size} tokens) exceeds loop position table ($INITIAL_STATE_CAPACITY)"
        }
        val effLimit = min(limit, capacity - prefixIds.size)

        VramCoordinator.ensureOnDevice(lmWeights, device, reserveBytes = 2_000_000_000L)

        val caches = ArrayList<VisitCache>(visitedLayers.size)
        var ropeCos: Tensor? = null
        var ropeSin: Tensor? = null
        var lmScale: Tensor? = null
        var lmDecay: Tensor? = null
        var embedW: Tensor? = null
        var initStateW: Tensor? = null
        var musicHead: Tensor? = null
        var abcHead: Tensor? = null
        var planHead: Tensor? = null

        val origScale = lmWeights.opt("text_encoders.lm.scale")
        val origDecay = lmWeights.opt("text_encoders.lm.decay")
        val origEmbed = lmWeights.opt("text_encoders.lm.embed_tokens.weight")
        val origInitState = lmWeights.opt("text_encoders.lm.initial_state.weight")

        try {
            untrackedScope {
                for (layerIdx in visitedLayers) {
                    if ((layerIdx + 1) % 4 == 0) {
                        caches.add(
                            VisitCache.FullAttn(
                                kCache = Tensor.zeros(1L, numKvHeads.toLong(), capacity.toLong(), headDim.toLong(), dtype = computeDtype, device = device),
                                vCache = Tensor.zeros(1L, numKvHeads.toLong(), capacity.toLong(), headDim.toLong(), dtype = computeDtype, device = device),
                            )
                        )
                    } else {
                        caches.add(
                            VisitCache.Linear(
                                convState = Tensor.zeros(1L, convDim.toLong(), (convKernelSize - 1).toLong(), dtype = computeDtype, device = device),
                                recurrentState = Tensor.zeros(1L, linearNumValueHeads.toLong(), linearHeadDim.toLong(), linearHeadDim.toLong(), dtype = DType.FLOAT32, device = device),
                            )
                        )
                    }
                }
                val (c, s) = computePartialRopeTable(capacity, device)
                ropeCos = c; ropeSin = s
                lmScale = lmWeights.weight("text_encoders.lm.scale", device, computeDtype)
                lmDecay = lmWeights.weight("text_encoders.lm.decay", device, computeDtype)
                embedW = lmWeights.weight("text_encoders.lm.embed_tokens.weight", device, computeDtype)
                initStateW = lmWeights.weight("text_encoders.lm.initial_state.weight", device, computeDtype)

                // Prepare tied LM head weight on GPU
                val ew = embedW
                when {
                    isMusic -> {
                        val musicIds = LongArray(STOPS.size + (VOCAB - MUSIC_START)) { idx ->
                            if (idx < STOPS.size) STOPS[idx].toLong() else (MUSIC_START + idx - STOPS.size).toLong()
                        }
                        val idxT = Tensor.fromLongArray(musicIds, musicIds.size.toLong()).to(device)
                        musicHead = Tensor.embedding(ew, idxT)
                        idxT.close()
                    }
                    stage == "abc" -> {
                        abcHead = ew.slice(0, 0L, STOPS[0].toLong())
                    }
                    else -> {
                        planHead = ew
                    }
                }
            }

            val activeEmbedW = embedW!!
            val activeInitStateW = initStateW!!
            val activeScale = lmScale!!
            val activeDecay = lmDecay!!

            val rng = SplittableRandom(seed)
            val topK = if (sampling.topK > 0) sampling.topK else VOCAB
            val topP = if (sampling.topP > 0.0) sampling.topP else 1.0
            val temperature = sampling.temperature
            val window = if (sampling.penaltyWindow > 0 && sampling.repetitionPenalty != 1.0) {
                min(sampling.penaltyWindow, effLimit)
            } else 0
            val penalty = sampling.repetitionPenalty

            // Sliding window counts for repetition penalty (at most `window` entries!)
            val recentRing = if (window > 0) IntArray(window) { -1 } else IntArray(0)
            val recentCounts = HashMap<Int, Int>(window * 2 + 8)
            var ringPos = 0

            val history = ArrayList<Int>(min(effLimit, 4096))
            var curPos = 0
            var curTokens: IntArray = prefixIds

            val t0 = System.nanoTime()
            for (step in 0 until effLimit) {
                checkCancelled()
                val seqLen = curTokens.size

                val nextTokenId: Int = tensorScope {
                    val tokTensor = Tensor.fromLongArray(LongArray(seqLen) { curTokens[it].toLong() }, 1L, seqLen.toLong()).to(device)
                    val posTensor = Tensor.fromLongArray(LongArray(seqLen) { (curPos + it).toLong() }, 1L, seqLen.toLong()).to(device)

                    var x = Tensor.embedding(activeEmbedW, tokTensor)
                    val initial = Tensor.embedding(activeInitStateW, posTensor)
                    val cosSlice = ropeCos!!.slice(2, curPos.toLong(), (curPos + seqLen).toLong())
                    val sinSlice = ropeSin!!.slice(2, curPos.toLong(), (curPos + seqLen).toLong())

                    var write: Tensor? = null
                    var anchor: Tensor? = null
                    var norm: Tensor? = null

                    for (visit in visitedLayers.indices) {
                        if (visit in coreStarts) {
                            val first = (visit == 8)
                            if (first) {
                                val w = lmWeights.linear("text_encoders.lm.projection", x, device, computeDtype) * activeScale
                                val a = w.float32()
                                val n = (a * a).sum(longArrayOf(-1L), keepDim = true) + 1e-6
                                write = w; anchor = a; norm = n
                            }
                            val base = if (first) initial else x
                            val value = (base * activeDecay).float32()
                            val aCur = anchor!!
                            val nCur = norm!!
                            val wCur = write!!
                            val projDot = (value * aCur).sum(longArrayOf(-1L), keepDim = true) / nCur
                            val nextX = (value - projDot * aCur).to(computeDtype) + wCur
                            release(x)
                            x = nextX
                        }
                        val nextX = lmLayerStep(
                            layerIdx = visitedLayers[visit],
                            x = x,
                            startPos = curPos,
                            seqLen = seqLen,
                            cosSlice = cosSlice,
                            sinSlice = sinSlice,
                            cache = caches[visit],
                            device = device,
                        )
                        release(x)
                        x = nextX
                    }

                    val lastHidden = rmsNormAdd1(lmWeights, x.slice(1, (seqLen - 1).toLong(), seqLen.toLong()), "text_encoders.lm.norm.weight", device)
                    val headW = when {
                        isMusic -> musicHead!!
                        stage == "abc" -> abcHead!!
                        else -> planHead!!
                    }
                    val logits = lastHidden.linear(headW) // [1, 1, headVocab]

                    // Build sparse penalty arrays if penalty window is active
                    var penIdxArr: LongArray? = null
                    var penScaleArr: FloatArray? = null
                    if (window > 0 && recentCounts.isNotEmpty()) {
                        val nPen = recentCounts.size
                        penIdxArr = LongArray(nPen)
                        penScaleArr = FloatArray(nPen)
                        var pi = 0
                        for ((row, cnt) in recentCounts) {
                            penIdxArr[pi] = row.toLong()
                            val sc = if (penalty <= 1.0 || cnt * (ln(penalty) / ln(2.0)) < 128.0) {
                                penalty.pow(cnt.toDouble()).toFloat()
                            } else {
                                Float.POSITIVE_INFINITY
                            }
                            penScaleArr[pi] = sc
                            pi++
                        }
                    }

                    val sampledRow = Tensor.sampleLogitsTopKTopP(
                        logits = logits,
                        penaltyIndices = penIdxArr,
                        penaltyScales = penScaleArr,
                        topK = topK,
                        topP = topP,
                        temperature = temperature,
                        uniformSample = rng.nextDouble(),
                    ).toInt()

                    if (isMusic) {
                        if (sampledRow < STOPS.size) STOPS[sampledRow] else MUSIC_START + (sampledRow - STOPS.size)
                    } else {
                        sampledRow
                    }
                }

                curPos += seqLen
                curTokens = intArrayOf(nextTokenId)

                // Update sliding-window penalty ring
                if (window > 0) {
                    val evicted = recentRing[ringPos]
                    if (evicted >= 0) {
                        val prev = recentCounts[evicted] ?: 0
                        if (prev <= 1) recentCounts.remove(evicted) else recentCounts[evicted] = prev - 1
                    }
                    val row = if (isMusic) {
                        if (nextTokenId >= MUSIC_START) nextTokenId - MUSIC_START + STOPS.size
                        else if (nextTokenId == STOPS[1]) 1 else 0
                    } else nextTokenId
                    recentRing[ringPos] = row
                    recentCounts[row] = (recentCounts[row] ?: 0) + 1
                    ringPos = (ringPos + 1) % window
                }

                if (step % 8 == 7 || step + 1 == effLimit) {
                    onProgress?.invoke(step + 1, effLimit)
                }

                if (nextTokenId == STOPS[0] || nextTokenId == STOPS[1]) {
                    break
                }
                if (isMusic) {
                    history.add(nextTokenId - MUSIC_START)
                } else {
                    history.add(nextTokenId)
                }
                if (stage == "plan" && nextTokenId == THINK_END) {
                    break
                }
                if (stage == "abc" && "</abc>" in lmTokenizer.decode(history.takeLast(8), skipSpecialTokens = false)) {
                    break
                }
            }
            val elapsedSec = (System.nanoTime() - t0) / 1e9
            logger.info(
                "ACE Music Flash LM [{}] generated {} tokens in {}s ({} tok/s)",
                stage, history.size, String.format("%.2f", elapsedSec),
                String.format("%.1f", history.size / elapsedSec.coerceAtLeast(1e-3)),
            )
            return history
        } finally {
            caches.forEach { it.close() }
            ropeCos?.close()
            ropeSin?.close()
            if (lmScale != null && lmScale !== origScale) lmScale.close()
            if (lmDecay != null && lmDecay !== origDecay) lmDecay.close()
            if (embedW != null && embedW !== origEmbed) embedW.close()
            if (initStateW != null && initStateW !== origInitState) initStateW.close()
            musicHead?.close()
            if (abcHead != null && abcHead !== origEmbed && abcHead !== embedW) {
                abcHead.close()
            }
            if (device.isCuda) {
                TorchRuntime.emptyCache()
            }
        }
    }

    // ---- Plan & ABC orchestration ----

    @Suppress("UNCHECKED_CAST")
    private fun parsePlanYaml(planText: String): Map<String, Any?> {
        val body = planText.removePrefix("<think>").removeSuffix("</think>").trim()
        val parsed = Yaml().load<Any?>(body)
        if (parsed !is Map<*, *>) {
            throw IllegalArgumentException("Expected a YAML mapping in the ACE Music Flash plan")
        }
        val out = LinkedHashMap<String, Any?>()
        for ((k, v) in parsed) {
            if (k != null) out[k.toString()] = v
        }
        return out
    }

    private fun resolvePlan(
        chat: String,
        suppliedPlan: String,
        duration: Double,
        seed: Long,
        samplingMap: Map<String, AceFlashStageSampling>,
        loopDepth: Int,
        device: Device,
        checkCancelled: () -> Unit,
    ): Pair<String, Map<String, Any?>> {
        val durationLine = "duration: ${formatG15(duration)}"
        val trimmed = suppliedPlan.trim()
        if (trimmed.isNotEmpty()) {
            var body = trimmed.removePrefix("<think>").removeSuffix("</think>").trim()
            body = if (DURATION_LINE_RE.containsMatchIn(body)) {
                DURATION_LINE_RE.replace(body, durationLine)
            } else {
                "$body\n$durationLine"
            }
            val wrapped = "<think>\n$body\n</think>"
            return wrapped to parsePlanYaml(wrapped)
        }

        val planSampling = samplingMap["plan"] ?: SAMPLING_DEFAULTS.getValue("plan")
        var lastError: Throwable? = null
        for (attempt in 0 until 5) {
            val attemptSeed = seed + attempt * 1_000_003L
            val ids = generateStage(chat, 1024, "plan", attemptSeed, planSampling, loopDepth, device, checkCancelled)
            var plan = lmTokenizer.decode(ids, skipSpecialTokens = false)
            val field = DURATION_LINE_RE.find(plan)
            if (plan.endsWith("</think>") && (field == null || field.value != durationLine)) {
                val boundary = field ?: PLAN_BOUNDARY_RE.find(plan)
                if (boundary != null) {
                    val partial = plan.substring(0, boundary.range.first) + durationLine + "\n"
                    val restIds = generateStage(chat + partial, 1024, "plan", attemptSeed, planSampling, loopDepth, device, checkCancelled)
                    plan = partial + lmTokenizer.decode(restIds, skipSpecialTokens = false)
                }
            }
            try {
                if (!plan.endsWith("</think>")) {
                    throw IllegalStateException("ACE Music Flash did not finish the plan")
                }
                val meta = parsePlanYaml(plan)
                return plan to meta
            } catch (t: Throwable) {
                lastError = t
                logger.warn("ACE Music Flash plan attempt {}/5 failed: {}", attempt + 1, t.message)
            }
        }
        throw IllegalStateException("ACE Music Flash failed to generate a valid YAML plan after 5 attempts", lastError)
    }

    private fun generateAbcScore(
        chat: String,
        plan: String,
        maxTokens: Int,
        seed: Long,
        abcSampling: AceFlashStageSampling,
        loopDepth: Int,
        device: Device,
        checkCancelled: () -> Unit,
        onProgress: ((step: Int, total: Int) -> Unit)? = null,
    ): String {
        val prefix = "$chat$plan\n<abc>\n"
        val ids = generateStage(prefix, maxTokens, "abc", seed, abcSampling, loopDepth, device, checkCancelled, onProgress)
        val score = lmTokenizer.decode(ids, skipSpecialTokens = false)
        if ("</abc>" in score) {
            return score.substringBefore("</abc>")
        }
        val header = ABC_KEY_HEADER_RE.find(score)
        val bar = score.lastIndexOf('|')
        return if (header != null && bar >= header.range.last + 1) {
            score.substring(0, bar + 1) + "\n"
        } else ""
    }

    // ---- 0.8B Qwen3.5 Encoders (prompt_encoder & lyrics_encoder) ----

    private fun runQwen35EncoderTower(
        store: WeightStore,
        towerPrefix: String,
        text: String,
        maxTokens: Int,
        device: Device,
    ): Tensor {
        VramCoordinator.ensureOnDevice(store, device, reserveBytes = 1_500_000_000L)
        val rawIds = ditTokenizer.encode(text)
        val seqLen = min(rawIds.size, maxTokens).coerceAtLeast(1)
        val ids = if (rawIds.isEmpty()) longArrayOf(0L) else LongArray(seqLen) { rawIds[it].toLong() }

        return untrackedScope {
            tensorScope {
                val embedW = store.weight("$towerPrefix.embed_tokens.weight", device, computeDtype)
                val idsT = Tensor.fromLongArray(ids, 1L, seqLen.toLong()).to(device)
                var x = Tensor.embedding(embedW, idsT)
                val (cos, sin) = computePartialRopeTable(seqLen, device)

                for (i in 0 until 24) {
                    val lp = "$towerPrefix.layers.$i"
                    val isFullAttn = ((i + 1) % 4 == 0)
                    val nextX = store.withLayerOnDevice("$lp.", device) {
                        tensorScope {
                            val h1 = rmsNormAdd1(store, x, "$lp.input_layernorm.weight", device)
                            val attnOut = if (!isFullAttn) {
                                val ap = "$lp.linear_attn"
                                val (proj, z) = store.linearMulti(listOf("$ap.in_proj_qkv", "$ap.in_proj_z"), h1, device, computeDtype)
                                val a = store.linear("$ap.in_proj_a", h1, device, computeDtype)
                                val b = store.linear("$ap.in_proj_b", h1, device, computeDtype)
                                val convW = store.weight("$ap.conv1d.weight", device, computeDtype)
                                val convOut = proj.transpose(1, 2)
                                    .conv1d(convW, padding = 3, groups = convDim)
                                    .slice(2, 0L, seqLen.toLong())
                                    .silu()
                                    .transpose(1, 2)
                                val q = convOut.slice(-1, 0L, keyDim.toLong())
                                    .reshape(1L, seqLen.toLong(), linearNumKeyHeads.toLong(), linearHeadDim.toLong())
                                val k = convOut.slice(-1, keyDim.toLong(), (keyDim * 2).toLong())
                                    .reshape(1L, seqLen.toLong(), linearNumKeyHeads.toLong(), linearHeadDim.toLong())
                                val v = convOut.slice(-1, (keyDim * 2).toLong(), convDim.toLong())
                                    .reshape(1L, seqLen.toLong(), linearNumValueHeads.toLong(), linearHeadDim.toLong())
                                val aLog = store.weight("$ap.A_log", device, DType.FLOAT32)
                                val dtBias = store.weight("$ap.dt_bias", device, DType.FLOAT32)
                                val g = (-aLog.exp()) * (a.float32() + dtBias).softplus()
                                val beta = b.sigmoid()
                                val core = Tensor.chunkGatedDeltaRule(q, k, v, g, beta, chunkSize = 64)
                                val normW = store.weight("$ap.norm.weight", device, computeDtype)
                                val normed = core.reshape(-1L, linearHeadDim.toLong()).rmsNorm(normW, rmsEps) *
                                    z.reshape(-1L, linearHeadDim.toLong()).silu()
                                store.linear("$ap.out_proj", normed.reshape(1L, seqLen.toLong(), valueDim.toLong()), device, computeDtype)
                            } else {
                                val ap = "$lp.self_attn"
                                val innerSize = numHeads.toLong() * headDim.toLong()
                                val (qgRaw, kProj, vProj) = store.linearMulti(
                                    listOf("$ap.q_proj", "$ap.k_proj", "$ap.v_proj"),
                                    h1,
                                    device,
                                    computeDtype,
                                )
                                val qg = qgRaw.reshape(1L, seqLen.toLong(), numHeads.toLong(), (headDim * 2).toLong())
                                val qRaw = qg.slice(-1, 0L, headDim.toLong())
                                val gate = qg.slice(-1, headDim.toLong(), (headDim * 2).toLong()).reshape(1L, seqLen.toLong(), innerSize)
                                val kRaw = kProj.reshape(1L, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong())
                                val v = vProj.reshape(1L, seqLen.toLong(), numKvHeads.toLong(), headDim.toLong()).transpose(1, 2)
                                val qNorm = rmsNormAdd1(store, qRaw, "$ap.q_norm.weight", device).transpose(1, 2)
                                val kNorm = rmsNormAdd1(store, kRaw, "$ap.k_norm.weight", device).transpose(1, 2)
                                val q = applyPartialRope(qNorm, cos, sin)
                                val k = applyPartialRope(kNorm, cos, sin)
                                val attn = Tensor.sdpa(q, k, v, isCausal = seqLen > 1)
                                    .transpose(1, 2).contiguous().reshape(1L, seqLen.toLong(), innerSize)
                                store.linear("$ap.o_proj", attn * gate.sigmoid(), device, computeDtype)
                            }
                            val x1 = x + attnOut
                            val h2 = rmsNormAdd1(store, x1, "$lp.post_attention_layernorm.weight", device)
                            val (gateRaw, up) = store.linearMulti(
                                listOf("$lp.mlp.gate_proj", "$lp.mlp.up_proj"),
                                h2,
                                device,
                                computeDtype,
                            )
                            val mlpOut = store.linear("$lp.mlp.down_proj", gateRaw.silu() * up, device, computeDtype)
                            x1 + mlpOut
                        }
                    }
                    release(x)
                    x = nextX
                }
                rmsNormAdd1(store, x, "$towerPrefix.norm.weight", device).float32().cpu()
            }
        }
    }

    // ---- Public API used by AceMusicFlashGenerateABC & TextEncodeAceMusicFlash ----

    /** Generates `(abcScore, yamlPlanBody)` matching `AceMusicFlashGenerateABC`. */
    fun generateAbc(
        caption: String,
        lyrics: String,
        duration: Double,
        seed: Long,
        suppliedPlan: String = "",
        maxAbcTokens: Int = 8192,
        sampling: Map<String, AceFlashStageSampling> = SAMPLING_DEFAULTS,
        loopDepth: Int = 2,
        checkCancelled: () -> Unit = {},
        onProgress: ((step: Int, total: Int) -> Unit)? = null,
    ): Pair<String, String> {
        val device = Device.default()
        val (chat, _) = buildChatPrompt(caption, lyrics, useAbc = true, abc = "")
        val (plan, _) = resolvePlan(chat, suppliedPlan, duration, seed, sampling, loopDepth, device, checkCancelled)
        val abcSampling = sampling["abc"] ?: SAMPLING_DEFAULTS.getValue("abc")
        val score = generateAbcScore(chat, plan, maxAbcTokens, seed, abcSampling, loopDepth, device, checkCancelled, onProgress)
        val cleanPlan = plan.removePrefix("<think>").removeSuffix("</think>").trim()
        return score to cleanPlan
    }

    /** Generates `(Conditioning, actualSeconds)` matching `TextEncodeAceMusicFlash`. */
    fun encodeMusic(
        caption: String,
        lyrics: String,
        duration: Double,
        seed: Long,
        useAbc: Boolean = false,
        suppliedPlan: String = "",
        suppliedAbc: String = "",
        sampling: Map<String, AceFlashStageSampling> = SAMPLING_DEFAULTS,
        loopDepth: Int = 2,
        checkCancelled: () -> Unit = {},
        onProgress: ((step: Int, total: Int) -> Unit)? = null,
    ): Pair<Conditioning, Double> {
        val device = Device.default()
        val (chat, effUseAbc) = buildChatPrompt(caption, lyrics, useAbc, suppliedAbc)
        val (plan, meta) = resolvePlan(chat, suppliedPlan, duration, seed, sampling, loopDepth, device, checkCancelled)

        var prefix = "$chat$plan"
        if (effUseAbc) {
            var score = suppliedAbc
            if (score.isBlank()) {
                val abcSampling = sampling["abc"] ?: SAMPLING_DEFAULTS.getValue("abc")
                score = generateAbcScore(chat, plan, 8192, seed, abcSampling, loopDepth, device, checkCancelled)
            }
            if (score.isNotEmpty()) {
                prefix += "\n<abc>\n$score</abc>"
            } else {
                prefix = prefix.replace("use_abc: true<|im_end|>", "use_abc: false<|im_end|>")
            }
        }

        val musicLimit = max(1, floor(duration * FRAMES_PER_SECOND.toDouble()).toInt())
        val musicSampling = sampling["music"] ?: SAMPLING_DEFAULTS.getValue("music")
        val codes = generateStage(prefix + "\n\n", musicLimit, "music", seed + 1L, musicSampling, loopDepth, device, checkCancelled, onProgress)
        if (codes.isEmpty()) {
            throw IllegalStateException("ACE Music Flash ended the music sequence before producing audio codes")
        }

        val words = BRACKET_TAG_RE.replace(lyrics, " ").trim()
        var language = if (words.isNotEmpty()) {
            (meta["language"]?.toString() ?: "").split(",")[0].trim()
        } else "zxx"
        if (words.isNotEmpty() && language.lowercase() in setOf("", "unknown", "und", "zxx", "none", "null", "n/a")) {
            language = "en"
        }

        val rawCaption = meta["caption"] as? String
        val effCaption = if (rawCaption == null || rawCaption.trim().lowercase() in setOf("", "n/a", "none", "null")) {
            caption
        } else rawCaption

        val rawMeter = (meta["timesignature"]?.toString() ?: "").trim()
        val meter = if (rawMeter.lowercase() in setOf("", "n/a", "none", "null")) "N/A" else rawMeter
        val bpmVal = meta["bpm"]?.toString()?.takeIf { it.isNotBlank() } ?: "N/A"
        val keyscaleVal = meta["keyscale"]?.toString()?.takeIf { it.isNotBlank() } ?: "N/A"

        val promptText = "# Instruction\n$INSTRUCTION\n\n# Caption\n$effCaption\n\n# Metas\n" +
            "- bpm: $bpmVal\n- timesignature: $meter\n- keyscale: $keyscaleVal\n" +
            "- duration: ${ceil(duration).toInt()} seconds\n<|endoftext|>\n"
        val lyricText = "# Languages\n$language\n\n# Lyric\n$lyrics<|endoftext|>\n"

        val promptEmbed = runQwen35EncoderTower(promptWeights, "text_encoders.prompt_encoder", promptText, 512, device)
        val lyricsEmbed = runQwen35EncoderTower(lyricsWeights, "text_encoders.lyrics_encoder", lyricText, 2048, device)
        val codesTensor = untrackedScope {
            Tensor.fromLongArray(LongArray(codes.size) { codes[it].toLong() }, 1L, codes.size.toLong())
        }

        val conditioning = listOf(
            ConditioningEntry(
                cond = promptEmbed,
                metadata = mapOf(
                    "lyrics" to lyricsEmbed,
                    "audio_codes" to codesTensor,
                ),
            )
        )
        val seconds = codes.size.toDouble() / FRAMES_PER_SECOND.toDouble()
        return conditioning to seconds
    }

    override fun encode(prompt: String, extraOptions: Map<String, Any?>): Conditioning {
        val lyrics = extraOptions["lyrics"] as? String ?: ""
        val duration = (extraOptions["duration"] as? Number)?.toDouble() ?: 30.0
        val seed = (extraOptions["seed"] as? Number)?.toLong() ?: 0L
        val useAbc = extraOptions["use_abc"] as? Boolean ?: false
        val plan = extraOptions["plan"] as? String ?: ""
        val abc = extraOptions["abc"] as? String ?: ""
        val loopDepth = (extraOptions["loop_depth"] as? Number)?.toInt() ?: 2
        return encodeMusic(
            caption = prompt,
            lyrics = lyrics,
            duration = duration,
            seed = seed,
            useAbc = useAbc,
            suppliedPlan = plan,
            suppliedAbc = abc,
            loopDepth = loopDepth,
        ).first
    }
}
