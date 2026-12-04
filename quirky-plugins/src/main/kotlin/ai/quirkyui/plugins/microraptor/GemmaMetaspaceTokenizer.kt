package ai.quirkyui.plugins.microraptor

import kotlinx.serialization.json.*
import java.io.ByteArrayOutputStream
import java.text.Normalizer

/**
 * Pure Kotlin HuggingFace `tokenizer.json` SentencePiece-style Metaspace (`▁`) BPE tokenizer
 * with exact per-token character offsets `(start, end)` — built for Gemma 3 / T5Gemma 2 (262k vocab)
 * embedded directly as a U8 tensor inside `t5gemma2_270m_encoder.safetensors`.
 */
class GemmaMetaspaceTokenizer private constructor(
    private val vocab: Map<String, Int>,
    private val idToTokenMap: Map<Int, String>,
    private val mergeRanks: Map<Pair<String, String>, Int>,
    private val specialTokens: Map<String, Int>,
    private val specialRegex: Regex?,
    private val byteFallbackIds: IntArray,
    val bosTokenId: Int,
    val eosTokenId: Int,
    val padTokenId: Int,
    val unkTokenId: Int,
    private val addBos: Boolean,
    private val addPrefixSpace: Boolean,
    private val splitDigits: Boolean,
    val maxTokens: Int,
) {
    data class EncodedToken(
        val id: Int,
        val startOffset: Int,
        val endOffset: Int,
    )

    data class WeightedToken(
        val id: Int,
        val weight: Float,
    )

    private val bpeCache = HashMap<String, List<String>>()

    private fun bpeMerge(piece: String): List<String> {
        bpeCache[piece]?.let { return it }
        if (piece.isEmpty()) return emptyList()
        if (piece.length == 1) return listOf(piece)

        var symbols = ArrayList<String>(piece.length)
        var i = 0
        while (i < piece.length) {
            val cp = piece.codePointAt(i)
            val charCount = Character.charCount(cp)
            symbols.add(piece.substring(i, i + charCount))
            i += charCount
        }
        if (symbols.size <= 1) return symbols

        while (symbols.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestIdx = -1
            for (j in 0 until symbols.size - 1) {
                val r = mergeRanks[symbols[j] to symbols[j + 1]]
                if (r != null && r < bestRank) {
                    bestRank = r
                    bestIdx = j
                }
            }
            if (bestIdx < 0) break
            val first = symbols[bestIdx]
            val second = symbols[bestIdx + 1]
            val merged = first + second
            val next = ArrayList<String>(symbols.size)
            var j = 0
            while (j < symbols.size) {
                if (j < symbols.size - 1 && symbols[j] == first && symbols[j + 1] == second) {
                    next.add(merged)
                    j += 2
                } else {
                    next.add(symbols[j])
                    j++
                }
            }
            symbols = next
        }
        if (bpeCache.size < 65536) {
            bpeCache[piece] = symbols
        }
        return symbols
    }

    /**
     * Encodes [text] into token IDs with exact character spans `(startOffset, endOffset)` in [text].
     */
    fun encodeWithOffsets(text: String, truncateTo: Int = maxTokens): List<EncodedToken> {
        val out = ArrayList<EncodedToken>(minOf(truncateTo, text.length + 4))
        if (addBos && bosTokenId >= 0) {
            out.add(EncodedToken(bosTokenId, 0, 0))
        }
        if (text.isEmpty()) return out.take(truncateTo)

        // Split around added/special tokens (preserving exact char offsets in `text`)
        val sr = specialRegex
        var cursor = 0
        val segments = ArrayList<Triple<String, Int, Int?>>() // (substring, baseOffset, specialIdOrNull)
        if (sr != null) {
            for (m in sr.findAll(text)) {
                if (m.range.first > cursor) {
                    segments.add(Triple(text.substring(cursor, m.range.first), cursor, null))
                }
                val spId = specialTokens[m.value]
                if (spId != null) {
                    segments.add(Triple(m.value, m.range.first, spId))
                } else {
                    segments.add(Triple(m.value, m.range.first, null))
                }
                cursor = m.range.last + 1
            }
        }
        if (cursor < text.length) {
            segments.add(Triple(text.substring(cursor), cursor, null))
        }

        var isStartOfInput = true
        for ((seg, baseOff, specialId) in segments) {
            if (out.size >= truncateTo) break
            if (specialId != null) {
                out.add(EncodedToken(specialId, baseOff, baseOff + seg.length))
                isStartOfInput = false
                continue
            }
            if (seg.isEmpty()) continue
            encodePlainSegment(seg, baseOff, isStartOfInput && addPrefixSpace, out, truncateTo)
            isStartOfInput = false
        }
        return if (out.size > truncateTo) out.subList(0, truncateTo) else out
    }

    private fun encodePlainSegment(
        seg: String,
        baseOff: Int,
        prependSpace: Boolean,
        out: MutableList<EncodedToken>,
        limit: Int,
    ) {
        // Gemma3 / SentencePiece BPE replaces ' ' with '▁' (\u2581) and optionally splits digits & chunks on '▁'
        // Build mapped string + per-char original offset table
        val mapped = StringBuilder(seg.length + 1)
        val origStart = IntArray(seg.length + 1)
        val origEnd = IntArray(seg.length + 1)
        var mLen = 0
        if (prependSpace && seg[0] != ' ') {
            mapped.append(METASPACE)
            origStart[mLen] = baseOff
            origEnd[mLen] = baseOff
            mLen++
        }
        for (i in seg.indices) {
            val ch = seg[i]
            mapped.append(if (ch == ' ') METASPACE else ch)
            origStart[mLen] = baseOff + i
            origEnd[mLen] = baseOff + i + 1
            mLen++
        }
        val fullStr = mapped.toString()

        // Split into chunks matching Gemma3 pre-tokenizer:
        // If splitDigits: isolate individual ASCII digits; otherwise split before each '▁' (keep '▁' attached to following word)
        // Note: SentencePiece BPE with Metaspace runs BPE over the full normalized string (or split on digits/whitespace runs).
        // Checking whether any merge crosses a space boundary: in Gemma3 `tokenizer.json`,
        // pre_tokenizer is `Split(digits)` or `null` (full-string BPE with `Replace(" ", "▁")`).
        // Splitting on non-crossable boundaries only when `splitDigits` is enabled; for very long strings split on `▁` after whitespace only if no cross-space merge exists.
        val chunks = ArrayList<Pair<Int, Int>>() // [start, end) in fullStr
        if (splitDigits) {
            var curStart = 0
            for (i in 0 until mLen) {
                val c = fullStr[i]
                if (c in '0'..'9') {
                    if (i > curStart) chunks.add(curStart to i)
                    chunks.add(i to i + 1)
                    curStart = i + 1
                }
            }
            if (curStart < mLen) chunks.add(curStart to mLen)
        } else {
            chunks.add(0 to mLen)
        }

        for ((cStart, cEnd) in chunks) {
            if (out.size >= limit) break
            // Run exact full-chunk BPE (matching HF `normalizer=Replace(" ", "▁")` + BPE)
            val sub = fullStr.substring(cStart, cEnd)
            val pieces = bpeMerge(sub)
            var localOff = cStart
            for (tok in pieces) {
                if (out.size >= limit) break
                val tokEnd = (localOff + tok.length).coerceAtMost(mLen)
                val charA = if (localOff < mLen) origStart[localOff] else baseOff + seg.length
                val charB = if (tokEnd > localOff && tokEnd - 1 < mLen) origEnd[tokEnd - 1] else charA
                val id = vocab[tok]
                if (id != null) {
                    out.add(EncodedToken(id, charA, charB))
                } else {
                    // UTF-8 byte fallback: <0xXX>
                    val bytes = tok.toByteArray(Charsets.UTF_8)
                    for (b in bytes) {
                        if (out.size >= limit) break
                        val bid = byteFallbackIds[b.toInt() and 0xFF]
                        out.add(EncodedToken(if (bid >= 0) bid else unkTokenId, charA, charB))
                    }
                }
                localOff = tokEnd
            }
        }
    }

    /**
     * Exact port of `MicroraptorTokenizer.tokenize_with_weights`:
     * parses `(text:weight)` emphasis spans (allowing 1 level of nested parentheses like `(aris (blue archive):1.5)`),
     * tokenizes the full prompt as one string, and assigns each token the weight of any span its `(a, b)` offsets overlap.
     */
    fun tokenizeWithWeights(rawPrompt: String): List<WeightedToken> {
        val (cleanText, spans) = parseEmphasis(rawPrompt.trim())
        val encoded = encodeWithOffsets(cleanText, truncateTo = maxTokens)
        return encoded.map { tok ->
            var w = 1.0f
            for ((start, end, weight) in spans) {
                if (tok.startOffset < end && tok.endOffset > start) {
                    w = weight
                }
            }
            WeightedToken(tok.id, w)
        }
    }

    fun idToToken(id: Int): String = idToTokenMap[id] ?: ""

    fun decode(ids: IntArray, skipSpecialTokens: Boolean = true): String {
        val specialIds = if (skipSpecialTokens) specialTokens.values.toSet() else emptySet()
        val buf = ByteArrayOutputStream()
        for (id in ids) {
            if (skipSpecialTokens && id in specialIds) continue
            val tok = idToTokenMap[id] ?: continue
            if (tok.length == 6 && tok.startsWith("<0x") && tok.endsWith(">")) {
                val b = tok.substring(3, 5).toIntOrNull(16)
                if (b != null) {
                    buf.write(b)
                    continue
                }
            }
            buf.write(tok.replace(METASPACE, ' ').toByteArray(Charsets.UTF_8))
        }
        return buf.toString(Charsets.UTF_8)
    }

    companion object {
        const val METASPACE = '\u2581'
        const val DEFAULT_MAX_TOKENS = 256

        // Exact regex from Microraptor text_encoder.py:
        // r"\(((?:[^()]|\([^()]*\))+):\s*(\d*\.?\d+)\)"
        private val EMPHASIS_REGEX = Regex("""\(((?:[^()]|\([^()]*\))+):\s*(\d*\.?\d+)\)""")

        data class EmphasisSpan(val start: Int, val end: Int, val weight: Float)

        fun parseEmphasis(prompt: String): Pair<String, List<EmphasisSpan>> {
            val sb = StringBuilder(prompt.length)
            val spans = mutableListOf<EmphasisSpan>()
            var at = 0
            for (m in EMPHASIS_REGEX.findAll(prompt)) {
                sb.append(prompt, at, m.range.first)
                val inner = m.groupValues[1]
                val w = m.groupValues[2].toFloatOrNull() ?: 1.0f
                val start = sb.length
                sb.append(inner)
                spans.add(EmphasisSpan(start, sb.length, w))
                at = m.range.last + 1
            }
            sb.append(prompt, at, prompt.length)
            return sb.toString() to spans
        }

        /**
         * Parses a HuggingFace `tokenizer.json` string (including the 33 MB T5Gemma2 tokenizer JSON).
         */
        fun fromJsonString(jsonStr: String, maxTokens: Int = DEFAULT_MAX_TOKENS): GemmaMetaspaceTokenizer {
            val root = Json.parseToJsonElement(jsonStr).jsonObject
            val modelObj = root["model"]?.jsonObject ?: error("Missing 'model' in tokenizer.json")

            // 1. Vocab
            val vocabObj = modelObj["vocab"]?.jsonObject ?: error("Missing 'model.vocab' in tokenizer.json")
            val vocab = HashMap<String, Int>(vocabObj.size * 2)
            val idToTok = HashMap<Int, String>(vocabObj.size * 2)
            val byteFallback = IntArray(256) { -1 }
            for ((tok, idEl) in vocabObj) {
                val id = idEl.jsonPrimitive.int
                vocab[tok] = id
                idToTok[id] = tok
                if (tok.length == 6 && tok.startsWith("<0x") && tok.endsWith(">")) {
                    val b = tok.substring(3, 5).toIntOrNull(16)
                    if (b != null && b in 0..255) byteFallback[b] = id
                }
            }

            // 2. Added / Special tokens
            val specials = LinkedHashMap<String, Int>()
            root["added_tokens"]?.jsonArray?.forEach { el ->
                val obj = el.jsonObject
                val id = obj["id"]?.jsonPrimitive?.intOrNull ?: return@forEach
                val content = obj["content"]?.jsonPrimitive?.contentOrNull ?: return@forEach
                val isSpecial = obj["special"]?.jsonPrimitive?.booleanOrNull == true
                vocab.putIfAbsent(content, id)
                idToTok.putIfAbsent(id, content)
                if (isSpecial && content.isNotEmpty()) {
                    specials[content] = id
                }
            }
            val specialRegex = if (specials.isNotEmpty()) {
                Regex(specials.keys.sortedByDescending { it.length }.joinToString("|") { Regex.escape(it) })
            } else null

            // 3. Merges (supports both ["a", "b"] array entries AND "a b" string entries)
            val mergesArr = modelObj["merges"]?.jsonArray
            val mergeRanks = HashMap<Pair<String, String>, Int>((mergesArr?.size ?: 0) * 2)
            mergesArr?.forEachIndexed { idx, el ->
                when (el) {
                    is JsonArray -> if (el.size >= 2) {
                        mergeRanks[el[0].jsonPrimitive.content to el[1].jsonPrimitive.content] = idx
                    }
                    is JsonPrimitive -> {
                        val s = el.content
                        val sp = s.indexOf(' ')
                        if (sp > 0 && sp < s.length - 1) {
                            mergeRanks[s.substring(0, sp) to s.substring(sp + 1)] = idx
                        }
                    }
                    else -> {}
                }
            }

            // 4. Inspect post_processor / pre_tokenizer / normalizer flags
            val postJson = root["post_processor"]?.toString() ?: ""
            val preJson = root["pre_tokenizer"]?.toString() ?: ""
            val normJson = root["normalizer"]?.toString() ?: ""
            val addBos = postJson.contains("<bos>") || postJson.contains("TemplateProcessing")
            val addPrefixSpace = preJson.contains("prepend_scheme") && !preJson.contains("\"never\"") ||
                normJson.contains("Prepend")
            val splitDigits = preJson.contains("Digits")

            val bosId = vocab["<bos>"] ?: 2
            val eosId = vocab["<eos>"] ?: 1
            val padId = vocab["<pad>"] ?: 0
            val unkId = vocab["<unk>"] ?: 3

            return GemmaMetaspaceTokenizer(
                vocab = vocab,
                idToTokenMap = idToTok,
                mergeRanks = mergeRanks,
                specialTokens = specials,
                specialRegex = specialRegex,
                byteFallbackIds = byteFallback,
                bosTokenId = bosId,
                eosTokenId = eosId,
                padTokenId = padId,
                unkTokenId = unkId,
                addBos = addBos,
                addPrefixSpace = addPrefixSpace,
                splitDigits = splitDigits,
                maxTokens = maxTokens,
            )
        }
    }
}
