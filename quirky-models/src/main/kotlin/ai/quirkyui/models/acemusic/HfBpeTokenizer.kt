package ai.quirkyui.models.acemusic

import ai.quirkyui.models.tokenizers.ClipBpeTokenizer
import kotlinx.serialization.json.*
import java.io.ByteArrayOutputStream
import java.text.Normalizer

/**
 * Pure Kotlin HuggingFace `tokenizer.json` Byte-Level BPE tokenizer supporting
 * embedded `ace_lm_tokenizer_json` and `ace_dit_tokenizer_json` tensors from
 * `Comfy-Org/ACE-Music-V1-Flash` checkpoints (NFC normalizer, Split regex, ByteLevel BPE,
 * added_tokens, and full UTF-8 ByteLevel decoding).
 */
class HfBpeTokenizer(
    private val encoder: Map<String, Int>,
    private val decoder: Map<Int, String>,
    private val addedTokens: Map<String, Int>,
    private val addedSpecialIds: Set<Int>,
    private val addedTokenStringsById: Map<Int, String>,
    private val bpeRanks: Map<Pair<String, String>, Int>,
    private val pattern: Regex,
    private val useNfc: Boolean,
) {
    private val byteEncoder = ClipBpeTokenizer.buildBytesToUnicode()
    private val byteDecoder: Map<Char, Byte> = HashMap<Char, Byte>(256).apply {
        for ((b, ch) in byteEncoder) put(ch, b.toByte())
    }
    private val addedRegex: Regex? = if (addedTokens.isNotEmpty()) {
        // Greedy longest-first matching for added/special tokens
        val alt = addedTokens.keys.sortedByDescending { it.length }.joinToString("|") { Regex.escape(it) }
        Regex(alt)
    } else null

    private val bpeCache = HashMap<String, List<String>>(4096)

    private fun bpe(token: String): List<String> {
        synchronized(bpeCache) {
            bpeCache[token]?.let { return it }
        }
        if (token.isEmpty()) return emptyList()
        var word = ArrayList<String>(token.length).apply {
            for (c in token) add(c.toString())
        }
        while (word.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestPair: Pair<String, String>? = null
            for (i in 0 until word.size - 1) {
                val p = word[i] to word[i + 1]
                val r = bpeRanks[p]
                if (r != null && r < bestRank) {
                    bestRank = r
                    bestPair = p
                }
            }
            if (bestPair == null) break
            val (first, second) = bestPair
            val next = ArrayList<String>(word.size)
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == first && word[i + 1] == second) {
                    next.add(first + second)
                    i += 2
                } else {
                    next.add(word[i])
                    i++
                }
            }
            word = next
        }
        synchronized(bpeCache) {
            if (bpeCache.size < 65_536) bpeCache[token] = word
        }
        return word
    }

    private fun encodeSegment(segment: String, out: MutableList<Int>) {
        if (segment.isEmpty()) return
        val normalized = if (useNfc) Normalizer.normalize(segment, Normalizer.Form.NFC) else segment
        for (match in pattern.findAll(normalized)) {
            val utf8 = match.value.toByteArray(Charsets.UTF_8)
            val mapped = buildString(utf8.size) {
                for (b in utf8) append(byteEncoder[b.toInt() and 0xFF]!!)
            }
            for (tok in bpe(mapped)) {
                encoder[tok]?.let { out.add(it) }
            }
        }
    }

    fun encode(text: String): IntArray {
        val ids = ArrayList<Int>(text.length / 2 + 16)
        val re = addedRegex
        if (re == null) {
            encodeSegment(text, ids)
        } else {
            var last = 0
            for (m in re.findAll(text)) {
                if (m.range.first > last) {
                    encodeSegment(text.substring(last, m.range.first), ids)
                }
                addedTokens[m.value]?.let { ids.add(it) }
                last = m.range.last + 1
            }
            if (last < text.length) {
                encodeSegment(text.substring(last), ids)
            }
        }
        return ids.toIntArray()
    }

    fun decode(ids: List<Int>, skipSpecialTokens: Boolean = true): String {
        val sb = StringBuilder()
        val byteBuf = ByteArrayOutputStream()

        fun flushBytes() {
            if (byteBuf.size() > 0) {
                sb.append(String(byteBuf.toByteArray(), Charsets.UTF_8))
                byteBuf.reset()
            }
        }

        for (id in ids) {
            if (skipSpecialTokens && id in addedSpecialIds) continue
            val addedStr = addedTokenStringsById[id]
            if (addedStr != null) {
                flushBytes()
                sb.append(addedStr)
                continue
            }
            val piece = decoder[id] ?: continue
            for (ch in piece) {
                val b = byteDecoder[ch]
                if (b != null) {
                    byteBuf.write(b.toInt() and 0xFF)
                } else {
                    flushBytes()
                    sb.append(ch)
                }
            }
        }
        flushBytes()
        return sb.toString()
    }

    companion object {
        private const val DEFAULT_QWEN35_REGEX =
            """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

        fun fromJsonBytes(bytes: ByteArray): HfBpeTokenizer =
            fromJsonString(String(bytes, Charsets.UTF_8))

        fun fromJsonString(rawJson: String): HfBpeTokenizer {
            val root = Json.parseToJsonElement(rawJson).jsonObject

            val normalizerType = root["normalizer"]?.takeIf { it !is JsonNull }?.jsonObject
                ?.get("type")?.jsonPrimitive?.contentOrNull
            val useNfc = normalizerType.equals("NFC", ignoreCase = true)

            // Extract split regex from pre_tokenizer if present
            var splitPatternStr: String? = null
            val preTok = root["pre_tokenizer"]?.takeIf { it !is JsonNull }?.jsonObject
            if (preTok != null) {
                val ptType = preTok["type"]?.jsonPrimitive?.contentOrNull
                val candidates = if (ptType == "Sequence") {
                    preTok["pretokenizers"]?.jsonArray?.mapNotNull { it as? JsonObject }.orEmpty()
                } else listOf(preTok)
                for (pt in candidates) {
                    if (pt["type"]?.jsonPrimitive?.contentOrNull == "Split") {
                        val patObj = pt["pattern"] as? JsonObject
                        val rx = patObj?.get("Regex")?.jsonPrimitive?.contentOrNull
                        if (!rx.isNullOrEmpty()) {
                            splitPatternStr = rx
                            break
                        }
                    }
                }
            }
            val compiledRegex = runCatching {
                Regex(splitPatternStr ?: DEFAULT_QWEN35_REGEX)
            }.getOrElse {
                Regex(DEFAULT_QWEN35_REGEX)
            }

            // Added tokens (note: exclude the 32768 music tokens from text matching regex if not needed, or include non-empty content)
            val addedTokens = LinkedHashMap<String, Int>()
            val addedSpecialIds = HashSet<Int>()
            val addedTokenStringsById = HashMap<Int, String>()
            root["added_tokens"]?.jsonArray?.forEach { el ->
                val obj = el.jsonObject
                val id = obj["id"]?.jsonPrimitive?.intOrNull ?: return@forEach
                val content = obj["content"]?.jsonPrimitive?.contentOrNull ?: return@forEach
                val special = obj["special"]?.jsonPrimitive?.booleanOrNull == true
                if (content.isNotEmpty()) {
                    // Only include non-audio added tokens in regex (audio tokens <audio_0>..32767 never appear in user text
                    // and putting 32768 branches in a Java regex would be slow!)
                    if (id < 248077) {
                        addedTokens[content] = id
                    }
                    addedTokenStringsById[id] = content
                    if (special) addedSpecialIds.add(id)
                }
            }

            // Model vocab & merges
            val model = root["model"]?.jsonObject ?: error("Missing 'model' in tokenizer.json")
            val vocabObj = model["vocab"]?.jsonObject ?: error("Missing 'model.vocab' in tokenizer.json")
            val encoder = HashMap<String, Int>(vocabObj.size * 4 / 3 + 16)
            val decoder = HashMap<Int, String>(vocabObj.size * 4 / 3 + 16)
            for ((tok, idEl) in vocabObj) {
                val id = idEl.jsonPrimitive.int
                encoder[tok] = id
                decoder[id] = tok
            }

            val mergesArr = model["merges"]?.jsonArray
            val bpeRanks = HashMap<Pair<String, String>, Int>((mergesArr?.size ?: 0) * 4 / 3 + 16)
            mergesArr?.forEachIndexed { idx, el ->
                when (el) {
                    is JsonPrimitive -> {
                        val s = el.content
                        val sp = s.indexOf(' ')
                        if (sp > 0 && sp < s.length - 1) {
                            bpeRanks[s.substring(0, sp) to s.substring(sp + 1)] = idx
                        }
                    }
                    is JsonArray -> {
                        if (el.size == 2) {
                            bpeRanks[el[0].jsonPrimitive.content to el[1].jsonPrimitive.content] = idx
                        }
                    }
                    else -> {}
                }
            }

            return HfBpeTokenizer(
                encoder = encoder,
                decoder = decoder,
                addedTokens = addedTokens,
                addedSpecialIds = addedSpecialIds,
                addedTokenStringsById = addedTokenStringsById,
                bpeRanks = bpeRanks,
                pattern = compiledRegex,
                useNfc = useNfc,
            )
        }
    }
}
