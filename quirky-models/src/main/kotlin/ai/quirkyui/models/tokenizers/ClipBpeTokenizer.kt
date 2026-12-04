package ai.quirkyui.models.tokenizers

import ai.quirkyui.core.FolderPaths
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File

/**
 * Pure Kotlin CLIP Byte-Level BPE tokenizer matching OpenAI CLIP / OpenCLIP / ComfyUI `sd1_tokenizer`.
 */
class ClipBpeTokenizer(
    tokenizerDir: File = FolderPaths.resolveTokenizerDir("sd1_tokenizer"),
) {
    val bosTokenId = 49406
    val eosTokenId = 49407

    private val encoder: Map<String, Int>
    private val bpeRanks: Map<Pair<String, String>, Int>
    private val byteEncoder: Map<Int, Char>
    private val cache = HashMap<String, List<String>>()

    private val pattern = Regex(
        """<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
        RegexOption.IGNORE_CASE,
    )

    init {
        byteEncoder = buildBytesToUnicode()
        val vocabJson = Json.parseToJsonElement(File(tokenizerDir, "vocab.json").readText()).jsonObject
        encoder = HashMap<String, Int>(vocabJson.size).apply {
            for ((k, v) in vocabJson) put(k, v.jsonPrimitive.int)
        }
        val mergesLines = File(tokenizerDir, "merges.txt").readLines()
        val merges = mergesLines.drop(1).filter { it.isNotBlank() }.take(49152 - 256 - 2)
        bpeRanks = HashMap<Pair<String, String>, Int>(merges.size).apply {
            merges.forEachIndexed { idx, line ->
                val sp = line.split(' ')
                if (sp.size == 2) put(sp[0] to sp[1], idx)
            }
        }
    }

    private fun bpe(token: String): List<String> {
        cache[token]?.let { return it }
        if (token.isEmpty()) return emptyList()
        var word = MutableList(token.length) { i ->
            if (i == token.length - 1) "${token[i]}</w>" else token[i].toString()
        }
        while (word.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestPair: Pair<String, String>? = null
            for (i in 0 until word.size - 1) {
                val pair = word[i] to word[i + 1]
                val rank = bpeRanks[pair]
                if (rank != null && rank < bestRank) {
                    bestRank = rank
                    bestPair = pair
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
        cache[token] = word
        return word
    }

    fun encodeRaw(text: String): List<Int> {
        val cleaned = text.trim().replace(Regex("\\s+"), " ").lowercase()
        val ids = mutableListOf<Int>()
        for (match in pattern.findAll(cleaned)) {
            val piece = match.value
            if (piece == "<|startoftext|>") {
                ids.add(bosTokenId); continue
            }
            if (piece == "<|endoftext|>") {
                ids.add(eosTokenId); continue
            }
            val utf8 = piece.toByteArray(Charsets.UTF_8)
            val encoded = buildString(utf8.size) {
                for (b in utf8) append(byteEncoder[b.toInt() and 0xFF]!!)
            }
            for (bpeTok in bpe(encoded)) {
                encoder[bpeTok]?.let { ids.add(it) }
            }
        }
        return ids
    }

    /**
     * Tokenizes with ComfyUI prompt weights into chunks of length 77 (`[BOS, ...75 tokens..., EOS]`),
     * padded with [padTokenId] (`49407` for CLIP-L, `0` for OpenCLIP-G).
     */
    fun tokenizeWithWeights(text: String, padTokenId: Int = eosTokenId): List<Pair<IntArray, FloatArray>> {
        val parsed = PromptParser.parsePromptWeights(text)
        val flatTokens = mutableListOf<Pair<Int, Float>>()
        for ((segment, weight) in parsed) {
            for (id in encodeRaw(segment)) {
                flatTokens.add(id to weight)
            }
        }
        val chunks = mutableListOf<Pair<IntArray, FloatArray>>()
        val maxContent = 75
        var pos = 0
        do {
            val ids = IntArray(77) { padTokenId }
            val weights = FloatArray(77) { 1.0f }
            ids[0] = bosTokenId
            val end = minOf(pos + maxContent, flatTokens.size)
            var outIdx = 1
            for (i in pos until end) {
                ids[outIdx] = flatTokens[i].first
                weights[outIdx] = flatTokens[i].second
                outIdx++
            }
            ids[outIdx] = eosTokenId
            chunks.add(ids to weights)
            pos = end
        } while (pos < flatTokens.size)
        return chunks
    }

    companion object {
        fun buildBytesToUnicode(): Map<Int, Char> {
            val bs = mutableListOf<Int>()
            for (i in '!'.code..'~'.code) bs.add(i)
            for (i in '¡'.code..'¬'.code) bs.add(i)
            for (i in '®'.code..'ÿ'.code) bs.add(i)
            val cs = bs.toMutableList()
            var n = 0
            for (b in 0..255) {
                if (b !in bs) {
                    bs.add(b)
                    cs.add(256 + n)
                    n++
                }
            }
            val map = HashMap<Int, Char>(256)
            for (i in bs.indices) map[bs[i]] = cs[i].toChar()
            return map
        }
    }
}
