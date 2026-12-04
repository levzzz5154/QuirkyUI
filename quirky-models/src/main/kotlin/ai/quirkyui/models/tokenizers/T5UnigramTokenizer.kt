package ai.quirkyui.models.tokenizers

import ai.quirkyui.core.FolderPaths
import kotlinx.serialization.json.*
import java.io.File

/**
 * Pure Kotlin SentencePiece Unigram tokenizer reading HuggingFace `tokenizer.json`
 * (used for T5-XXL token IDs fed into Anima's LLMAdapter).
 */
class T5UnigramTokenizer(
    tokenizerDir: File = FolderPaths.resolveTokenizerDir("t5_tokenizer"),
) {
    val eosTokenId = 1
    val unkTokenId = 2
    private val pieces: Map<String, Pair<Int, Double>> // token -> (id, logProb)
    private val maxPieceLen: Int

    init {
        val root = Json.parseToJsonElement(File(tokenizerDir, "tokenizer.json").readText()).jsonObject
        val vocabArr = root["model"]!!.jsonObject["vocab"]!!.jsonArray
        val map = HashMap<String, Pair<Int, Double>>(vocabArr.size)
        var maxLen = 1
        vocabArr.forEachIndexed { idx, el ->
            val pair = el.jsonArray
            val tok = pair[0].jsonPrimitive.content
            val score = pair[1].jsonPrimitive.double
            map[tok] = idx to score
            if (tok.length > maxLen) maxLen = tok.length
        }
        pieces = map
        maxPieceLen = maxLen
    }

    fun encodeRaw(text: String): List<Int> {
        val normalized = text.trim().replace(Regex("\\s+"), " ")
        if (normalized.isEmpty()) return emptyList()
        val s = "\u2581" + normalized.replace(' ', '\u2581')
        val n = s.length
        val bestScore = DoubleArray(n + 1) { Double.NEGATIVE_INFINITY }
        val bestPrev = IntArray(n + 1) { -1 }
        val bestToken = IntArray(n + 1) { unkTokenId }
        bestScore[0] = 0.0

        for (i in 0 until n) {
            if (bestScore[i] == Double.NEGATIVE_INFINITY) continue
            var matched = false
            val maxEnd = minOf(n, i + maxPieceLen)
            for (end in (i + 1)..maxEnd) {
                val sub = s.substring(i, end)
                val hit = pieces[sub]
                if (hit != null) {
                    matched = true
                    val cand = bestScore[i] + hit.second
                    if (cand > bestScore[end]) {
                        bestScore[end] = cand
                        bestPrev[end] = i
                        bestToken[end] = hit.first
                    }
                }
            }
            if (!matched) {
                // Unknown single char fallback (try byte fallback <0xXX> or <unk>)
                val ch = s[i]
                val cand = bestScore[i] - 100.0
                if (cand > bestScore[i + 1]) {
                    bestScore[i + 1] = cand
                    bestPrev[i + 1] = i
                    bestToken[i + 1] = unkTokenId
                }
            }
        }

        val out = ArrayList<Int>()
        var cur = n
        while (cur > 0) {
            val prev = bestPrev[cur]
            if (prev < 0) break
            out.add(bestToken[cur])
            cur = prev
        }
        out.reverse()
        return out
    }

    /** Returns `(tokenIds, weights)` with trailing T5 EOS token `1` (matching ComfyUI `AnimaTokenizer`). */
    fun tokenizeWithWeights(text: String): Pair<IntArray, FloatArray> {
        val parsed = PromptParser.parsePromptWeights(text)
        val ids = mutableListOf<Int>()
        val weights = mutableListOf<Float>()
        for ((seg, w) in parsed) {
            for (id in encodeRaw(seg)) {
                ids.add(id)
                weights.add(w)
            }
        }
        ids.add(eosTokenId)
        weights.add(1.0f)
        return ids.toIntArray() to weights.toFloatArray()
    }
}
