package ai.quirkyui.models.tokenizers

import ai.quirkyui.core.FolderPaths
import kotlinx.serialization.json.*
import java.io.File

/**
 * Pure Kotlin Qwen3.5 Byte-Level BPE tokenizer reading ComfyUI's `qwen35_tokenizer`,
 * with exact special-token splitting (`<|im_start|>`, `<|im_end|>`, `<think>`, etc.)
 * and MOSS-Image's chat template formatting.
 */
class Qwen35Tokenizer(
    tokenizerDir: File = FolderPaths.resolveTokenizerDir("qwen35_tokenizer"),
) {
    private val encoder: Map<String, Int>
    private val specialTokens: Map<String, Int>
    private val specialRegex: Regex?
    private val bpeRanks: Map<Pair<String, String>, Int>
    private val byteEncoder = ClipBpeTokenizer.buildBytesToUnicode()
    private val cache = HashMap<String, List<String>>()

    private val pattern = Regex(
        """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    init {
        val vocabJson = Json.parseToJsonElement(File(tokenizerDir, "vocab.json").readText()).jsonObject
        encoder = HashMap<String, Int>(vocabJson.size).apply {
            for ((k, v) in vocabJson) put(k, v.jsonPrimitive.int)
        }
        val merges = File(tokenizerDir, "merges.txt").readLines().drop(1).filter { it.isNotBlank() }
        bpeRanks = HashMap<Pair<String, String>, Int>(merges.size).apply {
            merges.forEachIndexed { idx, line ->
                val sp = line.split(' ')
                if (sp.size == 2) put(sp[0] to sp[1], idx)
            }
        }

        val specials = LinkedHashMap<String, Int>()
        val cfgFile = File(tokenizerDir, "tokenizer_config.json")
        if (cfgFile.isFile) {
            val cfg = Json.parseToJsonElement(cfgFile.readText()).jsonObject
            cfg["added_tokens_decoder"]?.jsonObject?.forEach { (idStr, info) ->
                val id = idStr.toIntOrNull() ?: return@forEach
                val content = info.jsonObject["content"]?.jsonPrimitive?.contentOrNull ?: return@forEach
                if (content.isNotEmpty()) specials[content] = id
            }
        }
        specialTokens = specials
        specialRegex = if (specials.isNotEmpty()) {
            // Longest special tokens first so overlapping tags match greedily
            val alt = specials.keys.sortedByDescending { it.length }.joinToString("|") { Regex.escape(it) }
            Regex(alt)
        } else null
    }

    private fun bpe(token: String): List<String> {
        cache[token]?.let { return it }
        if (token.isEmpty()) return emptyList()
        var word = MutableList(token.length) { token[it].toString() }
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
        cache[token] = word
        return word
    }

    private fun encodeNormalSegment(segment: String, out: MutableList<Int>) {
        if (segment.isEmpty()) return
        for (match in pattern.findAll(segment)) {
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
        val ids = mutableListOf<Int>()
        val re = specialRegex
        if (re == null) {
            encodeNormalSegment(text, ids)
        } else {
            var last = 0
            for (m in re.findAll(text)) {
                if (m.range.first > last) {
                    encodeNormalSegment(text.substring(last, m.range.first), ids)
                }
                specialTokens[m.value]?.let { ids.add(it) }
                last = m.range.last + 1
            }
            if (last < text.length) {
                encodeNormalSegment(text.substring(last), ids)
            }
        }
        return ids.toIntArray()
    }

    /** Exact MOSS-Image chat template from ComfyUI `comfy/text_encoders/moss_image.py`. */
    fun encodeMossPrompt(text: String): IntArray {
        val formatted = if (text.startsWith("<|im_start|>")) {
            text
        } else {
            "<|im_start|>user\n${text.trim()}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        }
        return encode(formatted)
    }
}
