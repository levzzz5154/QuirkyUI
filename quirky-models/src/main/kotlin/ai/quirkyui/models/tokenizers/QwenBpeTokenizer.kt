package ai.quirkyui.models.tokenizers

import ai.quirkyui.core.FolderPaths
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File

/**
 * Pure Kotlin Qwen2.5 / Qwen3 Byte-Level BPE tokenizer reading ComfyUI's `qwen25_tokenizer`.
 */
class QwenBpeTokenizer(
    tokenizerDir: File = FolderPaths.resolveTokenizerDir("qwen25_tokenizer"),
) {
    val padTokenId = 151643
    val eosTokenId = 151645

    private val encoder: Map<String, Int>
    private val specialTokens: Map<String, Int>
    private val specialRegex: Regex?
    private val bpeRanks: Map<Pair<String, String>, Int>
    private val byteEncoder = ClipBpeTokenizer.buildBytesToUnicode()
    private val cache = HashMap<String, List<String>>()

    // Qwen2 / GPT-4 style pre-tokenization regex
    private val pattern = Regex(
        """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    init {
        val vocabJson = Json.parseToJsonElement(File(tokenizerDir, "vocab.json").readText()).jsonObject
        encoder = HashMap<String, Int>(vocabJson.size).apply {
            for ((k, v) in vocabJson) put(k, v.jsonPrimitive.int)
        }
        val specials = LinkedHashMap<String, Int>()
        val cfgFile = File(tokenizerDir, "tokenizer_config.json")
        if (cfgFile.exists()) {
            runCatching {
                val cfg = Json.parseToJsonElement(cfgFile.readText()).jsonObject
                val added = cfg["added_tokens_decoder"]?.jsonObject
                if (added != null) {
                    for ((idStr, infoEl) in added) {
                        val id = idStr.toIntOrNull() ?: continue
                        val content = infoEl.jsonObject["content"]?.jsonPrimitive?.content ?: continue
                        specials[content] = id
                    }
                }
            }
        }
        specials.putIfAbsent("<|endoftext|>", 151643)
        specials.putIfAbsent("<|im_start|>", 151644)
        specials.putIfAbsent("<|im_end|>", 151645)
        specialTokens = specials
        specialRegex = if (specials.isNotEmpty()) {
            Regex(specials.keys.sortedByDescending { it.length }.joinToString("|") { Regex.escape(it) })
        } else null

        val merges = File(tokenizerDir, "merges.txt").readLines().drop(1).filter { it.isNotBlank() }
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

    private fun encodePlainChunk(chunk: String, out: MutableList<Int>) {
        if (chunk.isEmpty()) return
        for (match in pattern.findAll(chunk)) {
            val utf8 = match.value.toByteArray(Charsets.UTF_8)
            val mapped = buildString(utf8.size) {
                for (b in utf8) append(byteEncoder[b.toInt() and 0xFF]!!)
            }
            for (tok in bpe(mapped)) {
                encoder[tok]?.let { out.add(it) }
            }
        }
    }

    fun encode(text: String, allowSpecialTokens: Boolean = false): IntArray {
        val ids = mutableListOf<Int>()
        val sr = if (allowSpecialTokens) specialRegex else null
        if (sr == null) {
            encodePlainChunk(text, ids)
        } else {
            var cursor = 0
            for (m in sr.findAll(text)) {
                if (m.range.first > cursor) {
                    encodePlainChunk(text.substring(cursor, m.range.first), ids)
                }
                specialTokens[m.value]?.let { ids.add(it) }
                cursor = m.range.last + 1
            }
            if (cursor < text.length) {
                encodePlainChunk(text.substring(cursor), ids)
            }
        }
        if (ids.isEmpty()) ids.add(padTokenId)
        return ids.toIntArray()
    }

    /** Strips ComfyUI weight parentheses syntax (since Anima sets Qwen3 weights to 1.0). */
    fun encodePrompt(text: String): IntArray {
        val plain = PromptParser.parsePromptWeights(text).joinToString("") { it.first }
        return encode(plain)
    }

    /**
     * Exact Krea 2 (`comfy/text_encoders/krea2.py`) prompt tokenization with system template.
     * Returns `(tokenIds, templateEndIndex)` where `templateEndIndex` slices off the system + user-opening prefix.
     */
    fun encodeKrea2Prompt(prompt: String): Pair<IntArray, Int> {
        val skipTemplate = prompt.startsWith("<|im_start|>")
        val formatted = if (skipTemplate) {
            prompt
        } else {
            "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n"
        }
        val ids = encode(formatted, allowSpecialTokens = true)

        // Exact match to Krea2TEModel.encode_token_weights prefix strip:
        // Find 2nd <|im_start|> (151644), then skip "user" (872) and "\n" (198) if present.
        var templateEnd = -1
        var countImStart = 0
        for (i in ids.indices) {
            if (ids[i] == 151644 && countImStart < 2) {
                templateEnd = i
                countImStart++
            }
        }
        if (templateEnd >= 0 && ids.size > templateEnd + 3) {
            if (ids[templateEnd + 1] == 872 && ids[templateEnd + 2] == 198) {
                templateEnd += 3
            }
        }
        val safeEnd = if (templateEnd in 0 until ids.size) templateEnd else 0
        return ids to safeEnd
    }
}
