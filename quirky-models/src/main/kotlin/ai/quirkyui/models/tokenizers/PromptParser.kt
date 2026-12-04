package ai.quirkyui.models.tokenizers

/**
 * Parses ComfyUI prompt emphasis syntax:
 * - `(word)` -> weight *= 1.1
 * - `(word:1.35)` -> weight *= 1.35
 * - `\(escaped\)` -> literal parentheses
 */
object PromptParser {
    fun evaluateDynamicPrompts(text: String, rng: kotlin.random.Random = kotlin.random.Random.Default): String =
        ai.quirkyui.core.DynamicPromptEvaluator.evaluate(text, rng)

    fun parsePromptWeights(text: String): List<Pair<String, Float>> {
        val result = mutableListOf<Pair<String, Float>>()
        val roundBrackets = ArrayDeque<Int>()
        val sb = StringBuilder()

        fun flush() {
            if (sb.isNotEmpty()) {
                result.add(sb.toString() to 1.0f)
                sb.clear()
            }
        }

        fun multiplyRange(startIdx: Int, multiplier: Float) {
            for (i in startIdx until result.size) {
                val (s, w) = result[i]
                result[i] = s to (w * multiplier)
            }
        }

        var i = 0
        while (i < text.length) {
            val c = text[i]
            when {
                c == '\\' && i + 1 < text.length -> {
                    sb.append(text[i + 1])
                    i += 2
                }
                c == '(' -> {
                    flush()
                    roundBrackets.addLast(result.size)
                    i++
                }
                c == ')' && roundBrackets.isNotEmpty() -> {
                    // Check for :weight suffix inside the current buffer
                    val current = sb.toString()
                    val colonIdx = current.lastIndexOf(':')
                    val weight = if (colonIdx >= 0) {
                        val maybeNum = current.substring(colonIdx + 1).trim().toFloatOrNull()
                        if (maybeNum != null) {
                            sb.setLength(colonIdx)
                            maybeNum
                        } else 1.1f
                    } else 1.1f
                    flush()
                    val start = roundBrackets.removeLast()
                    multiplyRange(start, weight)
                    i++
                }
                else -> {
                    sb.append(c)
                    i++
                }
            }
        }
        flush()
        while (roundBrackets.isNotEmpty()) {
            val start = roundBrackets.removeLast()
            multiplyRange(start, 1.1f)
        }
        return if (result.isEmpty()) listOf("" to 1.0f) else result
    }
}
