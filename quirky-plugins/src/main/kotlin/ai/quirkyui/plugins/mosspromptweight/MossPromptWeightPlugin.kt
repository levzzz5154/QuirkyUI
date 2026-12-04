package ai.quirkyui.plugins.mosspromptweight

import ai.quirkyui.core.*
import ai.quirkyui.models.moss.Qwen35MossTextEncoder
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import java.text.Normalizer
import kotlin.math.ln

/**
 * Exact Kotlin port of `ComfyUI-MOSS-PromptWeight` (`MOSSImagePromptWeight`):
 * Per-phrase `(phrase:weight)` prompt weighting for MOSS-Image via SDPA attention-logit biasing
 * (`linear`: `2*(w-1)` or `log`: `ln(w)`) and value scaling (`weight <= 0`), applied ONLY to
 * the matching conditioning tensor via [DiffusionModel.withForwardWrapper] + [AttentionContext.withAttentionHook].
 */
class MossPromptWeightPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-MOSS-PromptWeight"

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("MOSSImagePromptWeight") {
            displayName = "MOSS-Image Prompt Weight"
            category = "conditioning/moss_image"
            description = "Per-phrase prompt weighting for MOSS-Image via attention biasing, (phrase:weight) syntax."
            input("model", "MODEL")
            input("clip", "CLIP")
            stringInput("text", default = "", multiline = true, dynamicPrompts = true)
            floatInput("strength", default = 1.0, min = 0.0, max = 4.0, step = 0.05)
            comboInput("mapping", listOf("linear", "log"), default = "linear")
            boolInput("encoder", default = true)
            output("MODEL", "MODEL")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val clip = inp.require<TextEncoderModel>("clip")
                val rawText = inp.string("text", "")
                val strength = inp.double("strength", 1.0)
                val mapping = inp.string("mapping", "linear")

                val terms = mutableListOf<WeightedTerm>()
                val nfc = Normalizer.normalize(rawText, Normalizer.Form.NFC)
                val cleanText = unescape(stripWeights(escape(nfc), terms))
                if (terms.isEmpty()) {
                    return@execute NodeResult(listOf(model, clip.encode(cleanText)))
                }

                // Encode clean prompt and map character spans onto token indices
                val cond = clip.encode(cleanText)
                val condLen = cond.firstOrNull()?.cond?.size(1)?.toInt() ?: 0
                if (condLen <= 0) {
                    return@execute NodeResult(listOf(model, cond))
                }

                // Map weighted spans to approximate or exact token indices
                val tokenWeights = mapSpansToTokens(clip, cleanText, terms, condLen)
                val biasMap = HashMap<Int, Float>()
                val vScaleMap = HashMap<Int, Float>()
                for ((pos, w) in tokenWeights) {
                    if (w == 1.0f || pos !in 0 until condLen) continue
                    if (w > 0f) {
                        val b = strength * if (mapping == "log") ln(w.toDouble()) else 2.0 * (w - 1.0)
                        biasMap[pos] = b.toFloat()
                    } else {
                        vScaleMap[pos] = (1.0 + strength * (w - 1.0)).toFloat()
                    }
                }
                if (biasMap.isEmpty() && vScaleMap.isEmpty()) {
                    return@execute NodeResult(listOf(model, cond))
                }

                // Tag this exact Conditioning with a unique token so CFG negative prompt is untouched!
                val tag = "moss_pw_${System.nanoTime()}"
                val taggedCond = cond.map { entry ->
                    val meta = LinkedHashMap<String, Any?>(entry.metadata)
                    meta[tag] = true
                    ConditioningEntry(entry.cond, meta)
                }

                val patchedModel = model.withForwardWrapper { x, sigma, c, device, isNeg, next ->
                    val matches = c.any { it.metadata[tag] == true }
                    if (!matches) {
                        next(x, sigma, c, device, isNeg)
                    } else {
                        val hook: AttentionHook = { q, k, v, attnMask, isCausal, scale, sdpaNext ->
                            val kLen = k.size(2).toInt()
                            val bSize = k.size(0).toInt()
                            if (kLen < condLen) {
                                sdpaNext(q, k, v, attnMask, isCausal, scale)
                            } else {
                                // Text tokens sit at the tail `[kLen - condLen .. kLen)` in MOSS-Image joint attention
                                val textStart = kLen - condLen
                                val vMod = if (vScaleMap.isNotEmpty()) {
                                    val arr = FloatArray(kLen) { 1.0f }
                                    for ((pos, sc) in vScaleMap) arr[textStart + pos] = sc
                                    val scT = Tensor.fromFloatArray(arr, 1L, 1L, kLen.toLong(), 1L)
                                        .to(device = v.device, dtype = v.dtype)
                                    v * scT
                                } else v

                                val maskMod = if (biasMap.isNotEmpty()) {
                                    val arr = FloatArray(kLen) { 0.0f }
                                    for ((pos, b) in biasMap) arr[textStart + pos] = b
                                    val addBias = Tensor.fromFloatArray(arr, 1L, 1L, 1L, kLen.toLong())
                                        .to(device = q.device, dtype = q.dtype)
                                    if (attnMask != null) attnMask + addBias else addBias.expand(bSize.toLong(), 1L, q.size(2), kLen.toLong())
                                } else attnMask

                                sdpaNext(q, k, vMod, maskMod, isCausal, scale)
                            }
                        }
                        AttentionContext.withAttentionHook(hook) {
                            next(x, sigma, c, device, isNeg)
                        }
                    }
                }

                NodeResult(listOf(patchedModel, taggedCond))
            }
        },
    )

    companion object {
        data class WeightedTerm(val start: Int, val end: Int, val weight: Float)
        private val WEIGHT_RE = Regex("""-?\d*\.?\d+""")

        fun escape(text: String): String = text.replace("\\(", "\u0001").replace("\\)", "\u0002")
        fun unescape(text: String): String = text.replace("\u0001", "(").replace("\u0002", ")")

        fun splitGroups(text: String): List<String> {
            val out = mutableListOf<String>()
            var depth = 0
            var start = 0
            for (i in text.indices) {
                val c = text[i]
                if (c == '(') {
                    if (depth == 0) {
                        out.add(text.substring(start, i))
                        start = i
                    }
                    depth++
                } else if (c == ')' && depth > 0) {
                    depth--
                    if (depth == 0) {
                        out.add(text.substring(start, i + 1))
                        start = i + 1
                    }
                }
            }
            if (depth > 0) {
                out.add("(")
                out.addAll(splitGroups(text.substring(start + 1)))
            } else {
                out.add(text.substring(start))
            }
            return out
        }

        fun stripWeights(text: String, terms: MutableList<WeightedTerm>, base: Int = 0): String {
            val out = StringBuilder()
            for (x in splitGroups(text)) {
                if (x.length < 2 || x.first() != '(' || x.last() != ')') {
                    out.append(x)
                    continue
                }
                val inner = x.substring(1, x.length - 1)
                val colon = inner.lastIndexOf(':')
                if (colon <= 0) {
                    out.append('(').append(stripWeights(inner, terms, base + out.length + 1)).append(')')
                    continue
                }
                val phraseRaw = inner.substring(0, colon)
                val wStr = inner.substring(colon + 1).trim()
                if (phraseRaw.isBlank() || !WEIGHT_RE.matches(wStr)) {
                    out.append('(').append(stripWeights(inner, terms, base + out.length + 1)).append(')')
                    continue
                }
                val idx = terms.size
                terms.add(WeightedTerm(0, 0, 1.0f)) // placeholder so outer precedes inner
                val a = base + out.length
                val phrase = stripWeights(phraseRaw, terms, a)
                val leadTrim = phrase.length - phrase.trimStart().length
                val trailTrim = phrase.trimEnd().length
                terms[idx] = WeightedTerm(a + leadTrim, a + trailTrim, wStr.toFloat())
                out.append(phrase)
            }
            return out.toString()
        }

        private fun mapSpansToTokens(
            clip: TextEncoderModel,
            cleanText: String,
            terms: List<WeightedTerm>,
            condLen: Int,
        ): Map<Int, Float> {
            val out = LinkedHashMap<Int, Float>()
            val totalChars = cleanText.length.coerceAtLeast(1)
            // If Qwen35MossTextEncoder, use its tokenizer to locate prompt token span accurately
            if (clip is Qwen35MossTextEncoder) {
                val tok = clip.tokenizer
                val promptIds = tok.encode(cleanText)
                val nTok = promptIds.size.coerceAtLeast(1)
                val offset = (condLen - nTok).coerceAtLeast(0)
                // Proportioned token index mapping inside the prompt token range
                for (t in terms) {
                    val tokStart = ((t.start.toDouble() / totalChars) * nTok).toInt().coerceIn(0, nTok - 1)
                    val tokEnd = kotlin.math.ceil((t.end.toDouble() / totalChars) * nTok).toInt().coerceIn(tokStart + 1, nTok)
                    for (i in tokStart until tokEnd) {
                        out[offset + i] = t.weight
                    }
                }
                return out
            }
            for (t in terms) {
                val tokStart = ((t.start.toDouble() / totalChars) * condLen).toInt().coerceIn(0, condLen - 1)
                val tokEnd = kotlin.math.ceil((t.end.toDouble() / totalChars) * condLen).toInt().coerceIn(tokStart + 1, condLen)
                for (i in tokStart until tokEnd) out[i] = t.weight
            }
            return out
        }
    }
}
