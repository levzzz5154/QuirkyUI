package ai.quirkyui.models.tokenizers

import ai.quirkyui.core.FolderPaths
import ai.quirkyui.torch.DType
import ai.quirkyui.torch.Device
import ai.quirkyui.torch.SafetensorsFile
import ai.quirkyui.torch.Tensor
import org.slf4j.LoggerFactory
import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * Loaded Textual Inversion embedding vectors (on CPU FLOAT32).
 * Supports both SDXL dual-CLIP embeddings (`clipL [N, 768]` + `clipG [N, 1280]`) and
 * single-encoder embeddings (`defaultVecs [N, D]`).
 */
data class LoadedEmbedding(
    val name: String,
    val clipL: Tensor? = null,
    val clipG: Tensor? = null,
    val defaultVecs: Tensor? = null,
) {
    fun vectorsForDim(hiddenDim: Int): Tensor? = when {
        hiddenDim == 768 && clipL != null -> clipL
        hiddenDim == 1280 && clipG != null -> clipG
        defaultVecs != null && defaultVecs.size(-1).toInt() == hiddenDim -> defaultVecs
        clipL != null && clipL.size(-1).toInt() == hiddenDim -> clipL
        clipG != null && clipG.size(-1).toInt() == hiddenDim -> clipG
        else -> null
    }
}

/**
 * Resolves and loads ComfyUI `embedding:<name>` Textual Inversion files from `models/embeddings`.
 */
object TextualInversionRegistry {
    private val logger = LoggerFactory.getLogger(TextualInversionRegistry::class.java)
    private val cache = ConcurrentHashMap<String, Pair<Long, LoadedEmbedding>>()
    private val EMBED_REGEX = Regex("""embedding:([^\s,()\[\]:]+)""", RegexOption.IGNORE_CASE)

    fun hasEmbeddingSyntax(prompt: String): Boolean = prompt.contains("embedding:", ignoreCase = true)

    fun resolveEmbeddingFile(rawName: String): File? {
        val clean = rawName.trim()
        if (clean.isEmpty()) return null
        val available = FolderPaths.listFiles("embeddings")
        val exact = available.firstOrNull {
            it.equals(clean, ignoreCase = true) ||
                it.substringBeforeLast('.').equals(clean, ignoreCase = true) ||
                File(it).nameWithoutExtension.equals(clean, ignoreCase = true)
        } ?: return null
        return FolderPaths.resolveFile("embeddings", exact)
    }

    fun load(rawName: String): LoadedEmbedding? {
        val file = resolveEmbeddingFile(rawName) ?: return null
        if (!file.extension.equals("safetensors", ignoreCase = true)) {
            logger.warn("Textual inversion '{}' is not .safetensors ({}); skipping", rawName, file.name)
            return null
        }
        val key = file.canonicalPath
        val mtime = file.lastModified()
        cache[key]?.let { (cachedMtime, emb) ->
            if (cachedMtime == mtime) return emb
        }

        return runCatching {
            SafetensorsFile(file).use { st ->
                fun load2d(k: String): Tensor? {
                    val e = st.entries[k] ?: return null
                    if (e.shape.isEmpty() || e.shape.size > 2) return null
                    val raw = st.loadTensor(k, device = Device.CPU, dtype = DType.FLOAT32, autoTrack = false)
                    return if (raw.ndim == 1) {
                        val r = raw.unsqueeze(0)
                        raw.close()
                        r
                    } else raw
                }

                val clipL = st.keys.firstOrNull { it.equals("clip_l", true) || it.endsWith(".clip_l", true) }?.let(::load2d)
                val clipG = st.keys.firstOrNull { it.equals("clip_g", true) || it.endsWith(".clip_g", true) }?.let(::load2d)
                val embParams = st.keys.firstOrNull {
                    it.equals("emb_params", true) || it.contains("string_to_param", true)
                }?.let(::load2d) ?: st.keys.firstOrNull { k ->
                    k != "clip_l" && k != "clip_g" && (st.entries[k]?.shape?.size in 1..2)
                }?.let(::load2d)

                val loaded = LoadedEmbedding(
                    name = rawName,
                    clipL = clipL,
                    clipG = clipG,
                    defaultVecs = embParams,
                )
                cache[key] = mtime to loaded
                logger.info("Loaded Textual Inversion embedding '{}' from {}", rawName, file.name)
                loaded
            }
        }.onFailure {
            logger.warn("Failed to load Textual Inversion '{}': {}", rawName, it.message)
        }.getOrNull()
    }

    sealed class PromptPiece {
        data class Text(val text: String, val weight: Float) : PromptPiece()
        data class Embedding(val embedding: LoadedEmbedding, val weight: Float) : PromptPiece()
    }

    /**
     * Parses a prompt with both `(word:weight)` emphasis AND `embedding:name` references into ordered pieces.
     */
    fun parsePromptWithEmbeddings(prompt: String): List<PromptPiece> {
        val weighted = PromptParser.parsePromptWeights(prompt)
        val out = mutableListOf<PromptPiece>()
        for ((seg, weight) in weighted) {
            if (!hasEmbeddingSyntax(seg)) {
                if (seg.isNotEmpty()) out.add(PromptPiece.Text(seg, weight))
                continue
            }
            var cursor = 0
            for (m in EMBED_REGEX.findAll(seg)) {
                if (m.range.first > cursor) {
                    out.add(PromptPiece.Text(seg.substring(cursor, m.range.first), weight))
                }
                val embName = m.groupValues[1]
                val loaded = load(embName)
                if (loaded != null) {
                    out.add(PromptPiece.Embedding(loaded, weight))
                } else {
                    out.add(PromptPiece.Text(m.value, weight))
                }
                cursor = m.range.last + 1
            }
            if (cursor < seg.length) {
                out.add(PromptPiece.Text(seg.substring(cursor), weight))
            }
        }
        return out
    }
}
