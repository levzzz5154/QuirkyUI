package ai.quirkyui.models.samplers

import ai.quirkyui.torch.SafetensorEntry
import org.slf4j.LoggerFactory
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList

/**
 * Pluggable model/text-encoder/VAE/LoRA loader registry so custom extensions (e.g. Microraptor,
 * Nanosaur2, Wan 2x Upscale VAE) can hook directly into standard `UNETLoader`, `CLIPLoader`,
 * `VAELoader`, and `LoraLoader` nodes without modifying QuirkyUI core.
 */
object ModelLoaderRegistry {
    private val logger = LoggerFactory.getLogger(ModelLoaderRegistry::class.java)

    data class DiffusionLoaderEntry(
        val id: String,
        val owner: String,
        val priority: Int,
        val detector: (file: File, entries: Map<String, SafetensorEntry>) -> Boolean,
        val loader: (file: File, weightDtype: String) -> DiffusionModel,
    )

    data class TextEncoderLoaderEntry(
        val id: String,
        val owner: String,
        val priority: Int,
        val detector: (file: File, entries: Map<String, SafetensorEntry>, clipType: String) -> Boolean,
        val loader: (file: File, clipType: String) -> TextEncoderModel,
    )

    data class VaeLoaderEntry(
        val id: String,
        val owner: String,
        val priority: Int,
        val detector: (file: File, entries: Map<String, SafetensorEntry>) -> Boolean,
        val loader: (file: File) -> VaeModel,
    )

    data class LoraApplicatorEntry(
        val id: String,
        val owner: String,
        val priority: Int,
        val applicator: (
            model: DiffusionModel?,
            clip: TextEncoderModel?,
            loraFile: File,
            strengthModel: Float,
            strengthClip: Float,
        ) -> Pair<DiffusionModel?, TextEncoderModel?>?,
    )

    private val diffusionLoaders = CopyOnWriteArrayList<DiffusionLoaderEntry>()
    private val textEncoderLoaders = CopyOnWriteArrayList<TextEncoderLoaderEntry>()
    private val vaeLoaders = CopyOnWriteArrayList<VaeLoaderEntry>()
    private val loraApplicators = CopyOnWriteArrayList<LoraApplicatorEntry>()

    fun registerDiffusionLoader(
        id: String,
        owner: String = id,
        priority: Int = 100,
        detector: (file: File, entries: Map<String, SafetensorEntry>) -> Boolean,
        loader: (file: File, weightDtype: String) -> DiffusionModel,
    ) {
        diffusionLoaders.removeIf { it.id == id }
        diffusionLoaders.add(DiffusionLoaderEntry(id, owner, priority, detector, loader))
        logger.info("Registered diffusion model loader '{}' (owner={})", id, owner)
    }

    fun registerTextEncoderLoader(
        id: String,
        owner: String = id,
        priority: Int = 100,
        detector: (file: File, entries: Map<String, SafetensorEntry>, clipType: String) -> Boolean,
        loader: (file: File, clipType: String) -> TextEncoderModel,
    ) {
        textEncoderLoaders.removeIf { it.id == id }
        textEncoderLoaders.add(TextEncoderLoaderEntry(id, owner, priority, detector, loader))
        logger.info("Registered text encoder loader '{}' (owner={})", id, owner)
    }

    fun registerVaeLoader(
        id: String,
        owner: String = id,
        priority: Int = 100,
        detector: (file: File, entries: Map<String, SafetensorEntry>) -> Boolean,
        loader: (file: File) -> VaeModel,
    ) {
        vaeLoaders.removeIf { it.id == id }
        vaeLoaders.add(VaeLoaderEntry(id, owner, priority, detector, loader))
        logger.info("Registered VAE loader '{}' (owner={})", id, owner)
    }

    fun registerLoraApplicator(
        id: String,
        owner: String = id,
        priority: Int = 100,
        applicator: (
            model: DiffusionModel?,
            clip: TextEncoderModel?,
            loraFile: File,
            strengthModel: Float,
            strengthClip: Float,
        ) -> Pair<DiffusionModel?, TextEncoderModel?>?,
    ) {
        loraApplicators.removeIf { it.id == id }
        loraApplicators.add(LoraApplicatorEntry(id, owner, priority, applicator))
    }

    fun unregisterByOwner(owner: String) {
        diffusionLoaders.removeIf { it.owner == owner }
        textEncoderLoaders.removeIf { it.owner == owner }
        vaeLoaders.removeIf { it.owner == owner }
        loraApplicators.removeIf { it.owner == owner }
    }

    fun allLoaderIds(): List<String> = buildList {
        diffusionLoaders.forEach { add("unet:${it.id}") }
        textEncoderLoaders.forEach { add("clip:${it.id}") }
        vaeLoaders.forEach { add("vae:${it.id}") }
        loraApplicators.forEach { add("lora:${it.id}") }
    }

    fun tryLoadDiffusion(
        file: File,
        entries: Map<String, SafetensorEntry>,
        weightDtype: String,
    ): DiffusionModel? {
        for (entry in diffusionLoaders.sortedByDescending { it.priority }) {
            if (entry.detector(file, entries)) {
                logger.info("Dispatching diffusion model '{}' to extension loader '{}'", file.name, entry.id)
                return entry.loader(file, weightDtype)
            }
        }
        return null
    }

    fun tryLoadTextEncoder(
        file: File,
        entries: Map<String, SafetensorEntry>,
        clipType: String,
    ): TextEncoderModel? {
        for (entry in textEncoderLoaders.sortedByDescending { it.priority }) {
            if (entry.detector(file, entries, clipType)) {
                logger.info("Dispatching text encoder '{}' to extension loader '{}'", file.name, entry.id)
                return entry.loader(file, clipType)
            }
        }
        return null
    }

    fun tryLoadVae(
        file: File,
        entries: Map<String, SafetensorEntry>,
    ): VaeModel? {
        for (entry in vaeLoaders.sortedByDescending { it.priority }) {
            if (entry.detector(file, entries)) {
                logger.info("Dispatching VAE '{}' to extension loader '{}'", file.name, entry.id)
                return entry.loader(file)
            }
        }
        return null
    }

    fun tryApplyLora(
        model: DiffusionModel?,
        clip: TextEncoderModel?,
        loraFile: File,
        strengthModel: Float,
        strengthClip: Float,
    ): Pair<DiffusionModel?, TextEncoderModel?>? {
        for (entry in loraApplicators.sortedByDescending { it.priority }) {
            val res = entry.applicator(model, clip, loraFile, strengthModel, strengthClip)
            if (res != null) return res
        }
        return null
    }
}
