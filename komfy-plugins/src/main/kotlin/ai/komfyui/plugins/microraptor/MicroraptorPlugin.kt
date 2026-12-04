package ai.komfyui.plugins.microraptor

import ai.komfyui.core.NodeDefinition
import ai.komfyui.models.samplers.ModelLoaderRegistry
import ai.komfyui.nodes.scripting.KomfyPlugin

/**
 * Microraptor-Experimental KomfyUI Plugin (`well9472/Microraptor-Experimental`).
 *
 * Registers zero custom nodes — hooks directly into standard `UNETLoader`, `CLIPLoader`, and `VAELoader`
 * via [ModelLoaderRegistry] so `microraptor_example_workflow.json` runs completely unmodified!
 */
class MicroraptorPlugin : KomfyPlugin {
    override val name: String = "Microraptor-Experimental"
    private val ownerId = "plugin:microraptor"

    override fun onLoad() {
        ModelLoaderRegistry.registerDiffusionLoader(
            id = "microraptor_dit",
            owner = ownerId,
            priority = 200,
            detector = { _, entries -> MicroraptorModel.isMicroraptor(entries) },
            loader = { file, _ -> MicroraptorModel.load(file) },
        )
        ModelLoaderRegistry.registerTextEncoderLoader(
            id = "microraptor_t5gemma2",
            owner = ownerId,
            priority = 200,
            detector = { _, entries, _ -> T5Gemma2TextEncoder.TOKENIZER_KEY in entries },
            loader = { file, _ -> T5Gemma2TextEncoder.load(file) },
        )
        ModelLoaderRegistry.registerVaeLoader(
            id = "microraptor_dinac3_vae",
            owner = ownerId,
            priority = 200,
            detector = { _, entries -> Dinac3Vae.isDinac3(entries) },
            loader = { file -> Dinac3Vae.load(file) },
        )
    }

    override fun onUnload() {
        ModelLoaderRegistry.unregisterByOwner(ownerId)
    }

    override fun createNodes(): List<NodeDefinition> = emptyList()
}
