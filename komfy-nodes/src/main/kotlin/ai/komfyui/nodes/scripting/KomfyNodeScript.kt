package ai.komfyui.nodes.scripting

import ai.komfyui.core.NodeBuilder
import ai.komfyui.core.NodeDefinition
import ai.komfyui.models.samplers.*
import ai.komfyui.torch.SafetensorEntry
import java.io.File
import kotlin.script.experimental.annotations.KotlinScript
import kotlin.script.experimental.api.*
import kotlin.script.experimental.jvm.dependenciesFromCurrentContext
import kotlin.script.experimental.jvm.jvm

/**
 * Kotlin Script definition for hot-reloadable KomfyUI custom nodes & extensions (`*.komfy.kts`).
 *
 * Scripts can register custom nodes (`node(...)`), custom diffusion/CLIP/VAE loaders
 * (`registerDiffusionLoader`, `registerTextEncoderLoader`, `registerVaeLoader`),
 * custom samplers (`registerSampler`), and custom schedulers (`registerScheduler`).
 */
@KotlinScript(
    fileExtension = "komfy.kts",
    compilationConfiguration = KomfyNodeScriptConfig::class,
)
abstract class KomfyNodeScript {
    private val collected = mutableListOf<NodeDefinition>()
    internal var scriptSourceName: String = "script"

    fun node(classType: String, configure: NodeBuilder.() -> Unit) {
        val builder = NodeBuilder(classType).apply {
            source = scriptSourceName
            configure()
        }
        collected.add(builder.build())
    }

    fun registerDiffusionLoader(
        id: String,
        priority: Int = 100,
        detector: (file: File, entries: Map<String, SafetensorEntry>) -> Boolean,
        loader: (file: File, weightDtype: String) -> DiffusionModel,
    ) {
        ModelLoaderRegistry.registerDiffusionLoader(id, owner = scriptSourceName, priority = priority, detector = detector, loader = loader)
    }

    fun registerTextEncoderLoader(
        id: String,
        priority: Int = 100,
        detector: (file: File, entries: Map<String, SafetensorEntry>, clipType: String) -> Boolean,
        loader: (file: File, clipType: String) -> TextEncoderModel,
    ) {
        ModelLoaderRegistry.registerTextEncoderLoader(id, owner = scriptSourceName, priority = priority, detector = detector, loader = loader)
    }

    fun registerVaeLoader(
        id: String,
        priority: Int = 100,
        detector: (file: File, entries: Map<String, SafetensorEntry>) -> Boolean,
        loader: (file: File) -> VaeModel,
    ) {
        ModelLoaderRegistry.registerVaeLoader(id, owner = scriptSourceName, priority = priority, detector = detector, loader = loader)
    }

    fun registerSampler(name: String, impl: SamplerImpl) {
        SamplerRegistry.register(name, owner = scriptSourceName, impl = impl)
    }

    fun registerScheduler(name: String, fn: (ModelSampling, Int) -> FloatArray) {
        SchedulerRegistry.register(name, owner = scriptSourceName, fn = fn)
    }

    internal fun takeNodes(): List<NodeDefinition> = collected.toList()
}

object KomfyNodeScriptConfig : ScriptCompilationConfiguration({
    defaultImports(
        "ai.komfyui.core.*",
        "ai.komfyui.torch.*",
        "ai.komfyui.models.samplers.*",
        "ai.komfyui.models.moss.*",
        "ai.komfyui.nodes.builtin.*",
        "kotlinx.serialization.json.*",
    )
    compilerOptions("-jvm-target", "21")
    jvm {
        dependenciesFromCurrentContext(wholeClasspath = true)
    }
    ide {
        acceptedLocations(ScriptAcceptedLocation.Everywhere)
    }
})

/**
 * SPI interface for compiled `.jar` custom node / model / sampler plugins dropped into `custom_nodes/`.
 *
 * Implement [onLoad] to register model loaders ([ModelLoaderRegistry]), samplers ([SamplerRegistry]),
 * or schedulers ([SchedulerRegistry]) even when a plugin defines zero custom nodes (e.g. Microraptor).
 */
interface KomfyPlugin {
    val name: String
    fun onLoad() {}
    fun onUnload() {}
    fun createNodes(): List<NodeDefinition> = emptyList()
}
