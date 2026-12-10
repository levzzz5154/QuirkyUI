package ai.quirkyui.nodes.scripting

import ai.quirkyui.core.NodeBuilder
import ai.quirkyui.core.NodeDefinition
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.SafetensorEntry
import java.io.File
import kotlin.script.experimental.annotations.KotlinScript
import kotlin.script.experimental.api.*
import kotlin.script.experimental.jvm.dependenciesFromCurrentContext
import kotlin.script.experimental.jvm.jvm

/**
 * Kotlin Script definition for hot-reloadable QuirkyUI custom nodes & extensions (`*.quirky.kts`).
 *
 * Scripts can register custom nodes (`node(...)`), custom diffusion/CLIP/VAE loaders
 * (`registerDiffusionLoader`, `registerTextEncoderLoader`, `registerVaeLoader`),
 * custom samplers (`registerSampler`), and custom schedulers (`registerScheduler`).
 */
@KotlinScript(
    fileExtension = "quirky.kts",
    compilationConfiguration = QuirkyNodeScriptConfig::class,
)
abstract class QuirkyNodeScript {
    private val collected = mutableListOf<NodeDefinition>()
    internal var scriptSourceName: String = currentScriptSource.get() ?: "script"

    companion object {
        internal val currentScriptSource = ThreadLocal<String?>()
    }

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

    fun registerRoute(
        method: String,
        pathPattern: String,
        handler: suspend (ai.quirkyui.core.PluginHttpRequest) -> ai.quirkyui.core.PluginHttpResponse,
    ) {
        ai.quirkyui.core.PluginServerRegistry.registerRoute(method, pathPattern, owner = scriptSourceName, handler = handler)
    }

    fun addOnPromptHandler(priority: Int = 100, handler: ai.quirkyui.core.OnPromptHandler) {
        ai.quirkyui.core.PluginServerRegistry.addOnPromptHandler(owner = scriptSourceName, priority = priority, handler = handler)
    }

    fun sendWsEvent(type: String, data: kotlinx.serialization.json.JsonObject, targetClientId: String? = null) {
        ai.quirkyui.core.PluginServerRegistry.sendSync(type, data, targetClientId)
    }

    internal fun takeNodes(): List<NodeDefinition> = collected.toList()
}

object QuirkyNodeScriptConfig : ScriptCompilationConfiguration({
    defaultImports(
        "ai.quirkyui.core.*",
        "ai.quirkyui.torch.*",
        "ai.quirkyui.models.samplers.*",
        "ai.quirkyui.models.moss.*",
        "ai.quirkyui.nodes.builtin.*",
        "kotlinx.serialization.json.*",
    )
    compilerOptions("-jvm-target", "25")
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
interface QuirkyPlugin {
    val name: String
    fun onLoad() {}
    fun onUnload() {}
    fun createNodes(): List<NodeDefinition> = emptyList()
}
