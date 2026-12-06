package ai.quirkyui.ui.ext

import ai.quirkyui.core.FolderPaths
import ai.quirkyui.core.WorkflowJson
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.setValue
import org.slf4j.LoggerFactory
import java.io.File
import java.net.URLClassLoader
import java.util.ServiceLoader

/**
 * Reactive registry of all built-in and plugin-loaded [QuirkyUiExtension]s, virtual [FrontendNodeSpec]s,
 * and custom [NodeUiRenderer]s.
 *
 * Reading [revision] inside Compose `remember(...)` or composable scopes automatically triggers
 * recomposition whenever frontend extensions are registered or hot-reloaded.
 */
class FrontendExtensionRegistry {
    private val logger = LoggerFactory.getLogger(FrontendExtensionRegistry::class.java)
    private val lock = Any()

    private data class OwnedExtension(
        val owner: String,
        val extension: QuirkyUiExtension,
        val virtualTypes: Set<String>,
        val rendererTypes: Set<String>,
        val hiddenSearchTypes: Set<String>,
    )

    private val extensions = mutableListOf<OwnedExtension>()
    private val virtualNodesByType = LinkedHashMap<String, FrontendNodeSpec>()
    private val renderersByType = LinkedHashMap<String, NodeUiRenderer>()
    private val hiddenSearchCounts = HashMap<String, Int>()

    /** Monotonically incremented whenever extensions are added, removed, or reloaded. */
    var revision by mutableIntStateOf(0)
        private set

    fun registerExtension(extension: QuirkyUiExtension, owner: String = "manual") {
        synchronized(lock) {
            val vNodes = extension.frontendNodes()
            val renderers = extension.nodeRenderers()
            val vTypes = LinkedHashSet<String>()
            val rTypes = LinkedHashSet<String>()
            val hiddenTypes = LinkedHashSet<String>()

            for (spec in vNodes) {
                virtualNodesByType[spec.classType] = spec
                vTypes.add(spec.classType)
            }
            for (r in renderers) {
                for (t in r.nodeTypes) {
                    renderersByType[t] = r
                    rTypes.add(t)
                }
                for (h in r.hiddenFromSearchTypes) {
                    hiddenTypes.add(h)
                    hiddenSearchCounts[h] = (hiddenSearchCounts[h] ?: 0) + 1
                }
            }
            extensions.add(OwnedExtension(owner, extension, vTypes, rTypes, hiddenTypes))
            runCatching { extension.onLoad(this) }.onFailure { err ->
                logger.warn("QuirkyUiExtension '{}' onLoad failed: {}", extension.id, err.message, err)
            }
            revision++
        }
    }

    /** Dynamically register a single virtual node (callable from [QuirkyUiExtension.onLoad]). */
    fun registerVirtualNode(spec: FrontendNodeSpec) {
        synchronized(lock) {
            virtualNodesByType[spec.classType] = spec
            revision++
        }
    }

    /** Dynamically register a single node renderer (callable from [QuirkyUiExtension.onLoad]). */
    fun registerRenderer(renderer: NodeUiRenderer) {
        synchronized(lock) {
            for (t in renderer.nodeTypes) {
                renderersByType[t] = renderer
            }
            for (h in renderer.hiddenFromSearchTypes) {
                hiddenSearchCounts[h] = (hiddenSearchCounts[h] ?: 0) + 1
            }
            revision++
        }
    }

    fun unregisterByOwner(owner: String) {
        synchronized(lock) {
            val removed = extensions.filter { it.owner == owner }
            if (removed.isEmpty()) return
            extensions.removeAll { it.owner == owner }
            for (entry in removed) {
                runCatching { entry.extension.onUnload() }
            }
            // Rebuild index maps cleanly in registration order so earlier extensions aren't lost on override unload
            virtualNodesByType.clear()
            renderersByType.clear()
            hiddenSearchCounts.clear()
            for (entry in extensions) {
                for (spec in entry.extension.frontendNodes()) {
                    virtualNodesByType[spec.classType] = spec
                }
                for (r in entry.extension.nodeRenderers()) {
                    for (t in r.nodeTypes) renderersByType[t] = r
                    for (h in r.hiddenFromSearchTypes) {
                        hiddenSearchCounts[h] = (hiddenSearchCounts[h] ?: 0) + 1
                    }
                }
            }
            revision++
        }
    }

    fun loadedExtensions(): List<QuirkyUiExtension> = synchronized(lock) {
        extensions.map { it.extension }
    }

    fun sidebarTabs(): List<CustomSidebarTabSpec> = synchronized(lock) {
        extensions.flatMap { it.extension.sidebarTabs() }
    }

    fun toolbarActions(): List<CustomToolbarAction> = synchronized(lock) {
        extensions.flatMap { it.extension.toolbarActions() }
    }

    fun pluginSettings(): List<PluginSettingSpec> = synchronized(lock) {
        extensions.flatMap { it.extension.settings() }
    }

    fun hotkeys(): List<PluginHotkeySpec> = synchronized(lock) {
        extensions.flatMap { it.extension.hotkeys() }
    }

    fun customWidgetFor(node: ai.quirkyui.ui.state.UiNode, widget: ai.quirkyui.ui.state.UiWidget): CustomWidgetRenderer? =
        synchronized(lock) {
            for (entry in extensions) {
                for (w in entry.extension.customWidgets()) {
                    if (w.matches(node, widget)) return w
                }
            }
            null
        }

    fun virtualNodes(): List<FrontendNodeSpec> = synchronized(lock) {
        virtualNodesByType.values.toList()
    }

    fun virtualNode(classType: String): FrontendNodeSpec? = synchronized(lock) {
        virtualNodesByType[classType]
    }

    fun rendererFor(classType: String): NodeUiRenderer? = synchronized(lock) {
        renderersByType[classType]
    }

    fun isHiddenFromSearch(classType: String): Boolean = synchronized(lock) {
        (hiddenSearchCounts[classType] ?: 0) > 0
    }

    fun virtualOmitTypes(): Set<String> = synchronized(lock) {
        val out = LinkedHashSet(WorkflowJson.DEFAULT_VIRTUAL_OMIT_TYPES)
        for ((type, spec) in virtualNodesByType) {
            if (spec.compileBehavior == VirtualNodeCompileBehavior.OMIT) out.add(type)
        }
        out
    }

    fun virtualPassthroughTypes(): Set<String> = synchronized(lock) {
        val out = LinkedHashSet(WorkflowJson.DEFAULT_VIRTUAL_PASSTHROUGH_TYPES)
        for ((type, spec) in virtualNodesByType) {
            if (spec.compileBehavior == VirtualNodeCompileBehavior.PASSTHROUGH) out.add(type)
        }
        out
    }
}

/**
 * Discovers and manages built-in and external JAR [QuirkyUiExtension]s from `custom_nodes/`.
 * Honors `.disabled` pack suffixes identically to backend `CustomNodeManager`.
 */
class FrontendExtensionManager(
    val registry: FrontendExtensionRegistry = FrontendExtensionRegistry(),
    private val customNodesDirProvider: () -> File = { FolderPaths.customNodesDir },
) : AutoCloseable {
    private val logger = LoggerFactory.getLogger(FrontendExtensionManager::class.java)
    private val lock = Any()
    private val activeLoaders = LinkedHashMap<String, URLClassLoader>()
    private var builtinsLoaded = false

    fun loadBuiltins() = synchronized(lock) {
        if (builtinsLoaded) return
        builtinsLoaded = true
        for (ext in BuiltinFrontendExtensions.all()) {
            registry.registerExtension(ext, owner = "builtin:${ext.id}")
        }
    }

    /**
     * Scans `custom_nodes/` for active `.jar` files declaring `META-INF/services/ai.quirkyui.ui.ext.QuirkyUiExtension`,
     * unloading any removed or disabled packs and loading new/updated extensions.
     */
    fun reloadExternalExtensions(): List<String> = synchronized(lock) {
        loadBuiltins()
        val dir = customNodesDirProvider()
        val jarFiles = discoverActiveJarFiles(dir)
        val activeOwners = LinkedHashSet<String>()
        val loadedIds = mutableListOf<String>()

        // Unload all previous external JARs cleanly before reloading so updated JARs are picked up fresh
        for ((owner, cl) in activeLoaders.toList()) {
            registry.unregisterByOwner(owner)
            runCatching { cl.close() }
        }
        activeLoaders.clear()

        for (jar in jarFiles) {
            val owner = "jar:${runCatching { jar.canonicalPath }.getOrElse { jar.absolutePath }}"
            activeOwners.add(owner)
            try {
                val cl = URLClassLoader(arrayOf(jar.toURI().toURL()), QuirkyUiExtension::class.java.classLoader)
                val found = ServiceLoader.load(QuirkyUiExtension::class.java, cl).toList()
                if (found.isEmpty()) {
                    runCatching { cl.close() }
                    continue
                }
                activeLoaders[owner] = cl
                for (ext in found) {
                    registry.registerExtension(ext, owner = owner)
                    loadedIds.add(ext.id)
                    logger.info(
                        "Loaded QuirkyUiExtension '{}' from {} ({} virtual nodes, {} custom renderers)",
                        ext.id, jar.name, ext.frontendNodes().size, ext.nodeRenderers().size,
                    )
                }
            } catch (t: Throwable) {
                logger.error("Failed to load QuirkyUiExtension from {}: {}", jar.name, t.message, t)
            }
        }
        loadedIds
    }

    private fun discoverActiveJarFiles(dir: File): List<File> {
        if (!dir.isDirectory) return emptyList()
        val found = mutableListOf<File>()
        val top = dir.listFiles()?.sortedBy { it.name.lowercase() } ?: emptyList()
        for (entry in top) {
            when {
                entry.isFile && entry.name.endsWith(".jar") -> found.add(entry)
                entry.isDirectory && !entry.name.startsWith(".") -> {
                    entry.listFiles()?.sortedBy { it.name.lowercase() }?.forEach { sub ->
                        if (sub.isFile && sub.name.endsWith(".jar")) found.add(sub)
                    }
                }
            }
        }
        return found
    }

    override fun close() = synchronized(lock) {
        for ((owner, cl) in activeLoaders.toList()) {
            registry.unregisterByOwner(owner)
            runCatching { cl.close() }
        }
        activeLoaders.clear()
    }
}
