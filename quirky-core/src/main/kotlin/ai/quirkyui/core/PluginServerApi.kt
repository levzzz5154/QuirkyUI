package ai.quirkyui.core

import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicReference

/**
 * Lightweight HTTP request passed to custom plugin routes registered via [PluginServerRegistry].
 * Decoupled from Ktor so `quirky-core`, `quirky-nodes`, `.jar` plugins, and `.quirky.kts` scripts
 * can register HTTP endpoints without depending on `quirky-server`.
 */
data class PluginHttpRequest(
    val method: String,
    val path: String,
    val pathParams: Map<String, String> = emptyMap(),
    val queryParams: Map<String, List<String>> = emptyMap(),
    val headers: Map<String, String> = emptyMap(),
    val bodyBytes: ByteArray = ByteArray(0),
) {
    val bodyText: String get() = bodyBytes.toString(Charsets.UTF_8)
    fun queryParam(name: String): String? = queryParams[name]?.firstOrNull()
}

/**
 * HTTP response returned by a custom plugin route handler.
 */
data class PluginHttpResponse(
    val status: Int = 200,
    val contentType: String = "application/json; charset=utf-8",
    val bodyBytes: ByteArray = ByteArray(0),
    val headers: Map<String, String> = emptyMap(),
) {
    companion object {
        fun json(body: String, status: Int = 200, headers: Map<String, String> = emptyMap()): PluginHttpResponse =
            PluginHttpResponse(status, "application/json; charset=utf-8", body.toByteArray(Charsets.UTF_8), headers)

        fun json(body: JsonElement, status: Int = 200, headers: Map<String, String> = emptyMap()): PluginHttpResponse =
            json(body.toString(), status, headers)

        fun text(body: String, status: Int = 200, contentType: String = "text/plain; charset=utf-8"): PluginHttpResponse =
            PluginHttpResponse(status, contentType, body.toByteArray(Charsets.UTF_8))

        fun bytes(body: ByteArray, contentType: String = "application/octet-stream", status: Int = 200): PluginHttpResponse =
            PluginHttpResponse(status, contentType, body)

        fun error(message: String, status: Int = 400): PluginHttpResponse =
            json(buildJsonObject { put("error", message) }, status = status)
    }
}

data class PluginRouteEntry(
    val method: String,
    val pathPattern: String,
    val owner: String,
    val handler: suspend (PluginHttpRequest) -> PluginHttpResponse,
) {
    private val normalizedPattern = normalizePath(pathPattern)
    private val patternSegments = normalizedPattern.split('/').filter { it.isNotEmpty() }

    /**
     * Matches [reqMethod] + [reqPath] against this route. Supports `{param}` path parameters
     * and trailing `*` / `{tail...}` catch-all segments. Returns extracted path params on match, or null.
     */
    fun match(reqMethod: String, reqPath: String): Map<String, String>? {
        if (method != "*" && !method.equals(reqMethod, ignoreCase = true)) return null
        val normReq = normalizePath(reqPath)
        val reqSegments = normReq.split('/').filter { it.isNotEmpty() }
        val params = LinkedHashMap<String, String>()

        var i = 0
        while (i < patternSegments.size) {
            val pat = patternSegments[i]
            if (pat == "*" || (pat.startsWith("{") && pat.endsWith("...}"))) {
                val tail = reqSegments.drop(i).joinToString("/")
                if (pat.startsWith("{")) {
                    params[pat.substring(1, pat.length - 4)] = tail
                }
                return params
            }
            if (i >= reqSegments.size) return null
            val seg = reqSegments[i]
            if (pat.startsWith("{") && pat.endsWith("}")) {
                params[pat.substring(1, pat.length - 1)] = seg
            } else if (pat != seg) {
                return null
            }
            i++
        }
        return if (reqSegments.size == patternSegments.size) params else null
    }

    companion object {
        internal fun normalizePath(p: String): String {
            val trimmed = p.trim()
            val withSlash = if (trimmed.startsWith("/")) trimmed else "/$trimmed"
            return if (withSlash.length > 1 && withSlash.endsWith("/")) withSlash.dropLast(1) else withSlash
        }
    }
}

/**
 * Result of an `on_prompt` pre-execution handler (ComfyUI `PromptServer.instance.add_on_prompt_handler`).
 * Handlers may transform `prompt` / `extraData` or reject submission with [errorMessage].
 */
data class OnPromptResult(
    val prompt: PromptGraph,
    val extraData: JsonObject? = null,
    val errorMessage: String? = null,
)

typealias OnPromptHandler = (prompt: PromptGraph, extraData: JsonObject?) -> OnPromptResult

/** Bridge wired by `QuirkyServer` so plugins/nodes can push WebSocket events anytime (`send_sync` parity). */
interface PluginWsBridge {
    suspend fun sendJson(type: String, data: JsonObject, targetClientId: String? = null)
    fun sendJsonAsync(type: String, data: JsonObject, targetClientId: String? = null)
}

/**
 * Global ComfyUI `PromptServer`-equivalent registry for custom node plugins & `.quirky.kts` scripts:
 * - Dynamic HTTP route registration (`registerRoute`, `get`, `post`, `delete`, `put`)
 * - Pre-execution `on_prompt` graph transformers (`addOnPromptHandler`)
 * - Live custom WebSocket event broadcasting (`sendEvent`, `sendSync`)
 * - Owner-scoped cleanup (`unregisterByOwner`) for clean hot-reload & plugin disable.
 */
object PluginServerRegistry {
    private data class OwnedOnPrompt(
        val owner: String,
        val priority: Int,
        val handler: OnPromptHandler,
    )

    private val routes = CopyOnWriteArrayList<PluginRouteEntry>()
    private val onPromptHandlers = CopyOnWriteArrayList<OwnedOnPrompt>()
    private val wsBridge = AtomicReference<PluginWsBridge?>(null)

    fun setWsBridge(bridge: PluginWsBridge?) {
        wsBridge.set(bridge)
    }

    fun registerRoute(
        method: String,
        pathPattern: String,
        owner: String = "manual",
        handler: suspend (PluginHttpRequest) -> PluginHttpResponse,
    ) {
        val norm = PluginRouteEntry.normalizePath(pathPattern)
        routes.removeIf { it.owner == owner && it.method.equals(method, ignoreCase = true) && PluginRouteEntry.normalizePath(it.pathPattern) == norm }
        routes.add(PluginRouteEntry(method.uppercase(), norm, owner, handler))
    }

    fun get(pathPattern: String, owner: String = "manual", handler: suspend (PluginHttpRequest) -> PluginHttpResponse) =
        registerRoute("GET", pathPattern, owner, handler)

    fun post(pathPattern: String, owner: String = "manual", handler: suspend (PluginHttpRequest) -> PluginHttpResponse) =
        registerRoute("POST", pathPattern, owner, handler)

    fun put(pathPattern: String, owner: String = "manual", handler: suspend (PluginHttpRequest) -> PluginHttpResponse) =
        registerRoute("PUT", pathPattern, owner, handler)

    fun delete(pathPattern: String, owner: String = "manual", handler: suspend (PluginHttpRequest) -> PluginHttpResponse) =
        registerRoute("DELETE", pathPattern, owner, handler)

    fun allRoutes(): List<PluginRouteEntry> = routes.toList()

    fun matchRoute(method: String, path: String): Pair<PluginRouteEntry, Map<String, String>>? {
        for (entry in routes) {
            val params = entry.match(method, path)
            if (params != null) return entry to params
        }
        return null
    }

    fun addOnPromptHandler(
        owner: String = "manual",
        priority: Int = 100,
        handler: OnPromptHandler,
    ) {
        onPromptHandlers.add(OwnedOnPrompt(owner, priority, handler))
    }

    fun runOnPromptHandlers(prompt: PromptGraph, extraData: JsonObject?): OnPromptResult {
        var curPrompt = prompt
        var curExtra = extraData
        val ordered = onPromptHandlers.sortedBy { it.priority }
        for (entry in ordered) {
            val res = entry.handler(curPrompt, curExtra)
            if (!res.errorMessage.isNullOrBlank()) return res
            curPrompt = res.prompt
            curExtra = res.extraData
        }
        return OnPromptResult(curPrompt, curExtra)
    }

    /** Coroutine-friendly custom WebSocket broadcast (ComfyUI `PromptServer.instance.send_sync` equivalent). */
    suspend fun sendEvent(type: String, data: JsonObject, targetClientId: String? = null) {
        wsBridge.get()?.sendJson(type, data, targetClientId)
    }

    /** Non-suspending fire-and-forget custom WebSocket broadcast (safe to call from synchronous node/hook code). */
    fun sendSync(type: String, data: JsonObject, targetClientId: String? = null) {
        wsBridge.get()?.sendJsonAsync(type, data, targetClientId)
    }

    fun unregisterByOwner(owner: String) {
        routes.removeIf { it.owner == owner }
        onPromptHandlers.removeIf { it.owner == owner }
    }
}
