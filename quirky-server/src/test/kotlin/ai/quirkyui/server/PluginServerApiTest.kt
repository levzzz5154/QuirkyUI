package ai.quirkyui.server

import ai.quirkyui.core.*
import io.ktor.client.request.*
import io.ktor.client.statement.*
import io.ktor.http.*
import io.ktor.server.testing.*
import kotlinx.serialization.json.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test

class PluginServerApiTest {

    @Test
    fun `plugins can register dynamic HTTP routes and on_prompt handlers on QuirkyServer`() = testApplication {
        val registry = NodeRegistry()
        registry.register(quirkyNode("EchoNode") {
            isOutputNode = true
            stringInput("msg", default = "orig")
            output("out", "STRING")
            execute { inp ->
                NodeResult(
                    outputs = listOf(inp.string("msg")),
                    ui = buildJsonObject { put("text", inp.string("msg")) },
                )
            }
        })
        val quirky = QuirkyServer(registry = registry, loadCustomNodes = false)
        application { QuirkyServer.installQuirkyModule(this, quirky) }

        val owner = "test:server_plugin"
        try {
            // Register custom HTTP routes dynamically (just like hot-reloaded plugins)
            PluginServerRegistry.get("/custom_pack/hello/{who}", owner = owner) { req ->
                val greeting = req.queryParam("g") ?: "hi"
                PluginHttpResponse.json(buildJsonObject {
                    put("msg", "$greeting ${req.pathParams["who"]}")
                })
            }
            PluginServerRegistry.post("/custom_pack/echo", owner = owner) { req ->
                PluginHttpResponse.text("echo:${req.bodyText}", status = 201)
            }

            // Verify both root and `/api/` prefix routing
            val r1 = client.get("/custom_pack/hello/world?g=yo")
            assertEquals(HttpStatusCode.OK, r1.status)
            assertEquals("yo world", Json.parseToJsonElement(r1.bodyAsText()).jsonObject["msg"]?.jsonPrimitive?.content)

            val r2 = client.get("/api/custom_pack/hello/comfy")
            assertEquals(HttpStatusCode.OK, r2.status)
            assertEquals("hi comfy", Json.parseToJsonElement(r2.bodyAsText()).jsonObject["msg"]?.jsonPrimitive?.content)

            val r3 = client.post("/custom_pack/echo") { setBody("payload") }
            assertEquals(HttpStatusCode.Created, r3.status)
            assertEquals("echo:payload", r3.bodyAsText())

            // Register on_prompt handler that rewrites EchoNode's msg OR rejects "forbidden"
            PluginServerRegistry.addOnPromptHandler(owner = owner) { prompt, extra ->
                val node1 = prompt["1"]
                val rawMsg = node1?.inputs?.get("msg")?.jsonPrimitive?.contentOrNull
                if (rawMsg == "forbidden") {
                    OnPromptResult(prompt, extra, errorMessage = "Blocked by plugin on_prompt")
                } else if (node1 != null) {
                    val rewritten = node1.copy(inputs = node1.inputs + ("msg" to JsonPrimitive("rewritten:$rawMsg")))
                    OnPromptResult(prompt + ("1" to rewritten), extra)
                } else {
                    OnPromptResult(prompt, extra)
                }
            }

            // Rejection path
            val badResp = client.post("/prompt") {
                contentType(ContentType.Application.Json)
                setBody("""{"prompt":{"1":{"class_type":"EchoNode","inputs":{"msg":"forbidden"}}}}""")
            }
            assertEquals(HttpStatusCode.BadRequest, badResp.status)
            assertTrue(badResp.bodyAsText().contains("Blocked by plugin on_prompt"))

            // Rewrite path
            val okResp = client.post("/prompt") {
                contentType(ContentType.Application.Json)
                setBody("""{"prompt":{"1":{"class_type":"EchoNode","inputs":{"msg":"abc"}}}}""")
            }
            assertEquals(HttpStatusCode.OK, okResp.status)
            val pid = Json.parseToJsonElement(okResp.bodyAsText()).jsonObject["prompt_id"]!!.jsonPrimitive.content

            // Wait briefly for prompt execution & check rewritten output in history
            var historyText = ""
            repeat(40) {
                historyText = client.get("/history/$pid").bodyAsText()
                if (historyText.contains("rewritten:abc")) return@repeat
                kotlinx.coroutines.delay(50)
            }
            assertTrue(historyText.contains("rewritten:abc"), "Expected rewritten prompt output in history, got: $historyText")

            // Unregistering owner immediately unmounts routes (hot-reload parity)
            PluginServerRegistry.unregisterByOwner(owner)
            val afterUnload = client.get("/custom_pack/hello/world")
            assertEquals(HttpStatusCode.NotFound, afterUnload.status)
        } finally {
            PluginServerRegistry.unregisterByOwner(owner)
            quirky.close()
        }
    }
}
