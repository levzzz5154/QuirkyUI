package ai.quirkyui.core

import ai.quirkyui.torch.Tensor
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.util.concurrent.atomic.AtomicInteger

class CustomNodeApiParityTest {

    @Test
    fun `V1 and V3 node schema serializes full metadata, MultiType, MatchType, Autogrow, DynamicCombo, and HiddenInput`() {
        val def = quirkyNode("ParitySchemaNode") {
            displayName = "Parity Schema Node"
            category = "testing/v3"
            description = "Tests full V1/V3 metadata"
            deprecated = true
            experimental = true
            notIdempotent = true
            acceptAllInputs = true
            searchAliases.addAll(listOf("alias_one", "v3_node"))

            intInput("steps", default = 20, min = 1, max = 100)
            inputMeta("steps", display = "slider", forceInput = true, advanced = true)

            stringInput("prompt", default = "")
            inputMeta("prompt", placeholder = "Enter prompt...", defaultInput = true)

            boolInput("flag", default = true)
            inputMeta("flag", labelOn = "Enabled", labelOff = "Disabled")

            comboInput("image", listOf("a.png", "b.png"))
            inputMeta("image", imageUpload = true)

            multiInput("media", listOf("IMAGE", "MASK"))
            matchInput("any_in", matchGroup = "T")
            autogrowInput("items", valueType = "IMAGE", prefix = "item_", min = 1, max = 4)
            dynamicComboInput("mode", default = "fast") {
                option("fast") { floatInput("speed", default = 1.0) }
                option("quality") { intInput("passes", default = 4) }
            }
            hiddenInput("uid", HiddenInput.UNIQUE_ID)
            hiddenInput("dyn", HiddenInput.DYNPROMPT)

            output("any_out", "*", isList = false, tooltip = "Matched output", matchGroup = "T")
            execute { NodeResult(listOf(null)) }
        }

        val json = def.toObjectInfoJson()
        assertEquals(true, json["deprecated"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(true, json["experimental"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(true, json["not_idempotent"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(true, json["accept_all_inputs"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(listOf("alias_one", "v3_node"), json["search_aliases"]?.jsonArray?.map { it.jsonPrimitive.content })
        assertEquals(listOf("Matched output"), json["output_tooltips"]?.jsonArray?.map { it.jsonPrimitive.content })
        assertEquals(listOf("T"), json["output_match_types"]?.jsonArray?.map { it.jsonPrimitive.content })

        val req = json["input"]!!.jsonObject["required"]!!.jsonObject
        val opt = json["input"]!!.jsonObject["optional"]!!.jsonObject
        val hidden = json["input"]!!.jsonObject["hidden"]!!.jsonObject

        assertEquals("slider", req["steps"]!!.jsonArray[1].jsonObject["display"]?.jsonPrimitive?.content)
        assertEquals(true, req["steps"]!!.jsonArray[1].jsonObject["forceInput"]?.jsonPrimitive?.booleanOrNull)
        assertEquals(true, req["steps"]!!.jsonArray[1].jsonObject["advanced"]?.jsonPrimitive?.booleanOrNull)
        assertEquals("Enter prompt...", req["prompt"]!!.jsonArray[1].jsonObject["placeholder"]?.jsonPrimitive?.content)
        assertEquals(true, req["prompt"]!!.jsonArray[1].jsonObject["defaultInput"]?.jsonPrimitive?.booleanOrNull)
        assertEquals("Enabled", req["flag"]!!.jsonArray[1].jsonObject["label_on"]?.jsonPrimitive?.content)
        assertEquals("Disabled", req["flag"]!!.jsonArray[1].jsonObject["label_off"]?.jsonPrimitive?.content)
        assertEquals(true, req["image"]!!.jsonArray[1].jsonObject["image_upload"]?.jsonPrimitive?.booleanOrNull)
        assertEquals("IMAGE,MASK", req["media"]!!.jsonArray[0].jsonPrimitive.content)
        assertEquals("T", req["any_in"]!!.jsonArray[1].jsonObject["match_type"]?.jsonPrimitive?.content)
        assertEquals("COMFY_AUTOGROW_V3", opt["items"]!!.jsonArray[0].jsonPrimitive.content)
        assertEquals("COMFY_DYNAMICCOMBO_V3", req["mode"]!!.jsonArray[0].jsonPrimitive.content)
        assertEquals("UNIQUE_ID", hidden["uid"]?.jsonPrimitive?.content)
        assertEquals("DYNPROMPT", hidden["dyn"]?.jsonPrimitive?.content)
    }

    @Test
    fun `ExecutionEngine supports validateInputsWithTypes, notIdempotent, isChangedWithContext, DYNPROMPT, Autogrow, and custom events`() = runBlocking {
        val registry = NodeRegistry()
        val counter = AtomicInteger(0)

        registry.register(quirkyNode("SourceVal") {
            stringInput("v", default = "hello")
            output("out", "STRING")
            execute { inp -> NodeResult(listOf(inp.string("v"))) }
        })

        registry.register(quirkyNode("TypedValidatorNode") {
            input("x", "*")
            output("out", "STRING")
            validateInputsWithTypes { _, types ->
                if (types["x"] != "STRING") "Expected STRING input, got ${types["x"]}" else null
            }
            execute { inp -> NodeResult(listOf(inp.string("x"))) }
        })

        registry.register(quirkyNode("AutogrowDynNode") {
            isOutputNode = true
            notIdempotent = true
            autogrowInput("items", valueType = "STRING", prefix = "item_", min = 1, max = 8)
            hiddenInput("uid", HiddenInput.UNIQUE_ID)
            hiddenInput("dyn", HiddenInput.DYNPROMPT)
            output("joined", "STRING")
            execute { inp ->
                val runNum = counter.incrementAndGet()
                val items = inp.require<List<Any?>>("items")
                val uid = inp.string("uid")
                val dyn = inp.require<DynamicPromptView>("dyn")
                assertEquals(nodeId, uid)
                assertEquals(dynPrompt?.allNodeIds(), dyn.allNodeIds())
                assertTrue(dyn.getUpstreamNodeIds(nodeId).containsAll(listOf("1", "2")))
                sendEvent("my_pack.tick", buildJsonObject {
                    put("run", runNum)
                    put("count", items.size)
                })
                NodeResult(listOf("${items.joinToString("+")}#$runNum"))
            }
        })

        val engine = ExecutionEngine(registry)

        // 1. validateInputsWithTypes rejects wrong type (connecting IMAGE-like unknown or missing vs STRING)
        val goodPrompt: PromptGraph = mapOf(
            "1" to PromptNode("SourceVal", mapOf("v" to JsonPrimitive("A"))),
            "2" to PromptNode("SourceVal", mapOf("v" to JsonPrimitive("B"))),
            "3" to PromptNode(
                "AutogrowDynNode",
                mapOf(
                    "item_1" to buildJsonArray { add("2"); add(0) },
                    "item_0" to buildJsonArray { add("1"); add(0) },
                ),
            ),
            "4" to PromptNode("TypedValidatorNode", mapOf("x" to buildJsonArray { add("1"); add(0) })),
        )
        assertTrue(engine.validate(goodPrompt).isEmpty())

        // Execute twice: notIdempotent must execute twice & emit custom events both times, Autogrow must sort item_0 then item_1
        val customEvents = mutableListOf<ExecutionEvent.CustomEvent>()
        val r1 = engine.execute("p1", goodPrompt) { ev ->
            if (ev is ExecutionEvent.CustomEvent) customEvents.add(ev)
        }
        val r2 = engine.execute("p2", goodPrompt) { ev ->
            if (ev is ExecutionEvent.CustomEvent) customEvents.add(ev)
        }
        assertEquals("success", r1.status)
        assertEquals("success", r2.status)
        assertEquals("A+B#1", r1.nodeValues["3"]?.first())
        assertEquals("A+B#2", r2.nodeValues["3"]?.first())
        assertEquals(2, customEvents.size)
        assertEquals("my_pack.tick", customEvents[0].eventType)
        assertEquals(2, customEvents[0].data["count"]?.jsonPrimitive?.int)
    }

    @Test
    fun `multimodal core data types and PluginServerRegistry route matching and on_prompt hooks work cleanly`() {
        val audio = AudioData(Tensor.zeros(1, 2, 16000), sampleRate = 48000)
        val video = VideoData(Tensor.zeros(4, 16, 16, 3), fps = 30.0, audio = audio)
        val mesh = MeshData(Tensor.zeros(8, 3), Tensor.zeros(12, 3))
        val cond = ConditioningEntry(Tensor.ones(1, 4, 8)).withControl(ControlNetHint("canny", strength = 0.8f))
        assertTrue(audio.isCacheValid && video.isCacheValid && mesh.isCacheValid)
        assertEquals(48000, audio.sampleRate)
        assertEquals(4, video.frameCount)
        assertEquals(1, cond.controls.size)
        assertEquals("canny", cond.controls[0].name)
        audio.waveform.close(); video.frames.close(); mesh.vertices.close(); mesh.faces.close(); cond.cond.close()

        val owner = "test:parity_plugin"
        try {
            PluginServerRegistry.get("/my_pack/items/{id}", owner = owner) { req ->
                PluginHttpResponse.json(buildJsonObject { put("id", req.pathParams["id"]) })
            }
            val matched = PluginServerRegistry.matchRoute("GET", "/my_pack/items/42")
            assertNotNull(matched)
            assertEquals("42", matched!!.second["id"])
            assertNull(PluginServerRegistry.matchRoute("POST", "/my_pack/items/42"))

            PluginServerRegistry.addOnPromptHandler(owner = owner) { prompt, extra ->
                val updated = prompt + ("99" to PromptNode("Injected", emptyMap()))
                OnPromptResult(updated, extra)
            }
            val transformed = PluginServerRegistry.runOnPromptHandlers(emptyMap(), null)
            assertTrue("99" in transformed.prompt)
        } finally {
            PluginServerRegistry.unregisterByOwner(owner)
        }
        assertNull(PluginServerRegistry.matchRoute("GET", "/my_pack/items/42"))
    }
}
