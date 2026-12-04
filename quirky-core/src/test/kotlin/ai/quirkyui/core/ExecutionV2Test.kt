package ai.quirkyui.core

import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlin.random.Random
import kotlin.test.*

class ExecutionV2Test {

    @Test
    fun `lazy inputs only execute the requested branch`() = runBlocking {
        val reg = NodeRegistry()
        val executed = mutableListOf<String>()

        reg.register(quirkyNode("ProducerA") {
            output("VAL", "STRING")
            execute {
                executed.add("A")
                NodeResult(listOf("from_A"))
            }
        })
        reg.register(quirkyNode("ProducerB") {
            output("VAL", "STRING")
            execute {
                executed.add("B")
                NodeResult(listOf("from_B"))
            }
        })
        reg.register(quirkyNode("LazySwitch") {
            boolInput("pick_a", default = true)
            input("a", "STRING", required = false, lazy = true)
            input("b", "STRING", required = false, lazy = true)
            output("OUT", "STRING")
            checkLazyStatus { inp, needed ->
                val want = if (inp.bool("pick_a", true)) "a" else "b"
                if (want in needed) listOf(want) else emptyList()
            }
            execute { inp ->
                val v = if (inp.bool("pick_a", true)) inp.string("a") else inp.string("b")
                NodeResult(listOf(v))
            }
        })
        reg.register(quirkyNode("Sink") {
            isOutputNode = true
            input("v", "STRING")
            execute { inp ->
                executed.add("Sink:${inp.string("v")}")
                NodeResult(listOf(inp.string("v")))
            }
        })

        val engine = ExecutionEngine(reg)
        val prompt: PromptGraph = mapOf(
            "1" to PromptNode("ProducerA", emptyMap()),
            "2" to PromptNode("ProducerB", emptyMap()),
            "3" to PromptNode("LazySwitch", mapOf(
                "pick_a" to JsonPrimitive(true),
                "a" to buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) },
                "b" to buildJsonArray { add(JsonPrimitive("2")); add(JsonPrimitive(0)) },
            )),
            "4" to PromptNode("Sink", mapOf(
                "v" to buildJsonArray { add(JsonPrimitive("3")); add(JsonPrimitive(0)) },
            )),
        )

        val res = engine.execute("p1", prompt)
        assertEquals("success", res.status)
        assertEquals(listOf("A", "Sink:from_A"), executed, "Inactive branch ProducerB must NOT execute")
    }

    @Test
    fun `ExecutionBlocker cleanly skips downstream nodes without error`() = runBlocking {
        val reg = NodeRegistry()
        var sinkRan = false

        reg.register(quirkyNode("BlockerNode") {
            boolInput("block", default = true)
            output("OUT", "STRING")
            execute { inp ->
                if (inp.bool("block")) NodeResult(listOf(ExecutionBlocker("skipped")))
                else NodeResult(listOf("ok"))
            }
        })
        reg.register(quirkyNode("Sink") {
            isOutputNode = true
            input("v", "STRING")
            execute { inp ->
                sinkRan = true
                NodeResult(listOf(inp.string("v")))
            }
        })

        val engine = ExecutionEngine(reg)
        val prompt: PromptGraph = mapOf(
            "1" to PromptNode("BlockerNode", mapOf("block" to JsonPrimitive(true))),
            "2" to PromptNode("Sink", mapOf("v" to buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) })),
        )
        val res = engine.execute("p_block", prompt)
        assertEquals("success", res.status)
        assertFalse(sinkRan, "Downstream sink must be skipped cleanly when receiving ExecutionBlocker")
    }

    @Test
    fun `OUTPUT_IS_LIST fans out scalar downstream nodes and INPUT_IS_LIST collects list`() = runBlocking {
        val reg = NodeRegistry()
        reg.register(quirkyNode("MakeList") {
            output("ITEMS", "INT", isList = true)
            execute { NodeResult(listOf(listOf(10, 20, 30))) }
        })
        reg.register(quirkyNode("DoubleScalar") {
            input("x", "INT")
            output("Y", "INT")
            execute { inp -> NodeResult(listOf(inp.int("x") * 2)) }
        })
        reg.register(quirkyNode("SumList") {
            isOutputNode = true
            inputIsList = true
            input("xs", "INT")
            output("TOTAL", "INT")
            execute { inp ->
                val list = inp.require<List<Any?>>("xs").map { (it as Number).toInt() }
                NodeResult(listOf(list.sum()))
            }
        })

        val engine = ExecutionEngine(reg)
        val prompt: PromptGraph = mapOf(
            "1" to PromptNode("MakeList", emptyMap()),
            "2" to PromptNode("DoubleScalar", mapOf("x" to buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) })),
            "3" to PromptNode("SumList", mapOf("xs" to buildJsonArray { add(JsonPrimitive("2")); add(JsonPrimitive(0)) })),
        )
        val res = engine.execute("p_list", prompt)
        assertEquals("success", res.status)
        assertEquals(120, res.nodeValues["3"]?.first())
    }

    @Test
    fun `NodeResult expand executes dynamic subgraph and returns expanded outputs`() = runBlocking {
        val reg = NodeRegistry()
        reg.register(quirkyNode("AddOne") {
            intInput("n", default = 0)
            output("OUT", "INT")
            execute { inp -> NodeResult(listOf(inp.int("n") + 1)) }
        })
        reg.register(quirkyNode("AddTwoViaExpand") {
            isOutputNode = true
            intInput("start", default = 5)
            output("OUT", "INT")
            execute { inp ->
                val s = inp.int("start")
                val sub: PromptGraph = mapOf(
                    "a" to PromptNode("AddOne", mapOf("n" to JsonPrimitive(s))),
                    "b" to PromptNode("AddOne", mapOf("n" to buildJsonArray { add(JsonPrimitive("a")); add(JsonPrimitive(0)) })),
                )
                NodeResult(outputs = listOf("b" to 0), expand = sub)
            }
        })

        val engine = ExecutionEngine(reg)
        val res = engine.execute("p_exp", mapOf("1" to PromptNode("AddTwoViaExpand", mapOf("start" to JsonPrimitive(10)))))
        assertEquals("success", res.status)
        assertEquals(12, res.nodeValues["1"]?.first())
    }

    @Test
    fun `IS_CHANGED invalidates cache and VALIDATE_INPUTS rejects invalid prompts`() = runBlocking {
        val reg = NodeRegistry()
        var version = 1
        var runCount = 0

        reg.register(quirkyNode("WatchedSource") {
            intInput("num", default = 1)
            output("OUT", "INT")
            isChanged { version }
            validateInputs { inp -> if (inp.int("num") < 0) "num must be >= 0" else null }
            execute { inp ->
                runCount++
                NodeResult(listOf(inp.int("num") + version))
            }
        })
        reg.register(quirkyNode("Sink") {
            isOutputNode = true
            input("v", "INT")
            execute { inp -> NodeResult(listOf(inp.int("v"))) }
        })

        val engine = ExecutionEngine(reg)
        val badPrompt: PromptGraph = mapOf(
            "1" to PromptNode("WatchedSource", mapOf("num" to JsonPrimitive(-5))),
            "2" to PromptNode("Sink", mapOf("v" to buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) })),
        )
        assertEquals("error", engine.execute("p_bad", badPrompt).status)

        val goodPrompt: PromptGraph = mapOf(
            "1" to PromptNode("WatchedSource", mapOf("num" to JsonPrimitive(10))),
            "2" to PromptNode("Sink", mapOf("v" to buildJsonArray { add(JsonPrimitive("1")); add(JsonPrimitive(0)) })),
        )
        assertEquals(11, engine.execute("p_ok1", goodPrompt).nodeValues["2"]?.first())
        assertEquals(1, runCount)

        // Same version -> cache hit
        assertEquals(11, engine.execute("p_ok2", goodPrompt).nodeValues["2"]?.first())
        assertEquals(1, runCount)

        // Bump version -> IS_CHANGED triggers re-execution
        version = 2
        assertEquals(12, engine.execute("p_ok3", goodPrompt).nodeValues["2"]?.first())
        assertEquals(2, runCount)
    }

    @Test
    fun `DynamicPromptEvaluator handles nested choices, counts, and escapes`() {
        val rng = Random(42)
        val out = DynamicPromptEvaluator.evaluate("a {red|blue} {cat|{small|big} dog} \\{literal\\}", rng)
        assertTrue(out.startsWith("a red ") || out.startsWith("a blue "), "Unexpected output: $out")
        assertTrue(out.endsWith(" {literal}"), "Escaped braces should stay literal: $out")

        val multi = DynamicPromptEvaluator.evaluate("{2\$\$sun|moon|stars}", Random(7))
        assertEquals(2, multi.split(", ").size, "2\$\$ should select 2 distinct items: $multi")
    }
}
