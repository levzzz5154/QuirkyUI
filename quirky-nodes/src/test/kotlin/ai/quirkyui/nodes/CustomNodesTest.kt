package ai.quirkyui.nodes

import ai.quirkyui.core.*
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.torch.*
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File

class CustomNodesTest {

    @Test
    fun `test Kotlin Script custom node loading and execution`() = runBlocking {
        val registry = NodeRegistry()
        BuiltinNodes.registerAll(registry)
        val customDir = File("../custom_nodes").takeIf { it.isDirectory } ?: File("custom_nodes")
        val manager = CustomNodeManager(registry, customDir)
        val reports = manager.loadAll()
        println("Custom node load reports: $reports")

        val colorGrade = registry["QuirkyColorGrade"]
        assertNotNull(colorGrade, "QuirkyColorGrade from color_grade.quirky.kts should be registered")
        assertTrue(reports.none { it.errors.isNotEmpty() }, "No compilation errors expected: $reports")

        // Execute the custom KTS node on a synthetic image tensor!
        val inputImg = ImageBatch(Tensor.full(longArrayOf(1, 8, 8, 3), 0.5, DType.FLOAT32, Device.CPU))
        val res = colorGrade!!.execute(
            NodeExecutionContext("p1", "1"),
            NodeInputs(mapOf("image" to inputImg, "brightness" to 1.5, "contrast" to 1.0, "gamma" to 1.0)),
        )
        val outImg = res.outputs.first() as ImageBatch
        val arr = outImg.tensor.toFloatArray()
        assertEquals(0.75f, arr[0], 1e-3f)
        outImg.tensor.close()
        inputImg.tensor.close()
        manager.close()
    }

    @Test
    fun `test installFromUrl via direct HTTP kts and local git repo`() {
        val tmpRoot = java.nio.file.Files.createTempDirectory("quirky_url_install_test").toFile()
        try {
            val customDir = File(tmpRoot, "custom_nodes").apply { mkdirs() }
            val registry = NodeRegistry()
            val manager = CustomNodeManager(registry, customDir)

            // 1. Direct HTTP .quirky.kts download & hot-load
            val ktsBody = """
                node("UrlHttpTestNode") {
                    displayName = "URL HTTP Test"
                    category = "custom/test"
                    stringInput("text", default = "ok")
                    output("STRING", "text")
                    execute { inputs ->
                        NodeResult(listOf(inputs.string("text")))
                    }
                }
            """.trimIndent().toByteArray()
            val httpServer = com.sun.net.httpserver.HttpServer.create(java.net.InetSocketAddress("127.0.0.1", 0), 0)
            httpServer.createContext("/url_http_test.quirky.kts") { ex ->
                ex.sendResponseHeaders(200, ktsBody.size.toLong())
                ex.responseBody.use { it.write(ktsBody) }
            }
            httpServer.start()
            try {
                val url = "http://127.0.0.1:${httpServer.address.port}/url_http_test.quirky.kts"
                val installed = manager.installFromUrl(url).getOrThrow()
                assertEquals(1, installed.size)
                assertNotNull(registry["UrlHttpTestNode"], "Node from HTTP .quirky.kts must be registered")
            } finally {
                httpServer.stop(0)
            }

            // 2. Git repo clone (file://) containing a .quirky.kts pack
            val gitSrc = File(tmpRoot, "sample-git-pack").apply { mkdirs() }
            File(gitSrc, "git_pack_node.quirky.kts").writeText(
                """
                node("GitRepoTestNode") {
                    displayName = "Git Repo Test"
                    category = "custom/test"
                    stringInput("text", default = "from-git")
                    output("STRING", "text")
                    execute { inputs ->
                        NodeResult(listOf(inputs.string("text")))
                    }
                }
                """.trimIndent()
            )
            fun runGit(vararg args: String) {
                val p = ProcessBuilder(listOf("git") + args).directory(gitSrc).redirectErrorStream(true).start()
                val out = p.inputStream.bufferedReader().readText()
                assertEquals(0, p.waitFor(), "git ${args.joinToString(" ")} failed: $out")
            }
            runGit("init", "-b", "main")
            runGit("config", "user.email", "test@quirkyui.local")
            runGit("config", "user.name", "QuirkyTest")
            runGit("add", "-A")
            runGit("commit", "-m", "initial")

            val gitInstalled = manager.installFromUrl("file://${gitSrc.absolutePath}").getOrThrow()
            assertEquals(1, gitInstalled.size)
            assertNotNull(registry["GitRepoTestNode"], "Node from cloned git repo must be registered")
            assertTrue(File(customDir, "sample-git-pack/.git").isDirectory)

            manager.close()
        } finally {
            tmpRoot.deleteRecursively()
        }
    }
}
