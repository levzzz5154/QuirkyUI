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
}
