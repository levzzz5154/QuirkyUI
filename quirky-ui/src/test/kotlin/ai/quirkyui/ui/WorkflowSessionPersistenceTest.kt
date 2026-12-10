package ai.quirkyui.ui

import ai.quirkyui.core.NodeRegistry
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.server.QuirkyServer
import ai.quirkyui.ui.client.QuirkyApiClient
import ai.quirkyui.ui.state.GraphEditorState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.net.ServerSocket

class WorkflowSessionPersistenceTest {

    @Test
    fun `saves and restores multi-tab workflow session across restarts`(@TempDir tempDir: File) = runBlocking {
        val port = ServerSocket(0).use { it.localPort }
        val registry = NodeRegistry().also { BuiltinNodes.registerAll(it) }
        val customDir = File("../custom_nodes").takeIf { it.isDirectory } ?: File("custom_nodes")
        val server = QuirkyServer(
            host = "127.0.0.1",
            port = port,
            registry = registry,
            customNodeManager = CustomNodeManager(registry, customDir),
        )
        server.start(wait = false)

        val sessionFile = File(tempDir, "quirky_session.json")
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val client = QuirkyApiClient("http://127.0.0.1:$port")
        try {
            // Session 1: create 2 tabs with distinct graphs, names, camera positions
            val state1 = GraphEditorState(client, scope, sessionFile = sessionFile)
            state1.refreshFromServer(loadTemplateIfEmpty = true)

            state1.newBlankWorkflow()
            state1.currentWorkflowName = "moss_layout.json"
            val n1 = state1.addNode("UC_CreateBoundingBoxes", 100f, 120f, mapOf("width" to "768", "height" to "1152"))
            state1.panX = 210f
            state1.panY = 145f
            state1.zoom = 0.75f

            val tab2 = state1.newWorkflowTab()
            assertEquals(1, tab2)
            state1.currentWorkflowName = "portrait_workflow.json"
            val n2 = state1.addNode("EmptyLatentImage", 320f, 240f, mapOf("width" to "832", "height" to "1216"))
            state1.panX = -40f
            state1.panY = 90f
            state1.zoom = 1.15f

            state1.saveSessionNow()
            assertTrue(sessionFile.isFile, "Session file should be written to disk")

            // Closing an uninitialized state before restore must NOT wipe the saved session
            val uninitState = GraphEditorState(client, scope, sessionFile = sessionFile)
            uninitState.saveSessionNow()

            // Session 2: fresh GraphEditorState restores both tabs and active tab
            val state2 = GraphEditorState(client, scope, sessionFile = sessionFile)
            state2.refreshFromServer(loadTemplateIfEmpty = true)

            assertEquals(2, state2.workflowTabs.size)
            assertEquals(1, state2.activeTabIndex)
            assertEquals("portrait_workflow.json", state2.currentWorkflowName)
            assertEquals(-40f, state2.panX, 0.01f)
            assertEquals(90f, state2.panY, 0.01f)
            assertEquals(1.15f, state2.zoom, 0.01f)
            assertTrue(state2.nodes.any { it.type == "EmptyLatentImage" && it.id == n2.id })

            // Switching to tab 0 restores its workflow and viewport too
            state2.switchWorkflowTab(0)
            assertEquals("moss_layout.json", state2.currentWorkflowName)
            assertEquals(210f, state2.panX, 0.01f)
            assertEquals(145f, state2.panY, 0.01f)
            assertEquals(0.75f, state2.zoom, 0.01f)
            assertTrue(state2.nodes.any { it.type == "UC_CreateBoundingBoxes" && it.id == n1.id })
        } finally {
            client.close()
            scope.cancel()
            server.close()
        }
    }
}
