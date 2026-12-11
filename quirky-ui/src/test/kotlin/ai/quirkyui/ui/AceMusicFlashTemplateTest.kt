package ai.quirkyui.ui

import ai.quirkyui.core.NodeRegistry
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.server.QuirkyServer
import ai.quirkyui.ui.client.QuirkyApiClient
import ai.quirkyui.ui.state.GraphEditorState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.net.ServerSocket

class AceMusicFlashTemplateTest {

    @Test
    fun `test ACE Music v1 Flash template wires cleanly and builds valid PromptGraph`() = runBlocking {
        val port = ServerSocket(0).use { it.localPort }
        val registry = NodeRegistry().also { BuiltinNodes.registerAll(it) }
        val server = QuirkyServer(host = "127.0.0.1", port = port, registry = registry)
        server.start(wait = false)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val client = QuirkyApiClient("http://127.0.0.1:$port")
            val state = GraphEditorState(client, scope)
            state.refreshFromServer(loadTemplateIfEmpty = false)

            // Verify all ACE Music Flash & Audio nodes are exposed in /object_info
            val requiredTypes = listOf(
                "AceMusicFlashGenerateABC",
                "TextEncodeAceMusicFlash",
                "EmptyAceMusicFlashLatentAudio",
                "SampleAceMusicFlash",
                "VAEDecodeAudio",
                "SaveAudio",
                "SaveAudioMP3",
                "SaveAudioOpus",
                "SaveAudioAdvanced",
                "PreviewAudio",
                "SeedNode",
            )
            for (t in requiredTypes) {
                assertTrue(t in state.schemas, "Missing node schema '$t' in /object_info")
            }

            // Load ACE Music v1 Flash template (12 executable nodes + 3 MarkdownNote usage notes)
            state.loadAceMusicFlashTemplate()
            assertEquals("audio_ace_music_flash.json", state.currentWorkflowName)
            assertEquals(15, state.nodes.size)
            assertEquals(3, state.nodes.count { it.type == "MarkdownNote" })
            assertEquals(5, state.groups.size)
            assertTrue(state.links.size >= 20, "Expected >= 20 links, got ${state.links.size}")

            // Verify compiled API prompt graph omits MarkdownNote nodes and wires all 12 executable nodes cleanly
            val prompt = state.buildPromptGraph()
            assertEquals(12, prompt.size)
            val samplerNode = prompt.values.first { it.classType == "KSampler" }
            assertEquals("\"ab3\"", samplerNode.inputs["sampler_name"].toString())
            assertEquals("\"simple\"", samplerNode.inputs["scheduler"].toString())
            assertEquals("15", samplerNode.inputs["steps"].toString())
            assertEquals("1.0", samplerNode.inputs["cfg"].toString())

            val genMusicNode = prompt.values.first { it.classType == "TextEncodeAceMusicFlash" }
            assertEquals("\"use supplied plan\"", genMusicNode.inputs["plan_mode"].toString())
            assertTrue(genMusicNode.inputs["plan"] != null, "Expected 'plan' linked into TextEncodeAceMusicFlash")
            assertTrue(genMusicNode.inputs["abc"] != null, "Expected 'abc' linked into TextEncodeAceMusicFlash")

            val saveAudioNode = prompt.values.first { it.classType == "SaveAudioAdvanced" }
            assertEquals("\"mp3\"", saveAudioNode.inputs["format"].toString())
            assertEquals("\"V0\"", saveAudioNode.inputs["quality"].toString())
        } finally {
            server.close()
        }
    }
}
