package ai.quirkyui.plugins

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.plugins.animalllite.AnimaLLLitePlugin
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File

class AnimaLLLiteParityTest {

    @Test
    fun `AnimaLLLitePlugin matches kohya-ss reference cond_emb and v2 FiLM module output on real weights`() {
        val file = File(System.getProperty("user.home"), "ComfyUI/models/controlnet/anima-lllite-inpainting-v2.safetensors")
        if (!file.isFile) return

        val plugin = AnimaLLLitePlugin()
        val ll = plugin.loadWeights(file)
        try {
            assertEquals(4, ll.condInChannels, "Inpainting v2 weights must detect cond_in_channels=4")
            assertTrue(ll.maskedInput, "Inpainting v2 weights must detect lllite.inpaint_masked_input=true")
            assertEquals(
                "lllite_dit_blocks_0_self_attn_q_proj",
                plugin.mapLayerPrefixToLlliteKey("net.blocks.0.self_attn.q_proj", ll),
            )
            assertEquals(
                "lllite_dit_blocks_11_mlp_layer1",
                plugin.mapLayerPrefixToLlliteKey("model.diffusion_model.blocks.11.mlp.layer1", ll),
            )
            assertNull(plugin.mapLayerPrefixToLlliteKey("net.llm_adapter.blocks.0.self_attn.q_proj", ll))

            val h = 128; val w = 128
            val imgArr = FloatArray(h * w * 3) { i -> i.toFloat() / (h * w * 3 - 1).toFloat() }
            val maskArr = FloatArray(h * w) { idx -> if ((idx % w) >= w / 2) 0.8f else 0.0f }
            val imgT = Tensor.fromFloatArray(imgArr, 1L, h.toLong(), w.toLong(), 3L)
            val maskT = Tensor.fromFloatArray(maskArr, 1L, h.toLong(), w.toLong())

            val condEmb = plugin.encodeConditioning(ll, ImageBatch(imgT), maskT, latH = 16, latW = 16, device = Device.CPU, dtype = DType.FLOAT32)
            assertArrayEquals(longArrayOf(1L, 64L, 64L), condEmb.shape)
            val condVals = condEmb.float32().toFloatArray()
            val pyCondFirst5 = floatArrayOf(0.531125f, -0.899835f, -0.100826f, -0.241706f, 0.063164f)
            for (i in 0 until 5) {
                assertEquals(pyCondFirst5[i], condVals[i], 2e-2f, "condEmb[$i] mismatch vs kohya-ss reference")
            }

            val xArr = FloatArray(64 * 2048) { i -> -0.5f + i.toFloat() / (64 * 2048 - 1).toFloat() }
            val x = Tensor.fromFloatArray(xArr, 1L, 64L, 2048L)
            val out = plugin.applyLlliteModule(ll, "lllite_dit_blocks_0_self_attn_q_proj", x, condEmb, 1.0, Device.CPU)
            val deltaVals = tensorScope { (out.float32() - x.float32()).toFloatArray() }
            val pyDeltaFirst5 = floatArrayOf(0.788375f, -1.337562f, 0.142411f, 0.589530f, -0.657019f)
            for (i in 0 until 5) {
                assertEquals(pyDeltaFirst5[i], deltaVals[i], 3e-2f, "delta[$i] mismatch vs kohya-ss reference")
            }

            out.close(); x.close(); condEmb.close(); imgT.close(); maskT.close()
        } finally {
            ll.store.close()
        }
    }
}
