package ai.quirkyui.plugins

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.builtin.BuiltinNodes
import ai.quirkyui.nodes.scripting.CustomNodeManager
import ai.quirkyui.plugins.microraptor.MicroraptorModel
import ai.quirkyui.torch.*
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.abs

class ProbFormerPluginTest {

    private fun rootDir(): File = File(System.getProperty("user.dir")).let {
        if (File(it, "custom_nodes/probformer.jar").isFile) it else it.parentFile
    }

    private fun dummyCtx(id: String = "1") = NodeExecutionContext("pf-test", id)

    private fun randW(vararg shape: Long, seed: Long, scale: Double = 0.08): Tensor = untrackedScope {
        Tensor.randn(shape, seed = seed, dtype = DType.FLOAT32, device = Device.CPU) * scale
    }

    private fun zerosW(vararg shape: Long): Tensor = untrackedScope {
        Tensor.zeros(*shape, dtype = DType.FLOAT32, device = Device.CPU)
    }

    /** Tiny 4-block (1, 2, 1) Microraptor Planner on CPU (`width=64, heads=2, headDim=32, ch=67, textDim=16`). */
    private fun buildTinyMicroraptor(): MicroraptorModel {
        val w = 64L; val heads = 2; val ch = 67L; val textDim = 16L; val mlp = 96L
        val map = LinkedHashMap<String, Tensor>()
        var s = 1200L
        map["inp.weight"] = randW(w, ch, seed = s++)
        map["t_mlp.0.weight"] = randW(w, 256L, seed = s++)
        map["t_mlp.2.weight"] = randW(w, w, seed = s++)
        map["pool_mlp.0.weight"] = randW(w, textDim, seed = s++)
        map["pool_mlp.2.weight"] = randW(w, w, seed = s++)
        map["text_in.weight"] = randW(w, textDim, seed = s++)
        map["shared_mod.weight"] = randW(6 * w, w, seed = s++)
        map["mid_out.weight"] = randW(w, w, seed = s++)
        for (i in 0 until 4) {
            val bp = "blocks.$i"
            map["$bp.mod_offset"] = zerosW(1L, 6 * w)
            map["$bp.qkv.weight"] = randW(3 * w, w, seed = s++)
            map["$bp.proj.weight"] = randW(w, w, seed = s++)
            if (i % 2 == 0) {
                map["$bp.cross_q.weight"] = randW(w, w, seed = s++)
                map["$bp.cross_kv.weight"] = randW(2 * w, w, seed = s++)
                map["$bp.cross_null"] = zerosW(2 * w)
                map["$bp.cross_proj.weight"] = randW(w, w, seed = s++)
            }
            map["$bp.w12.weight"] = randW(2 * mlp, w, seed = s++)
            map["$bp.w3.weight"] = randW(w, mlp, seed = s++)
        }
        map["out_mod.weight"] = randW(2 * w, w, seed = s++)
        map["out.weight"] = randW(ch, w, seed = s++)
        return MicroraptorModel(
            weights = WeightStore("tiny-microraptor", map),
            isPlanner = true,
            width = w.toInt(),
            heads = heads,
            split = Triple(1, 2, 1),
            inChannels = ch.toInt(),
            outChannels = ch.toInt(),
            textDim = textDim.toInt(),
            refinerLayers = 0,
            modelSampling = ModelSamplingDiscreteFlow(shift = 4.0f, multiplier = 1000.0f),
            computeDtype = DType.FLOAT32,
        )
    }

    @Test
    fun `probformer plugin JAR loads and executes Refine, Diversify, and UncertaintyMap nodes`() = runBlocking {
        val root = rootDir()
        val registry = NodeRegistry()
        BuiltinNodes.registerAll(registry)
        val mgr = CustomNodeManager(registry, File(root, "custom_nodes"))
        val reports = mgr.loadAll()

        val pfReport = reports.firstOrNull { it.source.contains("probformer.jar") }
        assertNotNull(pfReport, "Expected custom_nodes/probformer.jar to be loaded")
        assertTrue(pfReport!!.errors.isEmpty(), "probformer.jar load errors: ${pfReport.errors}")
        assertNotNull(registry["ProbFormerImageRefine"])
        assertNotNull(registry["ProbFormerImageDiversify"])
        assertNotNull(registry["ProbFormerUncertaintyMap"])

        val model = buildTinyMicroraptor()
        try {
            val pos = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 4, 16), seed = 77L)))
            val neg = listOf(ConditioningEntry(Tensor.randn(longArrayOf(1, 4, 16), seed = 78L)))
            val emptyLat = Latent(Tensor.zeros(1, 67, 4, 4))

            // 1. ProbFormerImageRefine node
            val refineNode = registry["ProbFormerImageRefine"]!!
            val refinedModel = refineNode.execute(
                dummyCtx("r1"),
                NodeInputs(
                    mapOf(
                        "model" to model,
                        "enabled" to true,
                        "boundary_fraction" to 0.25,
                        "mask_fraction" to 0.4,
                        "refine_step_fraction" to 0.5,
                        "num_candidates" to 3,
                        "strength" to 1.0,
                        "resolution" to "patch",
                        "query_chunk" to 8,
                    )
                ),
            ).outputs[0] as DiffusionModel

            val baseOut = KSamplerEngine.sample(model, emptyLat, pos, neg, 123L, 4, 3.0f, "euler", "simple", device = Device.CPU)
            val refOut = KSamplerEngine.sample(refinedModel, emptyLat, pos, neg, 123L, 4, 3.0f, "euler", "simple", device = Device.CPU)
            assertArrayEquals(longArrayOf(1, 67, 4, 4), refOut.samples.shape)
            val refDiff = (baseOut.samples - refOut.samples).abs().mean().itemDouble()
            assertTrue(refDiff > 1e-5 && refDiff.isFinite(), "Refine should alter trajectory: diff=$refDiff")

            // 2. ProbFormerImageDiversify node
            val divNode = registry["ProbFormerImageDiversify"]!!
            val divModel = divNode.execute(
                dummyCtx("d1"),
                NodeInputs(
                    mapOf(
                        "model" to model,
                        "enabled" to true,
                        "init_depth_fraction" to 0.25,
                        "sample_depth_fraction" to 0.5,
                        "start_step" to 1,
                        "end_step" to 2,
                        "num_candidates" to 3,
                        "strength" to 15.0,
                        "token_seed" to 5,
                        "query_chunk" to 8,
                    )
                ),
            ).outputs[0] as DiffusionModel

            val divOut = KSamplerEngine.sample(divModel, emptyLat, pos, neg, 123L, 4, 3.0f, "euler", "simple", device = Device.CPU)
            assertArrayEquals(longArrayOf(1, 67, 4, 4), divOut.samples.shape)
            val divDiff = (baseOut.samples - divOut.samples).abs().mean().itemDouble()
            assertTrue(divDiff > 1e-5 && divDiff.isFinite(), "Diversify should alter trajectory: diff=$divDiff")

            // 3. ProbFormerUncertaintyMap node
            val mapNode = registry["ProbFormerUncertaintyMap"]!!
            val mapRes = mapNode.execute(
                dummyCtx("u1"),
                NodeInputs(
                    mapOf(
                        "model" to model,
                        "latent" to emptyLat,
                        "positive" to pos,
                        "negative" to neg,
                        "seed" to 123,
                        "step_percent" to 0.2,
                        "cfg" to 3.0,
                        "boundary_fraction" to 0.25,
                        "mask_fraction" to 0.5,
                        "num_candidates" to 3,
                        "resolution" to "patch",
                        "query_chunk" to 8,
                    )
                ),
            )
            val heatmap = mapRes.outputs[0] as ImageBatch
            val refineMask = mapRes.outputs[1] as Tensor
            val scoreMask = mapRes.outputs[2] as Tensor
            assertArrayEquals(longArrayOf(1, 4, 4, 3), heatmap.tensor.shape)
            assertArrayEquals(longArrayOf(1, 4, 4), refineMask.shape)
            assertArrayEquals(longArrayOf(1, 4, 4), scoreMask.shape)
            assertEquals(8, refineMask.toFloatArray().count { it > 0.5f }) // 0.5 * 16 = 8

            // Clean up
            baseOut.samples.close()
            refOut.samples.close()
            divOut.samples.close()
            heatmap.tensor.close()
            refineMask.close()
            scoreMask.close()
            emptyLat.samples.close()
            for (e in pos) e.cond.close()
            for (e in neg) e.cond.close()
        } finally {
            model.weights.close()
        }
    }
}
