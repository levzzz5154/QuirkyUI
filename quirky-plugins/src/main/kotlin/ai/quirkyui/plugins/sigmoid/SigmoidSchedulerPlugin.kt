package ai.quirkyui.plugins.sigmoid

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.random.Random

/**
 * Exact Kotlin port of `ComfyUI_SigmoidOffsetScheduler`:
 * - Registers `sigmoid_offset` and `random_ahh` into [SchedulerRegistry]
 * - Exposes `SigmoidOffsetScheduler` and `RandomAhhScheduler` nodes
 */
class SigmoidSchedulerPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI_SigmoidOffsetScheduler"
    private val ownerId = "plugin:sigmoid-scheduler"

    override fun onLoad() {
        SchedulerRegistry.register("sigmoid_offset", ownerId) { ms, steps ->
            sigmoidOffsetSigmas(ms, steps, squareK = 1.0, baseC = 0.5)
        }
        SchedulerRegistry.register("random_ahh", ownerId) { ms, steps ->
            randomAhhSigmas(ms, steps, seed = 30L)
        }
    }

    override fun onUnload() {
        SchedulerRegistry.unregisterByOwner(ownerId)
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("SigmoidOffsetScheduler") {
            displayName = "SigmoidOffsetScheduler"
            category = "sampling/custom_sampling/schedulers"
            input("model", "MODEL")
            intInput("steps", default = 30, min = 1, max = 10000)
            floatInput("square_k", default = 1.0, min = 0.0, max = 5.0, step = 0.01)
            floatInput("base_c", default = 0.5, min = -5.0, max = 5.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val sigmas = sigmoidOffsetSigmas(
                    model.modelSampling,
                    inp.int("steps", 30),
                    inp.double("square_k", 1.0),
                    inp.double("base_c", 0.5),
                )
                NodeResult(listOf(SigmasSpec(sigmas, 1.0f)))
            }
        },

        quirkyNode("RandomAhhScheduler") {
            displayName = "RandomAhhScheduler"
            category = "sampling/custom_sampling/schedulers"
            input("model", "MODEL")
            intInput("steps", default = 30, min = 1, max = 10000)
            intInput("seed", default = 30, min = 0, max = 100000)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val sigmas = randomAhhSigmas(model.modelSampling, inp.int("steps", 30), inp.long("seed", 30L))
                NodeResult(listOf(SigmasSpec(sigmas, 1.0f)))
            }
        },
    )

    companion object {
        fun sigmoidOffsetSigmas(ms: ModelSampling, steps: Int, squareK: Double = 1.0, baseC: Double = 0.5): FloatArray {
            val table = ms.sigmas
            if (table.size < 2) return floatArrayOf(1.0f, 0.0f)
            if (steps <= 0) return floatArrayOf(table.last(), 0.0f)
            val totalTs = table.size - 1
            val shift = 2.0 * (baseC - 0.5)

            fun sig(u: Double): Double {
                val x = (8.0 * u - 4.0) + shift * 4.0
                val kx = squareK * x
                return when {
                    kx > 700.0 -> 1.0
                    kx < -700.0 -> 0.0
                    else -> 1.0 / (1.0 + exp(-kx))
                }
            }

            val sigs = ArrayList<Float>(steps + 1)
            var lastT = -1
            for (i in 0 until steps) {
                val u = i.toDouble() / steps.toDouble()
                val transformed = 1.0 - sig(u)
                val mapped = (transformed * totalTs).roundToInt().coerceIn(0, totalTs)
                if (mapped != lastT) {
                    sigs.add(table[mapped])
                }
                lastT = mapped
            }
            sigs.add(0.0f)
            return sigs.toFloatArray()
        }

        fun randomAhhSigmas(ms: ModelSampling, steps: Int, seed: Long = 30L): FloatArray {
            val table = ms.sigmas
            if (table.size < 2) return floatArrayOf(1.0f, 0.0f)
            if (steps <= 1) return floatArrayOf(table.last(), 0.0f)
            val rng = Random(seed)
            val totalTs = table.size - 1
            val inner = MutableList((steps - 2).coerceAtLeast(0)) { rng.nextDouble() }
            inner.sortDescending()
            val allT = listOf(1.0) + inner
            val sigs = ArrayList<Float>(steps + 1)
            var lastT = -1
            for (v in allT) {
                val mapped = (v * totalTs).roundToInt().coerceIn(0, totalTs)
                if (mapped != lastT) sigs.add(table[mapped])
                lastT = mapped
            }
            sigs.add(0.0f)
            return sigs.toFloatArray()
        }
    }
}
