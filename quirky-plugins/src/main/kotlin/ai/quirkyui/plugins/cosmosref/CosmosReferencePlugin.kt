package ai.quirkyui.plugins.cosmosref

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*

/**
 * Exact Kotlin port of `ComfyUI-Cosmos-Reference` (`ApplyCosmosReferenceLatent`):
 * Concatenates reference latent(s) along the temporal dimension `dim = 2` for Anima / Cosmos DiT
 * and slices the model output back to the original temporal length.
 */
class CosmosReferencePlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-Cosmos-Reference"

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("ApplyCosmosReferenceLatent") {
            displayName = "Apply Cosmos Reference Latent"
            category = "conditioning"
            input("model", "MODEL")
            input("ref_latent_1", "LATENT", required = false)
            input("latent", "LATENT", required = false)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val refLat = inp.optional<Latent>("ref_latent_1") ?: inp.optional<Latent>("latent")
                    ?: return@execute NodeResult(listOf(model))

                val refProcCpu = untrackedScope {
                    tensorScope {
                        var t = model.latentFormat.processIn(refLat.samples.float32())
                        if (t.ndim == 4) t = t.unsqueeze(2)
                        t.cpu().detachFromScope()
                    }
                }

                val wrapped = model.withForwardWrapper { x, sigma, cond, device, isNeg, next ->
                    tensorScope {
                        val x5d = if (x.ndim == 4) x.unsqueeze(2) else x
                        val origT = x5d.size(2)
                        val refDev = refProcCpu.to(device = device, dtype = x5d.dtype)
                        val xCat = Tensor.cat(listOf(x5d, refDev), dim = 2)
                        val out = next(xCat, sigma, cond, device, isNeg)
                        if (out.ndim == 5) out.slice(2, 0, origT) else out
                    }
                }
                NodeResult(listOf(wrapped))
            }
        },
    )
}
