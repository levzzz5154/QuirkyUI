package ai.quirkyui.plugins.krea2edit

import ai.quirkyui.core.*
import ai.quirkyui.models.krea2.Krea2Model
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Exact Kotlin port of `ComfyUI-Krea2-Ostris-Edit` (`ostris/ComfyUI-Krea2-Ostris-Edit`):
 * - `TextEncodeKrea2OstrisEdit`: encodes prompt + optional reference images (`image1`..`image3`),
 *   area-fits to 1024×1024 snapped to 16px, VAE-encodes them, and attaches `reference_latents`
 * - `Krea2OstrisEditModelPatch`: ensures Krea 2 runs with `index_timestep_zero` reference latent injection
 */
class Krea2OstrisEditPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-Krea2-Ostris-Edit"

    companion object {
        private const val REF_LATENT_MAX_PIXELS = 1024 * 1024
        private const val REF_SNAP = 16

        private fun fitAreaBchw(nchw: Tensor, maxPixels: Int, snap: Int): Tensor {
            val h = nchw.size(2).toInt()
            val w = nchw.size(3).toInt()
            val scale = min(1.0, sqrt(maxPixels.toDouble() / max(1, w * h)))
            val nw = max(((w * scale) / snap).roundToInt() * snap, snap)
            val nh = max(((h * scale) / snap).roundToInt() * snap, snap)
            if (nh == h && nw == w) return nchw
            return nchw.interpolate2d(nh.toLong(), nw.toLong(), mode = "area")
        }
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("TextEncodeKrea2OstrisEdit") {
            displayName = "Text Encode Krea 2 Ostris Edit"
            category = "ostris/krea2"
            description = "Encode a prompt with optional reference images for a Krea 2 edit LoRA."
            input("clip", "CLIP")
            stringInput("prompt", default = "", multiline = true, dynamicPrompts = true)
            input("vae", "VAE", required = false)
            input("image1", "IMAGE", required = false)
            input("image2", "IMAGE", required = false)
            input("image3", "IMAGE", required = false)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val clip = inp.require<TextEncoderModel>("clip")
                val prompt = inp.string("prompt", "")
                val vae = inp.optional<VaeModel>("vae")
                val images = listOfNotNull(
                    inp.optional<ImageBatch>("image1"),
                    inp.optional<ImageBatch>("image2"),
                    inp.optional<ImageBatch>("image3"),
                )
                val refLatents = mutableListOf<Tensor>()
                val prefixBuilder = StringBuilder()
                for ((idx, img) in images.withIndex()) {
                    prefixBuilder.append("Picture ${idx + 1}: <|vision_start|><|image_pad|><|vision_end|>")
                    if (vae != null) {
                        val resized = untrackedScope {
                            tensorScope {
                                val nchw = img.tensor.float32().permute(0, 3, 1, 2).contiguous()
                                val fitted = fitAreaBchw(nchw, REF_LATENT_MAX_PIXELS, REF_SNAP)
                                val rgb = if (fitted.size(1) > 3) fitted.slice(1, 0, 3) else fitted
                                rgb.permute(0, 2, 3, 1).contiguous().detachFromScope()
                            }
                        }
                        refLatents.add(vae.encode(ImageBatch(resized)))
                        resized.close()
                    }
                }
                val baseCond = clip.encode(prefixBuilder.toString() + prompt)
                val outCond = if (refLatents.isNotEmpty()) {
                    baseCond.map { entry ->
                        @Suppress("UNCHECKED_CAST")
                        val prev = (entry.metadata["reference_latents"] as? List<Tensor>) ?: emptyList()
                        val meta = LinkedHashMap<String, Any?>(entry.metadata)
                        meta["reference_latents"] = prev + refLatents
                        meta["reference_latents_method"] = "index_timestep_zero"
                        ConditioningEntry(entry.cond, meta)
                    }
                } else baseCond
                NodeResult(listOf(outCond))
            }
        },

        quirkyNode("Krea2OstrisEditModelPatch") {
            displayName = "Krea 2 Ostris Edit Model Patch"
            category = "ostris/krea2"
            description = "Patches Krea 2 to inject reference latents as t=0 context tokens for edit LoRAs."
            input("model", "MODEL")
            boolInput("kv_cache", default = false)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                // Krea2Model in QuirkyUI natively supports `reference_latents` with `index_timestep_zero`;
                // wrap forward so any conditioning carrying reference_latents enforces `index_timestep_zero`.
                val patched = model.withForwardWrapper { x, sigma, cond, device, isNeg, next ->
                    val patchedCond = cond.map { entry ->
                        if ("reference_latents" in entry.metadata && entry.metadata["reference_latents_method"] == null) {
                            val meta = LinkedHashMap<String, Any?>(entry.metadata)
                            meta["reference_latents_method"] = "index_timestep_zero"
                            ConditioningEntry(entry.cond, meta)
                        } else entry
                    }
                    next(x, sigma, patchedCond, device, isNeg)
                }
                NodeResult(listOf(patched))
            }
        },
    )
}
