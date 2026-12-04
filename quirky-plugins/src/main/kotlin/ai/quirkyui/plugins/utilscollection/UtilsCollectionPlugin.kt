package ai.quirkyui.plugins.utilscollection

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlin.math.*

/**
 * Kotlin port of silveroxides' `ComfyUI-UtilsCollection` core utility nodes
 * (complementing QuirkyUI's built-in `UC_CreateBoundingBoxes` & `UC_MOSSImageBBoxConvert`):
 * - `UC_AdjustedResolutionParameters`, `UC_ResolutionSelectorExtended`, `UC_ImageScaleAndResolutionPicker`
 * - `UC_Image_Color_Noise`, `UC_ExtractPrevalentColors`
 * - `UC_TextEncodeKrea2SystemPrompt`, `UC_TextEncodeFlux2SystemPrompt`, `UC_TextEncodeKleinSystemPrompt`,
 *   `UC_TextEncodeZITSystemPrompt`, `UC_TextEncodeSystemPrompt`, `UC_WeightedTextEncodeSystemPrompt`
 * - `UC_ConditioningMultiConcat`, `UC_LatentBatchStats`, `UC_ImageColorMatch`, `UC_MaskFeatherAndMorph`
 */
class UtilsCollectionPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-UtilsCollection"

    companion object {
        const val SYS_KREA2 = "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:"
        const val SYS_FLUX2 = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation."
        const val SYS_KLEIN = "You are an assistant designed to generate superior images with the highest degree of image-text alignment based on textual prompts."
        const val SYS_ZIT = "You are an assistant designed to generate high-quality images based on user prompts."

        val RESOLUTIONS = linkedMapOf(
            "1024x1024 (1:1)" to (1024 to 1024),
            "1152x896 (9:7)" to (1152 to 896),
            "896x1152 (7:9)" to (896 to 1152),
            "1216x832 (3:2)" to (1216 to 832),
            "832x1216 (2:3)" to (832 to 1216),
            "1344x768 (7:4)" to (1344 to 768),
            "768x1344 (4:7)" to (768 to 1344),
            "1536x640 (12:5)" to (1536 to 640),
            "640x1536 (5:12)" to (640 to 1536),
            "1280x768 (5:3)" to (1280 to 768),
            "768x1280 (3:5)" to (768 to 1280),
            "1440x1080 (4:3)" to (1440 to 1080),
            "1080x1440 (3:4)" to (1080 to 1440),
            "1920x1088 (16:9)" to (1920 to 1088),
        )
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("UC_AdjustedResolutionParameters") {
            displayName = "UC Adjusted Resolution Parameters"
            category = "UtilsCollection/resolution"
            intInput("width", default = 1024, min = 64, max = 8192, step = 8)
            intInput("height", default = 1024, min = 64, max = 8192, step = 8)
            floatInput("megapixels", default = 1.0, min = 0.1, max = 16.0, step = 0.1)
            intInput("divisible_by", default = 16, min = 8, max = 128, step = 8)
            output("width", "INT")
            output("height", "INT")
            output("aspect_ratio", "FLOAT")
            execute { inp ->
                val w = inp.int("width", 1024).toDouble()
                val h = inp.int("height", 1024).toDouble()
                val mp = inp.double("megapixels", 1.0) * 1_000_000.0
                val div = inp.int("divisible_by", 16).coerceAtLeast(1)
                val sc = sqrt(mp / (w * h).coerceAtLeast(1.0))
                val nw = max(div, ((w * sc) / div).roundToInt() * div)
                val nh = max(div, ((h * sc) / div).roundToInt() * div)
                NodeResult(listOf(nw, nh, nw.toDouble() / nh.toDouble()))
            }
        },

        quirkyNode("UC_ResolutionSelectorExtended") {
            displayName = "UC Resolution Selector Extended"
            category = "UtilsCollection/resolution"
            comboInput("preset", RESOLUTIONS.keys.toList(), default = "1024x1024 (1:1)")
            boolInput("swap_dimensions", default = false)
            floatInput("scale", default = 1.0, min = 0.25, max = 4.0, step = 0.05)
            intInput("divisible_by", default = 16, min = 8, max = 128, step = 8)
            output("width", "INT")
            output("height", "INT")
            output("LATENT", "LATENT")
            execute { inp ->
                val (bw, bh) = RESOLUTIONS[inp.string("preset", "1024x1024 (1:1)")] ?: (1024 to 1024)
                val sc = inp.double("scale", 1.0)
                val div = inp.int("divisible_by", 16).coerceAtLeast(1)
                var w = max(div, ((bw * sc) / div).roundToInt() * div)
                var h = max(div, ((bh * sc) / div).roundToInt() * div)
                if (inp.bool("swap_dimensions", false)) { val tmp = w; w = h; h = tmp }
                val lat = untrackedScope { Tensor.zeros(1L, 4L, max(1, h / 8).toLong(), max(1, w / 8).toLong()) }
                NodeResult(listOf(w, h, Latent(lat)))
            }
        },

        quirkyNode("UC_ImageScaleAndResolutionPicker") {
            displayName = "UC Image Scale & Resolution Picker"
            category = "UtilsCollection/resolution"
            input("image", "IMAGE")
            floatInput("target_megapixels", default = 1.0, min = 0.1, max = 16.0, step = 0.1)
            intInput("divisible_by", default = 16, min = 8, max = 128, step = 8)
            comboInput("method", listOf("bicubic", "bilinear", "area", "nearest-exact"), default = "bicubic")
            output("IMAGE", "IMAGE")
            output("width", "INT")
            output("height", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val mp = inp.double("target_megapixels", 1.0) * 1_000_000.0
                val div = inp.int("divisible_by", 16).coerceAtLeast(1)
                val sc = sqrt(mp / (img.width.toDouble() * img.height.toDouble()).coerceAtLeast(1.0))
                val nw = max(div, ((img.width * sc) / div).roundToInt() * div)
                val nh = max(div, ((img.height * sc) / div).roundToInt() * div)
                val out = untrackedScope {
                    tensorScope {
                        img.tensor.permute(0, 3, 1, 2).contiguous()
                            .interpolate2d(nh.toLong(), nw.toLong(), mode = inp.string("method", "bicubic"))
                            .clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous().detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out), nw, nh))
            }
        },

        quirkyNode("UC_Image_Color_Noise") {
            displayName = "UC Image Color Noise"
            category = "UtilsCollection/image"
            intInput("width", default = 1024, min = 16, max = 8192, step = 8)
            intInput("height", default = 1024, min = 16, max = 8192, step = 8)
            stringInput("hex_color", default = "#808080")
            floatInput("noise_strength", default = 0.15, min = 0.0, max = 1.0, step = 0.01)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val w = inp.int("width", 1024).toLong(); val h = inp.int("height", 1024).toLong()
                val hex = inp.string("hex_color", "#808080").trim().removePrefix("#")
                val rgb = hex.toIntOrNull(16) ?: 0x808080
                val r = ((rgb shr 16) and 0xFF) / 255f
                val g = ((rgb shr 8) and 0xFF) / 255f
                val b = (rgb and 0xFF) / 255f
                val ns = inp.double("noise_strength", 0.15)
                val out = untrackedScope {
                    tensorScope {
                        val base = Tensor.fromFloatArray(floatArrayOf(r, g, b), 1L, 1L, 1L, 3L).expand(1L, h, w, 3L)
                        val noise = Tensor.randn(longArrayOf(1L, h, w, 3L), seed = inp.long("seed", 0L), dtype = DType.FLOAT32)
                        (base + noise * ns).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("UC_ExtractPrevalentColors") {
            displayName = "UC Extract Prevalent Colors"
            category = "UtilsCollection/image"
            input("image", "IMAGE")
            intInput("num_colors", default = 5, min = 1, max = 16)
            output("hex_colors", "STRING")
            output("palette_image", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val k = inp.int("num_colors", 5).coerceIn(1, 16)
                val arr = img.tensor.select(0, 0).float32().cpu().contiguous().toFloatArray()
                val pixels = img.width * img.height; val c = img.channels
                // 4-bit per channel histogram quantization (4096 bins)
                val counts = IntArray(4096)
                val rSum = DoubleArray(4096); val gSum = DoubleArray(4096); val bSum = DoubleArray(4096)
                val stride = max(1, pixels / 32768)
                var i = 0
                while (i < pixels) {
                    val base = i * c
                    val rv = arr[base].coerceIn(0f, 1f)
                    val gv = arr[base + if (c > 1) 1 else 0].coerceIn(0f, 1f)
                    val bv = arr[base + if (c > 2) 2 else 0].coerceIn(0f, 1f)
                    val bin = ((rv * 15).toInt() shl 8) or ((gv * 15).toInt() shl 4) or (bv * 15).toInt()
                    counts[bin]++
                    rSum[bin] += rv; gSum[bin] += gv; bSum[bin] += bv
                    i += stride
                }
                val topBins = counts.indices.filter { counts[it] > 0 }.sortedByDescending { counts[it] }.take(k)
                val colors = topBins.map { b ->
                    val cnt = counts[b].toDouble()
                    Triple((rSum[b] / cnt).toFloat(), (gSum[b] / cnt).toFloat(), (bSum[b] / cnt).toFloat())
                }.ifEmpty { listOf(Triple(0.5f, 0.5f, 0.5f)) }

                val hexStr = colors.joinToString(", ") { (r, g, b) ->
                    "#%02X%02X%02X".format((r * 255).roundToInt().coerceIn(0, 255), (g * 255).roundToInt().coerceIn(0, 255), (b * 255).roundToInt().coerceIn(0, 255))
                }
                val swatchW = 64; val pw = swatchW * colors.size; val ph = 64
                val pal = FloatArray(ph * pw * 3)
                for (y in 0 until ph) {
                    for ((ci, col) in colors.withIndex()) {
                        for (x in 0 until swatchW) {
                            val idx = (y * pw + ci * swatchW + x) * 3
                            pal[idx] = col.first; pal[idx + 1] = col.second; pal[idx + 2] = col.third
                        }
                    }
                }
                val palImg = ImageBatch(untrackedScope { Tensor.fromFloatArray(pal, 1L, ph.toLong(), pw.toLong(), 3L) })
                NodeResult(listOf(hexStr, palImg))
            }
        },

        ucSystemPromptNode("UC_TextEncodeKrea2SystemPrompt", "UC Text Encode Krea 2 System Prompt", SYS_KREA2),
        ucSystemPromptNode("UC_TextEncodeFlux2SystemPrompt", "UC Text Encode Flux2 System Prompt", SYS_FLUX2),
        ucSystemPromptNode("UC_TextEncodeKleinSystemPrompt", "UC Text Encode Klein System Prompt", SYS_KLEIN),
        ucSystemPromptNode("UC_TextEncodeZITSystemPrompt", "UC Text Encode ZIT System Prompt", SYS_ZIT),
        ucSystemPromptNode("UC_TextEncodeSystemPrompt", "UC Text Encode System Prompt", SYS_FLUX2),

        quirkyNode("UC_WeightedTextEncodeSystemPrompt") {
            displayName = "UC Weighted Text Encode System Prompt"
            category = "UtilsCollection/conditioning"
            input("clip", "CLIP")
            stringInput("system_prompt", default = SYS_FLUX2, multiline = true)
            stringInput("prompt", default = "", multiline = true, dynamicPrompts = true)
            floatInput("weight", default = 1.0, min = 0.0, max = 4.0, step = 0.05)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val clip = inp.require<TextEncoderModel>("clip")
                val w = inp.double("weight", 1.0)
                val base = clip.encode(inp.string("prompt"), mapOf("system_prompt" to inp.string("system_prompt")))
                val out = if (abs(w - 1.0) < 1e-4) base else base.map { e ->
                    ConditioningEntry(untrackedScope { e.cond * w }, e.metadata)
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("UC_ConditioningMultiConcat") {
            displayName = "UC Conditioning Multi Concat"
            category = "UtilsCollection/conditioning"
            input("cond_1", "CONDITIONING")
            input("cond_2", "CONDITIONING", required = false)
            input("cond_3", "CONDITIONING", required = false)
            input("cond_4", "CONDITIONING", required = false)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val list = (1..4).mapNotNull { inp.optional<Conditioning>("cond_$it") }.flatten()
                if (list.size <= 1) return@execute NodeResult(listOf(list))
                val merged = untrackedScope { Tensor.cat(list.map { it.cond }, dim = 1) }
                NodeResult(listOf(listOf(ConditioningEntry(merged, list.first().metadata))))
            }
        },

        quirkyNode("UC_LatentBatchStats") {
            displayName = "UC Latent Batch Stats"
            category = "UtilsCollection/latent"
            input("samples", "LATENT")
            output("LATENT", "LATENT")
            output("stats", "STRING")
            output("mean", "FLOAT")
            output("std", "FLOAT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val (m, s) = tensorScope {
                    val x = lat.samples.float32()
                    val mean = x.mean().itemDouble()
                    val std = ((x - mean).pow(2.0).mean().itemDouble()).coerceAtLeast(0.0).let(::sqrt)
                    mean to std
                }
                val info = "shape=${lat.samples.shape.contentToString()} mean=${"%.4f".format(m)} std=${"%.4f".format(s)}"
                NodeResult(listOf(lat, info, m, s))
            }
        },

        quirkyNode("UC_ImageColorMatch") {
            displayName = "UC Image Color Match"
            category = "UtilsCollection/image"
            input("reference", "IMAGE")
            input("target", "IMAGE")
            floatInput("strength", default = 1.0, min = 0.0, max = 1.0, step = 0.05)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val ref = inp.require<ImageBatch>("reference").tensor
                val tgt = inp.require<ImageBatch>("target").tensor
                val str = inp.double("strength", 1.0)
                val out = untrackedScope {
                    tensorScope {
                        val r = ref.float32(); val t = tgt.float32()
                        val rM = r.mean(longArrayOf(1, 2), keepDim = true)
                        val rS = ((r - rM).pow(2.0).mean(longArrayOf(1, 2), keepDim = true) + 1e-6).sqrt()
                        val tM = t.mean(longArrayOf(1, 2), keepDim = true)
                        val tS = ((t - tM).pow(2.0).mean(longArrayOf(1, 2), keepDim = true) + 1e-6).sqrt()
                        val m = (t - tM) * (rS / tS) + rM
                        (t * (1.0 - str) + m * str).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("UC_MaskFeatherAndMorph") {
            displayName = "UC Mask Feather And Morph"
            category = "UtilsCollection/mask"
            input("mask", "MASK")
            intInput("morph_radius", default = 0, min = -64, max = 64)
            floatInput("feather_radius", default = 4.0, min = 0.0, max = 64.0, step = 0.5)
            output("MASK", "MASK")
            execute { inp ->
                val mask = inp.require<Tensor>("mask")
                val mr = inp.int("morph_radius", 0)
                val fr = inp.double("feather_radius", 4.0)
                val out = untrackedScope {
                    tensorScope {
                        var m = (if (mask.ndim == 2) mask.unsqueeze(0) else mask).float32().unsqueeze(1).clamp(0.0, 1.0)
                        if (mr != 0) {
                            val r = abs(mr).coerceAtMost(32); val k = 2 * r + 1
                            m = if (mr > 0) m.maxPool2d(k, stride = 1, padding = r) else -((-m).maxPool2d(k, stride = 1, padding = r))
                        }
                        if (fr > 0.1) {
                            val k = (fr.roundToInt() * 2 + 1).coerceIn(3, 63)
                            val half = (k - 1) * 0.5; val sigma = (fr / 2.0).coerceAtLeast(0.5)
                            val k1d = FloatArray(k) { i -> exp(-0.5 * ((i - half) / sigma).pow(2)).toFloat() }
                            val sum = k1d.sum()
                            val k2d = FloatArray(k * k)
                            for (y in 0 until k) for (x in 0 until k) k2d[y * k + x] = (k1d[y] / sum) * (k1d[x] / sum)
                            val kern = Tensor.fromFloatArray(k2d, 1L, 1L, k.toLong(), k.toLong()).to(m.device)
                            val pad = (k / 2).toLong()
                            m = m.pad(longArrayOf(pad, pad, pad, pad), mode = "reflect").conv2d(kern)
                        }
                        m.clamp(0.0, 1.0).squeeze(1).detachFromScope()
                    }
                }
                NodeResult(listOf(out))
            }
        },

        ucSwitchInverseNode("UC_SwitchInverseNode", "Switch (Inverse)", soft = false),
        ucSwitchInverseNode("ComfySwitchInverseNode", "Switch (Inverse) (Legacy)", soft = false),
        ucSwitchInverseNode("UC_SoftSwitchInverseNode", "Soft Switch (Inverse)", soft = true),
        ucSwitchInverseNode("ComfySoftSwitchInverseNode", "Soft Switch (Inverse) (Legacy)", soft = true),

        quirkyNode("UC_SigmaRescale") {
            displayName = "Sigma Rescale"
            category = "UtilsCollection/sigmas"
            input("sigmas", "SIGMAS")
            floatInput("start_sigma", default = 1.0, min = 0.0, max = 1000.0, step = 0.01)
            floatInput("end_sigma", default = 0.0, min = 0.0, max = 1000.0, step = 0.01)
            output("Sigmas", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val arr = s.sigmas.copyOf()
                if (arr.size >= 2) {
                    val mn = arr.minOrNull()?.toDouble() ?: 0.0
                    val mx = arr.maxOrNull()?.toDouble() ?: 1.0
                    val span = (mx - mn).takeIf { abs(it) > 1e-12 } ?: 1.0
                    val startS = inp.double("start_sigma", 1.0)
                    val endS = inp.double("end_sigma", 0.0)
                    for (i in arr.indices) {
                        arr[i] = (((arr[i] - mn) / span) * (startS - endS) + endS).toFloat()
                    }
                }
                NodeResult(listOf(SigmasSpec(arr, s.denoise)))
            }
        },

        quirkyNode("UC_DiscardPenultimateSigma") {
            displayName = "Discard Penultimate Sigma"
            category = "UtilsCollection/sigmas"
            input("sigmas", "SIGMAS")
            output("Sigmas", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val out = if (s.sigmas.size > 2) {
                    val res = FloatArray(s.sigmas.size - 1)
                    for (i in 0 until s.sigmas.size - 2) res[i] = s.sigmas[i]
                    res[res.lastIndex] = s.sigmas.last()
                    res
                } else s.sigmas.copyOf()
                NodeResult(listOf(SigmasSpec(out, s.denoise)))
            }
        },
    )

    private fun ucSwitchInverseNode(classType: String, title: String, soft: Boolean): NodeDefinition = quirkyNode(classType) {
        displayName = title
        category = "UtilsCollection/logic"
        boolInput("switch", default = false)
        input("on_true", "*", required = !soft, lazy = true)
        input("on_false", "*", required = !soft, lazy = true)
        output("output", "*")
        checkLazyStatus { inp, needed ->
            val pick = if (inp.bool("switch", false)) "on_true" else "on_false"
            if (pick in needed) listOf(pick) else emptyList()
        }
        execute { inp ->
            val sw = inp.bool("switch", false)
            val chosen = if (sw) inp["on_true"] else inp["on_false"]
            val fallback = if (chosen == null && soft) (if (sw) inp["on_false"] else inp["on_true"]) else chosen
            NodeResult(listOf(fallback))
        }
    }

    private fun ucSystemPromptNode(classType: String, title: String, defaultSys: String): NodeDefinition = quirkyNode(classType) {
        displayName = title
        category = "UtilsCollection/conditioning"
        input("clip", "CLIP")
        stringInput("system_prompt", default = defaultSys, multiline = true)
        stringInput("prompt", default = "", multiline = true, dynamicPrompts = true)
        output("CONDITIONING", "CONDITIONING")
        execute { inp ->
            val clip = inp.require<TextEncoderModel>("clip")
            val cond = clip.encode(inp.string("prompt"), mapOf("system_prompt" to inp.string("system_prompt")))
            NodeResult(listOf(cond))
        }
    }
}
