package ai.quirkyui.plugins.kjnodes

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import kotlin.math.*

/**
 * Kotlin port of Kijai's `ComfyUI-KJNodes` core QoL, math, string, sigma, latent,
 * conditioning, model, image, and mask nodes.
 */
class KjNodesPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-KJNodes"

    override fun createNodes(): List<NodeDefinition> = listOf(
        // ==================== CONSTANTS, STRINGS & MATH ====================
        quirkyNode("INTConstant") {
            displayName = "INT Constant"
            category = "KJNodes/constants"
            intInput("value", default = 0, min = Long.MIN_VALUE / 2, max = Long.MAX_VALUE / 2)
            output("value", "INT")
            execute { inp -> NodeResult(listOf(inp.long("value", 0L))) }
        },

        quirkyNode("FloatConstant") {
            displayName = "Float Constant"
            category = "KJNodes/constants"
            floatInput("value", default = 0.0, min = -1e9, max = 1e9, step = 0.01)
            output("value", "FLOAT")
            execute { inp -> NodeResult(listOf(inp.double("value", 0.0))) }
        },

        quirkyNode("BOOLConstant") {
            displayName = "BOOL Constant"
            category = "KJNodes/constants"
            boolInput("value", default = false)
            output("value", "BOOLEAN")
            execute { inp -> NodeResult(listOf(inp.bool("value", false))) }
        },

        quirkyNode("StringConstant") {
            displayName = "String Constant"
            category = "KJNodes/constants"
            stringInput("string", default = "")
            output("string", "STRING")
            execute { inp -> NodeResult(listOf(inp.string("string", ""))) }
        },

        quirkyNode("StringConstantMultiline") {
            displayName = "String Constant Multiline"
            category = "KJNodes/constants"
            stringInput("string", default = "", multiline = true)
            boolInput("strip_newlines", default = false)
            output("string", "STRING")
            execute { inp ->
                val s = inp.string("string", "")
                NodeResult(listOf(if (inp.bool("strip_newlines", false)) s.replace("\r\n", " ").replace("\n", " ") else s))
            }
        },

        quirkyNode("SimpleCalculatorKJ") {
            displayName = "Simple Calculator (KJ)"
            category = "KJNodes/math"
            floatInput("a", default = 0.0, min = -1e9, max = 1e9, step = 0.01)
            floatInput("b", default = 0.0, min = -1e9, max = 1e9, step = 0.01)
            comboInput("op", listOf("add", "sub", "mul", "div", "mod", "pow", "min", "max"), default = "add")
            output("float", "FLOAT")
            output("int", "INT")
            execute { inp ->
                val a = inp.double("a", 0.0); val b = inp.double("b", 0.0)
                val r = when (inp.string("op", "add")) {
                    "sub" -> a - b
                    "mul" -> a * b
                    "div" -> if (abs(b) > 1e-12) a / b else 0.0
                    "mod" -> if (abs(b) > 1e-12) a % b else 0.0
                    "pow" -> a.pow(b)
                    "min" -> min(a, b)
                    "max" -> max(a, b)
                    else -> a + b
                }
                NodeResult(listOf(r, r.roundToLong()))
            }
        },

        quirkyNode("SomethingToString") {
            displayName = "Something To String"
            category = "KJNodes/text"
            input("input", "*")
            stringInput("prefix", default = "")
            stringInput("suffix", default = "")
            output("STRING", "STRING")
            execute { inp ->
                NodeResult(listOf("${inp.string("prefix")}${inp["input"]?.toString() ?: ""}${inp.string("suffix")}"))
            }
        },

        quirkyNode("JoinStrings") {
            displayName = "Join Strings"
            category = "KJNodes/text"
            stringInput("string1", default = "", multiline = true)
            stringInput("string2", default = "", multiline = true)
            stringInput("delimiter", default = " ")
            output("STRING", "STRING")
            execute { inp ->
                val s1 = inp.string("string1"); val s2 = inp.string("string2"); val d = inp.string("delimiter", " ")
                val out = listOf(s1, s2).filter { it.isNotEmpty() }.joinToString(d)
                NodeResult(listOf(out))
            }
        },

        quirkyNode("JoinStringMulti") {
            displayName = "Join String Multi"
            category = "KJNodes/text"
            stringInput("delimiter", default = ", ")
            for (i in 1..6) stringInput("string_$i", default = "", required = false)
            output("STRING", "STRING")
            execute { inp ->
                val d = inp.string("delimiter", ", ")
                val parts = (1..6).map { inp.string("string_$it", "") }.filter { it.isNotEmpty() }
                NodeResult(listOf(parts.joinToString(d)))
            }
        },

        quirkyNode("LazySwitchKJ") {
            displayName = "Lazy Switch (KJ)"
            category = "KJNodes/misc"
            boolInput("switch", default = false)
            input("on_false", "*", required = false)
            input("on_true", "*", required = false)
            output("*", "*")
            execute { inp ->
                val v = if (inp.bool("switch", false)) inp["on_true"] else inp["on_false"]
                NodeResult(listOf(v))
            }
        },

        quirkyNode("CondPassThrough") {
            displayName = "Cond PassThrough"
            category = "KJNodes/misc"
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            output("positive", "CONDITIONING")
            output("negative", "CONDITIONING")
            execute { inp -> NodeResult(listOf(inp["positive"], inp["negative"])) }
        },

        quirkyNode("ModelPassThrough") {
            displayName = "Model PassThrough"
            category = "KJNodes/misc"
            input("model", "MODEL")
            output("model", "MODEL")
            execute { inp -> NodeResult(listOf(inp["model"])) }
        },

        quirkyNode("VRAM_Debug") {
            displayName = "VRAM Debug"
            category = "KJNodes/misc"
            input("any", "*", required = false)
            boolInput("empty_cache", default = true)
            boolInput("gc_collect", default = true)
            boolInput("unload_all_models", default = false)
            output("any", "*")
            output("freemem_mb", "INT")
            execute { inp ->
                if (inp.bool("unload_all_models", false)) VramCoordinator.offloadAll()
                if (inp.bool("gc_collect", true)) System.gc()
                if (inp.bool("empty_cache", true)) TorchRuntime.emptyCache()
                val freeMb = TorchRuntime.cudaMemoryInfo().freeBytes / (1024L * 1024L)
                NodeResult(listOf(inp["any"], freeMb))
            }
        },

        // ==================== SIGMAS, SAMPLING & LATENTS ====================
        quirkyNode("EmptyLatentImagePresets") {
            displayName = "Empty Latent Image Presets"
            category = "KJNodes/latents"
            comboInput(
                "dimensions",
                listOf(
                    "1024 x 1024 (1:1)", "896 x 1152 (3:4)", "1152 x 896 (4:3)",
                    "832 x 1216 (2:3)", "1216 x 832 (3:2)", "768 x 1344 (9:16)",
                    "1344 x 768 (16:9)", "640 x 1536 (9:21)", "1536 x 640 (21:9)",
                    "512 x 512 (SD1.5)", "768 x 768", "1280 x 720 (HD)", "1920 x 1080 (FHD)",
                ),
                default = "1024 x 1024 (1:1)",
            )
            boolInput("invert", default = false)
            intInput("batch_size", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            output("width", "INT")
            output("height", "INT")
            execute { inp ->
                val dimStr = inp.string("dimensions", "1024 x 1024 (1:1)")
                val nums = Regex("\\d+").findAll(dimStr).map { it.value.toInt() }.toList()
                var w = nums.getOrElse(0) { 1024 }; var h = nums.getOrElse(1) { 1024 }
                if (inp.bool("invert", false)) { val tmp = w; w = h; h = tmp }
                val bs = inp.int("batch_size", 1).coerceAtLeast(1)
                val lat = untrackedScope { Tensor.zeros(bs.toLong(), 4L, max(1, h / 8).toLong(), max(1, w / 8).toLong()) }
                NodeResult(listOf(Latent(lat), w, h))
            }
        },

        quirkyNode("CustomSigmas") {
            displayName = "Custom Sigmas"
            category = "KJNodes/sigmas"
            stringInput("sigmas_string", default = "1.0, 0.75, 0.5, 0.25, 0.0")
            boolInput("interpolate_phi", default = false)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val parsed = inp.string("sigmas_string", "1.0, 0.0")
                    .split(',', ' ', '\n', ';')
                    .mapNotNull { it.trim().toFloatOrNull() }
                    .toFloatArray()
                val arr = if (parsed.isEmpty()) floatArrayOf(1.0f, 0.0f) else parsed
                NodeResult(listOf(SigmasSpec(arr, 1.0f)))
            }
        },

        quirkyNode("FlipSigmasAdjusted") {
            displayName = "Flip Sigmas Adjusted"
            category = "KJNodes/sigmas"
            input("sigmas", "SIGMAS")
            boolInput("divide_by_last_sigma", default = false)
            boolInput("divide_by_first_sigma", default = false)
            intInput("offset_by", default = 1, min = 0, max = 100)
            output("SIGMAS", "SIGMAS")
            output("sigmas_string", "STRING")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val rev = s.sigmas.reversedArray()
                val off = inp.int("offset_by", 1).coerceIn(0, (rev.size - 1).coerceAtLeast(0))
                val out = rev.copyOfRange(off, rev.size)
                NodeResult(listOf(SigmasSpec(out, s.denoise), out.joinToString(", ") { "%.4f".format(it) }))
            }
        },

        quirkyNode("FloatToSigmas") {
            displayName = "Float To Sigmas"
            category = "KJNodes/sigmas"
            stringInput("float_list", default = "1.0, 0.5, 0.0")
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val parsed = inp.string("float_list").split(',', ' ', '\n').mapNotNull { it.trim().toFloatOrNull() }.toFloatArray()
                NodeResult(listOf(SigmasSpec(if (parsed.isEmpty()) floatArrayOf(1f, 0f) else parsed, 1.0f)))
            }
        },

        quirkyNode("SigmasToFloat") {
            displayName = "Sigmas To Float"
            category = "KJNodes/sigmas"
            input("sigmas", "SIGMAS")
            output("STRING", "STRING")
            output("count", "INT")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas").sigmas
                NodeResult(listOf(s.joinToString(", ") { "%.5f".format(it) }, s.size))
            }
        },

        quirkyNode("VisualizeSigmasKJ") {
            displayName = "Visualize Sigmas (KJ)"
            category = "KJNodes/sigmas"
            input("sigmas", "SIGMAS")
            intInput("width", default = 512, min = 128, max = 2048)
            intInput("height", default = 320, min = 128, max = 2048)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val sigmas = inp.require<SigmasSpec>("sigmas").sigmas
                val w = inp.int("width", 512); val h = inp.int("height", 320)
                val bi = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
                val g = bi.createGraphics()
                g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
                g.color = Color(22, 24, 30); g.fillRect(0, 0, w, h)
                val pad = 40; val pw = w - 2 * pad; val ph = h - 2 * pad
                val maxS = (sigmas.maxOrNull() ?: 1f).coerceAtLeast(1e-4f)
                g.color = Color(70, 175, 255); g.stroke = BasicStroke(2.5f)
                for (i in 0 until sigmas.size - 1) {
                    val x1 = pad + (pw * i) / max(1, sigmas.size - 1)
                    val x2 = pad + (pw * (i + 1)) / max(1, sigmas.size - 1)
                    val y1 = pad + ph - ((sigmas[i] / maxS) * ph).roundToInt()
                    val y2 = pad + ph - ((sigmas[i + 1] / maxS) * ph).roundToInt()
                    g.drawLine(x1, y1, x2, y2)
                }
                g.color = Color(220, 224, 232); g.font = Font("SansSerif", Font.BOLD, 13)
                g.drawString("Sigmas (${sigmas.size} pts, max=${"%.3f".format(maxS)})", pad, 24)
                g.dispose()
                NodeResult(listOf(ImageCodec.bufferedImageToTensor(bi)))
            }
        },

        quirkyNode("InjectNoiseToLatent") {
            displayName = "Inject Noise To Latent"
            category = "KJNodes/noise"
            input("latents", "LATENT")
            floatInput("strength", default = 0.1, min = 0.0, max = 10.0, step = 0.01)
            boolInput("normalize", default = false)
            boolInput("average", default = false)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            input("noise", "LATENT", required = false)
            input("mask", "MASK", required = false)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("latents")
                val str = inp.double("strength", 0.1)
                val seed = inp.long("seed", 0L)
                val extNoise = inp.optional<Latent>("noise")?.samples
                val out = untrackedScope {
                    tensorScope {
                        val base = lat.samples.float32()
                        val n = extNoise?.float32() ?: Tensor.randn(base.shape, seed = seed, dtype = DType.FLOAT32, device = base.device)
                        val mixed = if (inp.bool("average", false)) base * (1.0 - str) + n * str else base + n * str
                        mixed.to(dtype = lat.samples.dtype).detachFromScope()
                    }
                }
                NodeResult(listOf(lat.copy(samples = out)))
            }
        },

        quirkyNode("GenerateNoise") {
            displayName = "Generate Noise"
            category = "KJNodes/noise"
            intInput("batch_size", default = 1, min = 1, max = 64)
            intInput("width", default = 1024, min = 64, max = 8192, step = 8)
            intInput("height", default = 1024, min = 64, max = 8192, step = 8)
            intInput("channels", default = 4, min = 1, max = 256)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            floatInput("multiplier", default = 1.0, min = 0.0, max = 100.0, step = 0.01)
            output("LATENT", "LATENT")
            execute { inp ->
                val bs = inp.int("batch_size", 1).toLong()
                val h = max(1, inp.int("height", 1024) / 8).toLong()
                val w = max(1, inp.int("width", 1024) / 8).toLong()
                val c = inp.int("channels", 4).toLong()
                val seed = inp.long("seed", 0L)
                val mult = inp.double("multiplier", 1.0)
                val n = untrackedScope { Tensor.randn(longArrayOf(bs, c, h, w), seed = seed, dtype = DType.FLOAT32) * mult }
                NodeResult(listOf(Latent(n)))
            }
        },

        quirkyNode("ScheduledCFGGuidance") {
            displayName = "Scheduled CFG Guidance"
            category = "KJNodes/sampling"
            input("model", "MODEL")
            floatInput("cfg_start", default = 7.0, min = 0.0, max = 100.0, step = 0.1)
            floatInput("cfg_end", default = 1.5, min = 0.0, max = 100.0, step = 0.1)
            comboInput("curve", listOf("linear", "cosine"), default = "linear")
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val cStart = inp.double("cfg_start", 7.0)
                val cEnd = inp.double("cfg_end", 1.5)
                val cosine = inp.string("curve", "linear") == "cosine"
                val patched = model.withCfgPatch { ctx ->
                    val frac = if (ctx.totalSteps <= 1) 0.0 else ctx.stepIndex.toDouble() / (ctx.totalSteps - 1).toDouble()
                    val t = if (cosine) 0.5 * (1.0 - cos(PI * frac)) else frac
                    val cfg = cStart + (cEnd - cStart) * t
                    ctx.uncondDenoised + (ctx.condDenoised - ctx.uncondDenoised) * cfg
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("GetLatentsFromBatchIndexed") {
            displayName = "Get Latents From Batch Indexed"
            category = "KJNodes/latents"
            input("latents", "LATENT")
            stringInput("indexes", default = "0")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("latents")
                val bs = lat.samples.size(0).toInt()
                val idxs = inp.string("indexes", "0").split(',').mapNotNull { it.trim().toIntOrNull()?.coerceIn(0, bs - 1) }
                    .ifEmpty { listOf(0) }
                val out = untrackedScope {
                    tensorScope {
                        val idxT = Tensor.fromLongArray(idxs.map { it.toLong() }.toLongArray()).to(lat.samples.device)
                        lat.samples.indexSelect(0, idxT).detachFromScope()
                    }
                }
                NodeResult(listOf(lat.copy(samples = out)))
            }
        },

        quirkyNode("ConditioningMultiCombine") {
            displayName = "Conditioning Multi Combine"
            category = "KJNodes/conditioning"
            input("conditioning_1", "CONDITIONING")
            input("conditioning_2", "CONDITIONING", required = false)
            input("conditioning_3", "CONDITIONING", required = false)
            input("conditioning_4", "CONDITIONING", required = false)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val combined = ArrayList<ConditioningEntry>()
                for (i in 1..4) inp.optional<Conditioning>("conditioning_$i")?.let { combined.addAll(it) }
                NodeResult(listOf(combined))
            }
        },

        // ==================== IMAGE & MASK ====================
        quirkyNode("ImageResizeKJv2") {
            displayName = "Image Resize (KJ v2)"
            category = "KJNodes/image"
            input("image", "IMAGE")
            intInput("width", default = 1024, min = 0, max = 16384)
            intInput("height", default = 1024, min = 0, max = 16384)
            comboInput("upscale_method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "bicubic")
            comboInput("keep_proportion", listOf("stretch", "resize", "pad", "crop"), default = "resize")
            intInput("divisible_by", default = 16, min = 1, max = 256)
            output("IMAGE", "IMAGE")
            output("width", "INT")
            output("height", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val reqW = inp.int("width", 1024); val reqH = inp.int("height", 1024)
                val div = inp.int("divisible_by", 16).coerceAtLeast(1)
                val mode = inp.string("keep_proportion", "resize")
                val method = inp.string("upscale_method", "bicubic")
                val (tw, th) = when {
                    reqW > 0 && reqH > 0 && mode == "stretch" -> reqW to reqH
                    reqW > 0 && reqH == 0 -> reqW to (img.height * reqW.toDouble() / img.width).roundToInt()
                    reqH > 0 && reqW == 0 -> (img.width * reqH.toDouble() / img.height).roundToInt() to reqH
                    reqW > 0 && reqH > 0 -> {
                        val sc = min(reqW.toDouble() / img.width, reqH.toDouble() / img.height)
                        (img.width * sc).roundToInt() to (img.height * sc).roundToInt()
                    }
                    else -> img.width to img.height
                }
                val finalW = max(div, (tw / div) * div)
                val finalH = max(div, (th / div) * div)
                val out = untrackedScope {
                    tensorScope {
                        img.tensor.permute(0, 3, 1, 2).contiguous()
                            .interpolate2d(finalH.toLong(), finalW.toLong(), mode = method)
                            .clamp(0.0, 1.0)
                            .permute(0, 2, 3, 1).contiguous()
                            .detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out), finalW, finalH))
            }
        },

        quirkyNode("ImagePadKJ") {
            displayName = "Image Pad (KJ)"
            category = "KJNodes/image"
            input("image", "IMAGE")
            intInput("left", default = 0, min = 0, max = 4096)
            intInput("right", default = 0, min = 0, max = 4096)
            intInput("top", default = 0, min = 0, max = 4096)
            intInput("bottom", default = 0, min = 0, max = 4096)
            comboInput("pad_mode", listOf("constant", "reflect", "replicate"), default = "constant")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val l = inp.int("left", 0).toLong(); val r = inp.int("right", 0).toLong()
                val t = inp.int("top", 0).toLong(); val b = inp.int("bottom", 0).toLong()
                val mode = inp.string("pad_mode", "constant")
                val out = untrackedScope {
                    tensorScope {
                        img.tensor.permute(0, 3, 1, 2).contiguous()
                            .pad(longArrayOf(l, r, t, b), mode = mode, value = 0.0)
                            .permute(0, 2, 3, 1).contiguous()
                            .detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageCropByMask") {
            displayName = "Image Crop By Mask"
            category = "KJNodes/image"
            input("image", "IMAGE")
            input("mask", "MASK")
            intInput("padding", default = 16, min = 0, max = 1024)
            output("IMAGE", "IMAGE")
            output("x", "INT")
            output("y", "INT")
            output("width", "INT")
            output("height", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val mask = inp.require<Tensor>("mask")
                val pad = inp.int("padding", 16)
                val m2d = if (mask.ndim == 3) mask.select(0, 0) else mask
                val mh = m2d.size(0).toInt(); val mw = m2d.size(1).toInt()
                val arr = m2d.float32().cpu().toFloatArray()
                var minX = mw; var minY = mh; var maxX = 0; var maxY = 0
                for (y in 0 until mh) {
                    for (x in 0 until mw) {
                        if (arr[y * mw + x] > 0.1f) {
                            if (x < minX) minX = x; if (x > maxX) maxX = x
                            if (y < minY) minY = y; if (y > maxY) maxY = y
                        }
                    }
                }
                if (minX > maxX || minY > maxY) {
                    return@execute NodeResult(listOf(img, 0, 0, img.width, img.height))
                }
                val x0 = (minX - pad).coerceIn(0, img.width - 1)
                val y0 = (minY - pad).coerceIn(0, img.height - 1)
                val x1 = (maxX + 1 + pad).coerceIn(x0 + 1, img.width)
                val y1 = (maxY + 1 + pad).coerceIn(y0 + 1, img.height)
                val crop = untrackedScope { img.tensor.slice(1, y0.toLong(), y1.toLong()).slice(2, x0.toLong(), x1.toLong()).contiguous() }
                NodeResult(listOf(ImageBatch(crop), x0, y0, x1 - x0, y1 - y0))
            }
        },

        quirkyNode("ColorMatch") {
            displayName = "Color Match (KJ)"
            category = "KJNodes/image"
            input("image_ref", "IMAGE")
            input("image_target", "IMAGE")
            comboInput("method", listOf("mkl", "hm", "reinhard", "mvgd"), default = "reinhard")
            floatInput("strength", default = 1.0, min = 0.0, max = 10.0, step = 0.05)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val ref = inp.require<ImageBatch>("image_ref")
                val tgt = inp.require<ImageBatch>("image_target")
                val strength = inp.double("strength", 1.0)
                // Per-channel mean/std Reinhard transfer (matches color statistics cleanly across batches)
                val out = untrackedScope {
                    tensorScope {
                        val r = ref.tensor.float32()
                        val t = tgt.tensor.float32()
                        val rMean = r.mean(longArrayOf(1, 2), keepDim = true)
                        val rStd = ((r - rMean).pow(2.0).mean(longArrayOf(1, 2), keepDim = true) + 1e-6).sqrt()
                        val tMean = t.mean(longArrayOf(1, 2), keepDim = true)
                        val tStd = ((t - tMean).pow(2.0).mean(longArrayOf(1, 2), keepDim = true) + 1e-6).sqrt()
                        val matched = (t - tMean) * (rStd / tStd) + rMean
                        (t * (1.0 - strength) + matched * strength).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("GrowMaskWithBlur") {
            displayName = "Grow Mask With Blur"
            category = "KJNodes/masking"
            input("mask", "MASK")
            intInput("expand", default = 0, min = -256, max = 256)
            floatInput("blur_radius", default = 0.0, min = 0.0, max = 128.0, step = 0.5)
            boolInput("invert", default = false)
            output("MASK", "MASK")
            output("MASK_INVERTED", "MASK")
            execute { inp ->
                val mask = inp.require<Tensor>("mask")
                val expand = inp.int("expand", 0)
                val blur = inp.double("blur_radius", 0.0)
                val invert = inp.bool("invert", false)
                val (mOut, mInv) = untrackedScope {
                    tensorScope {
                        var m = if (mask.ndim == 2) mask.unsqueeze(0).unsqueeze(0) else if (mask.ndim == 3) mask.unsqueeze(1) else mask
                        m = m.float32().clamp(0.0, 1.0)
                        if (expand != 0) {
                            val r = abs(expand).coerceAtMost(32); val k = 2 * r + 1
                            m = if (expand > 0) m.maxPool2d(k, stride = 1, padding = r) else -((-m).maxPool2d(k, stride = 1, padding = r))
                        }
                        if (blur > 0.1) {
                            val k = (blur.roundToInt() * 2 + 1).coerceIn(3, 63)
                            val half = (k - 1) * 0.5
                            val k1d = FloatArray(k) { i -> exp(-0.5 * ((i - half) / (blur / 2.0).coerceAtLeast(0.5)).pow(2)).toFloat() }
                            val s = k1d.sum()
                            val k2d = FloatArray(k * k)
                            for (y in 0 until k) for (x in 0 until k) k2d[y * k + x] = (k1d[y] / s) * (k1d[x] / s)
                            val kern = Tensor.fromFloatArray(k2d, 1L, 1L, k.toLong(), k.toLong()).to(m.device)
                            val pad = (k / 2).toLong()
                            m = m.pad(longArrayOf(pad, pad, pad, pad), mode = "reflect").conv2d(kern)
                        }
                        if (invert) m = -(m - 1.0)
                        val clamped = m.clamp(0.0, 1.0).squeeze(1)
                        val inv = (-(clamped - 1.0)).clamp(0.0, 1.0)
                        clamped.detachFromScope() to inv.detachFromScope()
                    }
                }
                NodeResult(listOf(mOut, mInv))
            }
        },

        quirkyNode("MaskBatchMulti") {
            displayName = "Mask Batch Multi"
            category = "KJNodes/masking"
            input("mask_1", "MASK")
            input("mask_2", "MASK", required = false)
            input("mask_3", "MASK", required = false)
            input("mask_4", "MASK", required = false)
            output("MASK", "MASK")
            execute { inp ->
                val masks = (1..4).mapNotNull { inp.optional<Tensor>("mask_$it") }
                    .map { if (it.ndim == 2) it.unsqueeze(0) else it }
                val cat = untrackedScope { Tensor.cat(masks, dim = 0) }
                NodeResult(listOf(cat))
            }
        },

        quirkyNode("GetImageSizeAndCount") {
            displayName = "Get Image Size And Count"
            category = "KJNodes/image"
            input("image", "IMAGE")
            output("image", "IMAGE")
            output("width", "INT")
            output("height", "INT")
            output("count", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                NodeResult(listOf(img, img.width, img.height, img.batchSize))
            }
        },

        quirkyNode("ImageBatchRepeatInterleaving") {
            displayName = "Image Batch Repeat Interleaving"
            category = "KJNodes/image"
            input("images", "IMAGE")
            intInput("repeats", default = 2, min = 1, max = 128)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("images")
                val r = inp.int("repeats", 2).coerceAtLeast(1).toLong()
                val out = untrackedScope { img.tensor.repeatInterleave(r, dim = 0) }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageConcanate") {
            displayName = "Image Concatenate (KJ)"
            category = "KJNodes/image"
            input("image1", "IMAGE")
            input("image2", "IMAGE")
            comboInput("direction", listOf("right", "down", "left", "up"), default = "right")
            boolInput("match_image_size", default = true)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val i1 = inp.require<ImageBatch>("image1")
                val i2 = inp.require<ImageBatch>("image2")
                val dir = inp.string("direction", "right")
                val out = untrackedScope {
                    tensorScope {
                        val t1 = i1.tensor.float32()
                        var t2 = i2.tensor.float32()
                        if (inp.bool("match_image_size", true)) {
                            val th = if (dir == "right" || dir == "left") t1.size(1) else t2.size(1)
                            val tw = if (dir == "up" || dir == "down") t1.size(2) else t2.size(2)
                            if (t2.size(1) != th || t2.size(2) != tw) {
                                t2 = t2.permute(0, 3, 1, 2).contiguous().interpolate2d(th, tw, mode = "bilinear").permute(0, 2, 3, 1).contiguous()
                            }
                        }
                        when (dir) {
                            "left" -> Tensor.cat(listOf(t2, t1), dim = 2)
                            "down" -> Tensor.cat(listOf(t1, t2), dim = 1)
                            "up" -> Tensor.cat(listOf(t2, t1), dim = 1)
                            else -> Tensor.cat(listOf(t1, t2), dim = 2)
                        }.detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageGridComposite2x2") {
            displayName = "Image Grid Composite 2x2"
            category = "KJNodes/image"
            input("image1", "IMAGE")
            input("image2", "IMAGE")
            input("image3", "IMAGE")
            input("image4", "IMAGE")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val imgs = (1..4).map { inp.require<ImageBatch>("image$it").tensor }
                val th = imgs[0].size(1); val tw = imgs[0].size(2)
                val out = untrackedScope {
                    tensorScope {
                        val norm = imgs.map { t ->
                            if (t.size(1) == th && t.size(2) == tw) t
                            else t.permute(0, 3, 1, 2).contiguous().interpolate2d(th, tw, mode = "bilinear").permute(0, 2, 3, 1).contiguous()
                        }
                        val top = Tensor.cat(listOf(norm[0], norm[1]), dim = 2)
                        val bot = Tensor.cat(listOf(norm[2], norm[3]), dim = 2)
                        Tensor.cat(listOf(top, bot), dim = 1).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageNormalize_Neg1_To_1") {
            displayName = "Image Normalize -1 To 1"
            category = "KJNodes/image"
            input("images", "IMAGE")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("images")
                val out = untrackedScope { img.tensor.float32() * 2.0 - 1.0 }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ResizeMask") {
            displayName = "Resize Mask (KJ)"
            category = "KJNodes/masking"
            input("mask", "MASK")
            intInput("width", default = 512, min = 0, max = 16384, step = 1)
            intInput("height", default = 512, min = 0, max = 16384, step = 1)
            boolInput("keep_proportions", default = false)
            comboInput("upscale_method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "bilinear")
            comboInput("crop", listOf("disabled", "center"), default = "disabled")
            output("mask", "MASK")
            output("width", "INT")
            output("height", "INT")
            execute { inp ->
                val raw = inp.require<Tensor>("mask")
                val m = if (raw.ndim == 2) raw.unsqueeze(0) else raw
                val srcH = m.size(1).toInt()
                val srcW = m.size(2).toInt()
                var tw = inp.int("width", 512).let { if (it <= 0) srcW else it }
                var th = inp.int("height", 512).let { if (it <= 0) srcH else it }
                if (inp.bool("keep_proportions", false) && srcW > 0 && srcH > 0) {
                    val scale = min(tw.toDouble() / srcW, th.toDouble() / srcH)
                    tw = max(1, (srcW * scale).roundToInt())
                    th = max(1, (srcH * scale).roundToInt())
                }
                val mode = inp.string("upscale_method", "bilinear")
                val resized = untrackedScope {
                    tensorScope {
                        m.float32().unsqueeze(1).interpolate2d(th.toLong(), tw.toLong(), mode = mode)
                            .clamp(0.0, 1.0).squeeze(1).detachFromScope()
                    }
                }
                NodeResult(listOf(resized, tw, th))
            }
        },
    )
}
