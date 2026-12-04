package ai.quirkyui.plugins.was

import ai.quirkyui.core.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlin.math.*
import kotlin.random.Random

/**
 * Kotlin port of `was-node-suite-comfyui` core image, filter, blend, text, number, and latent nodes.
 */
class WasNodeSuitePlugin : QuirkyPlugin {
    override val name: String = "WAS-Node-Suite"

    override fun createNodes(): List<NodeDefinition> = listOf(
        // ==================== IMAGE FILTERS & BLENDS ====================
        quirkyNode("Image Levels Adjustment") {
            displayName = "Image Levels Adjustment"
            category = "WAS Suite/Image/Adjustment"
            input("image", "IMAGE")
            floatInput("black_level", default = 0.0, min = 0.0, max = 255.0, step = 1.0)
            floatInput("mid_level", default = 127.5, min = 0.0, max = 255.0, step = 0.5)
            floatInput("white_level", default = 255.0, min = 0.0, max = 255.0, step = 1.0)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val b = inp.double("black_level", 0.0) / 255.0
                val m = inp.double("mid_level", 127.5) / 255.0
                val w = inp.double("white_level", 255.0) / 255.0
                val span = (w - b).coerceAtLeast(1e-4)
                val gamma = (ln(0.5) / ln(((m - b) / span).coerceIn(0.01, 0.99))).coerceIn(0.1, 10.0)
                val out = untrackedScope {
                    tensorScope {
                        ((img.tensor.float32() - b) / span).clamp(0.0, 1.0).pow(gamma).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Blending Mode") {
            displayName = "Image Blending Mode"
            category = "WAS Suite/Image/Process"
            input("image_a", "IMAGE")
            input("image_b", "IMAGE")
            comboInput("mode", listOf("add", "color_burn", "darken", "difference", "exclusion", "lighten", "multiply", "overlay", "screen", "soft_light", "subtract"), default = "overlay")
            floatInput("blend_percentage", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val ia = inp.require<ImageBatch>("image_a")
                val ib = inp.require<ImageBatch>("image_b")
                val mode = inp.string("mode", "overlay")
                val pct = inp.double("blend_percentage", 0.5)
                val out = untrackedScope {
                    tensorScope {
                        val a = ia.tensor.float32()
                        var b = ib.tensor.float32()
                        if (b.size(1) != a.size(1) || b.size(2) != a.size(2)) {
                            b = b.permute(0, 3, 1, 2).contiguous().interpolate2d(a.size(1), a.size(2), mode = "bilinear").permute(0, 2, 3, 1).contiguous()
                        }
                        val one = Tensor.ones(*a.shape, dtype = DType.FLOAT32, device = a.device)
                        val blended = when (mode) {
                            "add" -> (a + b).clamp(0.0, 1.0)
                            "subtract" -> (a - b).clamp(0.0, 1.0)
                            "multiply" -> a * b
                            "screen" -> one - (one - a) * (one - b)
                            "difference" -> (a - b).abs()
                            "exclusion" -> a + b - a * b * 2.0
                            "darken" -> Tensor.where((a - b).clamp(max = 0.0), a, b)
                            "lighten" -> Tensor.where((a - b).clamp(min = 0.0), a, b)
                            "soft_light" -> (one - b * 2.0) * a * a + b * a * 2.0
                            "color_burn" -> one - ((one - a) / (b + 1e-6)).clamp(0.0, 1.0)
                            else -> { // overlay
                                val low = a * b * 2.0
                                val high = one - (one - a) * (one - b) * 2.0
                                (low + high) * 0.5
                            }
                        }
                        (a * (1.0 - pct) + blended * pct).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Blend by Mask") {
            displayName = "Image Blend by Mask"
            category = "WAS Suite/Image/Process"
            input("image_a", "IMAGE")
            input("image_b", "IMAGE")
            input("mask", "MASK")
            floatInput("blend_percentage", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val ia = inp.require<ImageBatch>("image_a")
                val ib = inp.require<ImageBatch>("image_b")
                val mask = inp.require<Tensor>("mask")
                val pct = inp.double("blend_percentage", 1.0)
                val out = untrackedScope {
                    tensorScope {
                        val a = ia.tensor.float32()
                        var b = ib.tensor.float32()
                        if (b.size(1) != a.size(1) || b.size(2) != a.size(2)) {
                            b = b.permute(0, 3, 1, 2).contiguous().interpolate2d(a.size(1), a.size(2), mode = "bilinear").permute(0, 2, 3, 1).contiguous()
                        }
                        var m = (if (mask.ndim == 2) mask.unsqueeze(0) else mask).float32().unsqueeze(1)
                        if (m.size(2) != a.size(1) || m.size(3) != a.size(2)) {
                            m = m.interpolate2d(a.size(1), a.size(2), mode = "bilinear")
                        }
                        val mHwc = (m.permute(0, 2, 3, 1).contiguous() * pct).clamp(0.0, 1.0)
                        (a * (-(mHwc - 1.0)) + b * mHwc).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Blur") {
            displayName = "Image Blur (WAS)"
            category = "WAS Suite/Image/Filter"
            input("image", "IMAGE")
            floatInput("radius", default = 2.0, min = 0.0, max = 64.0, step = 0.5)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val r = inp.double("radius", 2.0)
                if (r <= 0.05) return@execute NodeResult(listOf(img))
                val out = untrackedScope { tensorScope { gaussianBlurHwc(img.tensor.float32(), r).clamp(0.0, 1.0).detachFromScope() } }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Sharpen") {
            displayName = "Image Sharpen (WAS)"
            category = "WAS Suite/Image/Filter"
            input("image", "IMAGE")
            floatInput("radius", default = 1.5, min = 0.1, max = 32.0, step = 0.1)
            floatInput("alpha", default = 1.0, min = 0.0, max = 10.0, step = 0.05)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val r = inp.double("radius", 1.5)
                val alpha = inp.double("alpha", 1.0)
                val out = untrackedScope {
                    tensorScope {
                        val x = img.tensor.float32()
                        val blur = gaussianBlurHwc(x, r)
                        (x + (x - blur) * alpha).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image High Pass Filter") {
            displayName = "Image High Pass Filter"
            category = "WAS Suite/Image/Filter"
            input("image", "IMAGE")
            floatInput("radius", default = 5.0, min = 0.5, max = 64.0, step = 0.5)
            floatInput("strength", default = 1.0, min = 0.0, max = 5.0, step = 0.05)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val out = untrackedScope {
                    tensorScope {
                        val x = img.tensor.float32()
                        val blur = gaussianBlurHwc(x, inp.double("radius", 5.0))
                        ((x - blur) * inp.double("strength", 1.0) + 0.5).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Film Grain") {
            displayName = "Image Film Grain"
            category = "WAS Suite/Image/Filter"
            input("image", "IMAGE")
            floatInput("density", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            floatInput("intensity", default = 0.1, min = 0.0, max = 1.0, step = 0.01)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val intensity = inp.double("intensity", 0.1) * inp.double("density", 0.5)
                val seed = inp.long("seed", 0L)
                val out = untrackedScope {
                    tensorScope {
                        val x = img.tensor.float32()
                        val n = Tensor.randn(longArrayOf(x.size(0), x.size(1), x.size(2), 1L), seed = seed, dtype = DType.FLOAT32, device = x.device)
                        (x + n * intensity).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Chromatic Aberration") {
            displayName = "Image Chromatic Aberration"
            category = "WAS Suite/Image/Filter"
            input("image", "IMAGE")
            intInput("red_shift", default = 2, min = -64, max = 64)
            intInput("blue_shift", default = -2, min = -64, max = 64)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val rs = inp.int("red_shift", 2); val bs = inp.int("blue_shift", -2)
                val h = img.height; val w = img.width; val b = img.batchSize; val c = img.channels
                val src = img.tensor.float32().cpu().contiguous().toFloatArray()
                val dst = src.copyOf()
                if (c >= 3) {
                    for (bi in 0 until b) {
                        val base = bi * h * w * c
                        for (y in 0 until h) {
                            val row = base + y * w * c
                            for (x in 0 until w) {
                                val rx = (x + rs).coerceIn(0, w - 1)
                                val bx = (x + bs).coerceIn(0, w - 1)
                                dst[row + x * c] = src[row + rx * c]
                                dst[row + x * c + 2] = src[row + bx * c + 2]
                            }
                        }
                    }
                }
                val out = untrackedScope { Tensor.fromFloatArray(dst, b.toLong(), h.toLong(), w.toLong(), c.toLong()) }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Vignette Filter") {
            displayName = "Image Vignette Filter"
            category = "WAS Suite/Image/Filter"
            input("image", "IMAGE")
            floatInput("vignette", default = 0.5, min = 0.0, max = 2.0, step = 0.05)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val vig = inp.double("vignette", 0.5)
                val h = img.height; val w = img.width
                val mask = FloatArray(h * w)
                val cy = (h - 1) * 0.5; val cx = (w - 1) * 0.5
                val maxR = sqrt(cx * cx + cy * cy).coerceAtLeast(1.0)
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        val d = sqrt((x - cx).pow(2) + (y - cy).pow(2)) / maxR
                        mask[y * w + x] = (1.0 - vig * d * d).coerceIn(0.0, 1.0).toFloat()
                    }
                }
                val out = untrackedScope {
                    tensorScope {
                        val mT = Tensor.fromFloatArray(mask, 1L, h.toLong(), w.toLong(), 1L).to(img.tensor.device)
                        (img.tensor.float32() * mT).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Image Flip") {
            displayName = "Image Flip (WAS)"
            category = "WAS Suite/Image/Transform"
            input("image", "IMAGE")
            comboInput("mode", listOf("horizontal", "vertical"), default = "horizontal")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val horiz = inp.string("mode", "horizontal") == "horizontal"
                val b = img.batchSize; val h = img.height; val w = img.width; val c = img.channels
                val src = img.tensor.float32().cpu().contiguous().toFloatArray()
                val dst = FloatArray(src.size)
                for (bi in 0 until b) {
                    val base = bi * h * w * c
                    for (y in 0 until h) {
                        val sy = if (horiz) y else (h - 1 - y)
                        for (x in 0 until w) {
                            val sx = if (horiz) (w - 1 - x) else x
                            val d = base + (y * w + x) * c
                            val s = base + (sy * w + sx) * c
                            for (ci in 0 until c) dst[d + ci] = src[s + ci]
                        }
                    }
                }
                NodeResult(listOf(ImageBatch(untrackedScope { Tensor.fromFloatArray(dst, b.toLong(), h.toLong(), w.toLong(), c.toLong()) })))
            }
        },

        quirkyNode("Image Rotate") {
            displayName = "Image Rotate (WAS)"
            category = "WAS Suite/Image/Transform"
            input("image", "IMAGE")
            comboInput("rotation", listOf("90", "180", "270"), default = "90")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val deg = inp.string("rotation", "90").toIntOrNull() ?: 90
                val b = img.batchSize; val h = img.height; val w = img.width; val c = img.channels
                val src = img.tensor.float32().cpu().contiguous().toFloatArray()
                val (oh, ow) = if (deg == 180) h to w else w to h
                val dst = FloatArray(b * oh * ow * c)
                for (bi in 0 until b) {
                    val sBase = bi * h * w * c; val dBase = bi * oh * ow * c
                    for (y in 0 until h) {
                        for (x in 0 until w) {
                            val (dy, dx) = when (deg) {
                                90 -> x to (h - 1 - y)
                                180 -> (h - 1 - y) to (w - 1 - x)
                                else -> (w - 1 - x) to y
                            }
                            val s = sBase + (y * w + x) * c; val d = dBase + (dy * ow + dx) * c
                            for (ci in 0 until c) dst[d + ci] = src[s + ci]
                        }
                    }
                }
                NodeResult(listOf(ImageBatch(untrackedScope { Tensor.fromFloatArray(dst, b.toLong(), oh.toLong(), ow.toLong(), c.toLong()) })))
            }
        },

        quirkyNode("Image Threshold") {
            displayName = "Image Threshold (WAS)"
            category = "WAS Suite/Image/Process"
            input("image", "IMAGE")
            floatInput("threshold", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val th = inp.float("threshold", 0.5f)
                val arr = img.tensor.float32().cpu().contiguous().toFloatArray()
                for (i in arr.indices) arr[i] = if (arr[i] >= th) 1.0f else 0.0f
                NodeResult(listOf(ImageBatch(untrackedScope { Tensor.fromFloatArray(arr, *img.tensor.shape) })))
            }
        },

        quirkyNode("Image Crop Location") {
            displayName = "Image Crop Location (WAS)"
            category = "WAS Suite/Image/Transform"
            input("image", "IMAGE")
            intInput("top", default = 0, min = 0, max = 16384)
            intInput("left", default = 0, min = 0, max = 16384)
            intInput("right", default = 512, min = 1, max = 16384)
            intInput("bottom", default = 512, min = 1, max = 16384)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val y0 = inp.int("top", 0).coerceIn(0, img.height - 1).toLong()
                val x0 = inp.int("left", 0).coerceIn(0, img.width - 1).toLong()
                val x1 = inp.int("right", img.width).coerceIn(x0.toInt() + 1, img.width).toLong()
                val y1 = inp.int("bottom", img.height).coerceIn(y0.toInt() + 1, img.height).toLong()
                val crop = untrackedScope { img.tensor.slice(1, y0, y1).slice(2, x0, x1).contiguous() }
                NodeResult(listOf(ImageBatch(crop)))
            }
        },

        // ==================== TEXT, WILDCARDS, NUMBERS & LATENT ====================
        quirkyNode("Text Concatenate") {
            displayName = "Text Concatenate (WAS)"
            category = "WAS Suite/Text"
            stringInput("delimiter", default = ", ")
            boolInput("clean_whitespace", default = true)
            stringInput("text_a", default = "", multiline = true, required = false)
            stringInput("text_b", default = "", multiline = true, required = false)
            stringInput("text_c", default = "", multiline = true, required = false)
            stringInput("text_d", default = "", multiline = true, required = false)
            output("STRING", "STRING")
            execute { inp ->
                val d = inp.string("delimiter", ", ")
                val clean = inp.bool("clean_whitespace", true)
                val parts = listOf("text_a", "text_b", "text_c", "text_d")
                    .map { inp.string(it, "").let { s -> if (clean) s.trim() else s } }
                    .filter { it.isNotEmpty() }
                NodeResult(listOf(parts.joinToString(d)))
            }
        },

        quirkyNode("Text Multiline") {
            displayName = "Text Multiline (WAS)"
            category = "WAS Suite/Text"
            stringInput("text", default = "", multiline = true)
            output("STRING", "STRING")
            execute { inp -> NodeResult(listOf(inp.string("text", ""))) }
        },

        quirkyNode("Text Find and Replace") {
            displayName = "Text Find and Replace (WAS)"
            category = "WAS Suite/Text"
            stringInput("text", default = "", multiline = true)
            stringInput("find", default = "")
            stringInput("replace", default = "")
            output("STRING", "STRING")
            execute { inp ->
                val t = inp.string("text"); val f = inp.string("find"); val r = inp.string("replace")
                NodeResult(listOf(if (f.isEmpty()) t else t.replace(f, r)))
            }
        },

        quirkyNode("Text Random Line") {
            displayName = "Text Random Line (WAS)"
            category = "WAS Suite/Text"
            stringInput("text", default = "", multiline = true)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("STRING", "STRING")
            execute { inp ->
                val lines = inp.string("text").lines().map { it.trim() }.filter { it.isNotEmpty() }
                if (lines.isEmpty()) return@execute NodeResult(listOf(""))
                val idx = Random(inp.long("seed", 0L)).nextInt(lines.size)
                NodeResult(listOf(lines[idx]))
            }
        },

        quirkyNode("Text Wildcard") {
            displayName = "Text Wildcard / Dynamic Prompt (WAS)"
            category = "WAS Suite/Text"
            stringInput("text", default = "{red|blue|green} cat", multiline = true)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("STRING", "STRING")
            execute { inp ->
                val rng = Random(inp.long("seed", 0L))
                var cur = inp.string("text", "")
                val choiceRegex = Regex("""\{([^{}]+)\}""")
                var safety = 0
                while (choiceRegex.containsMatchIn(cur) && safety++ < 32) {
                    cur = choiceRegex.replace(cur) { m ->
                        val opts = m.groupValues[1].split('|')
                        opts[rng.nextInt(opts.size)]
                    }
                }
                NodeResult(listOf(cur))
            }
        },

        quirkyNode("Number Operation") {
            displayName = "Number Operation (WAS)"
            category = "WAS Suite/Number"
            floatInput("number_a", default = 0.0, min = -1e9, max = 1e9, step = 0.01)
            floatInput("number_b", default = 0.0, min = -1e9, max = 1e9, step = 0.01)
            comboInput("operation", listOf("addition", "subtraction", "multiplication", "division", "modulo", "power"), default = "addition")
            output("NUMBER", "FLOAT")
            output("FLOAT", "FLOAT")
            output("INT", "INT")
            execute { inp ->
                val a = inp.double("number_a", 0.0); val b = inp.double("number_b", 0.0)
                val r = when (inp.string("operation", "addition")) {
                    "subtraction" -> a - b
                    "multiplication" -> a * b
                    "division" -> if (abs(b) > 1e-12) a / b else 0.0
                    "modulo" -> if (abs(b) > 1e-12) a % b else 0.0
                    "power" -> a.pow(b)
                    else -> a + b
                }
                NodeResult(listOf(r, r, r.roundToLong()))
            }
        },

        quirkyNode("Constant Number") {
            displayName = "Constant Number (WAS)"
            category = "WAS Suite/Number"
            comboInput("number_type", listOf("integer", "float"), default = "float")
            floatInput("number", default = 1.0, min = -1e9, max = 1e9, step = 0.01)
            output("NUMBER", "FLOAT")
            output("FLOAT", "FLOAT")
            output("INT", "INT")
            execute { inp ->
                val v = inp.double("number", 1.0)
                NodeResult(listOf(v, v, v.roundToLong()))
            }
        },

        quirkyNode("Seed") {
            displayName = "Seed (WAS)"
            category = "WAS Suite/Number"
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("SEED", "INT")
            execute { inp -> NodeResult(listOf(inp.long("seed", 0L))) }
        },

        quirkyNode("Latent Noise Injection") {
            displayName = "Latent Noise Injection (WAS)"
            category = "WAS Suite/Latent"
            input("samples", "LATENT")
            intInput("noise_seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            floatInput("noise_strength", default = 0.2, min = 0.0, max = 10.0, step = 0.01)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val str = inp.double("noise_strength", 0.2)
                val seed = inp.long("noise_seed", 0L)
                val out = untrackedScope {
                    tensorScope {
                        val n = Tensor.randn(lat.samples.shape, seed = seed, dtype = DType.FLOAT32, device = lat.samples.device)
                        (lat.samples.float32() + n * str).to(dtype = lat.samples.dtype).detachFromScope()
                    }
                }
                NodeResult(listOf(lat.copy(samples = out)))
            }
        },

        quirkyNode("Latent Upscale by Factor") {
            displayName = "Latent Upscale by Factor (WAS)"
            category = "WAS Suite/Latent"
            input("samples", "LATENT")
            comboInput("mode", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "bicubic")
            floatInput("factor", default = 1.5, min = 0.1, max = 8.0, step = 0.05)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val f = inp.double("factor", 1.5)
                val mode = inp.string("mode", "bicubic")
                val s = lat.samples
                val oh = max(1L, (s.size(-2) * f).roundToLong())
                val ow = max(1L, (s.size(-1) * f).roundToLong())
                val out = untrackedScope {
                    if (s.ndim == 5) s.select(2, 0).interpolate2d(oh, ow, mode = mode).unsqueeze(2)
                    else s.interpolate2d(oh, ow, mode = mode)
                }
                NodeResult(listOf(lat.copy(samples = out)))
            }
        },
    )

    companion object {
        private fun gaussianBlurHwc(x: Tensor, radius: Double): Tensor {
            val k = (radius.roundToInt() * 2 + 1).coerceIn(3, 63)
            val half = (k - 1) * 0.5
            val sigma = (radius / 2.0).coerceAtLeast(0.5)
            val k1d = FloatArray(k) { i -> exp(-0.5 * ((i - half) / sigma).pow(2)).toFloat() }
            val sum = k1d.sum()
            val k2d = FloatArray(k * k)
            for (y in 0 until k) for (xx in 0 until k) k2d[y * k + xx] = (k1d[y] / sum) * (k1d[xx] / sum)
            val nchw = x.permute(0, 3, 1, 2).contiguous()
            val c = nchw.size(1)
            val kern = Tensor.fromFloatArray(k2d, 1L, 1L, k.toLong(), k.toLong()).to(nchw.device).repeat(c, 1L, 1L, 1L)
            val pad = (k / 2).toLong()
            return nchw.pad(longArrayOf(pad, pad, pad, pad), mode = "reflect")
                .conv2d(kern, groups = c.toInt())
                .permute(0, 2, 3, 1).contiguous()
        }
    }
}
