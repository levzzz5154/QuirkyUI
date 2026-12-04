package ai.quirkyui.plugins.samplingutils

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlinx.serialization.json.*
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Kotlin port of silveroxides' `ComfyUI_SamplingUtils`:
 * - `SamplingParameters`, `GetJsonKeyValue`, `Image_Color_Noise`, `SystemMessagePresets`,
 * - `TextEncodeFlux2SystemPrompt`, `TextEncodeKleinSystemPrompt`, `TextEncodeZITSystemPrompt`,
 *   `TextEncodeSystemPrompt`,
 * - `ModifyMask`, `ImageBlendByMask`, `FrakturPadNode`, `UnFrakturPadNode`, `SU_LoadImagePath`
 */
class SamplingUtilsPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI_SamplingUtils"

    companion object {
        const val SYS_DEFAULT = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation."
        const val SYS_UPSAMPLE_T2I = "You are an expert prompt engineer for FLUX.2 by Black Forest Labs. Rewrite user prompts to be more descriptive while strictly preserving their core subject and intent."
        const val SYS_UPSAMPLE_I2I = "You are FLUX.2 by Black Forest Labs, an image-editing expert. You convert editing requests into one concise instruction."
        const val SYS_KLEIN = "You are an assistant designed to generate superior images with the highest degree of image-text alignment based on textual prompts."
        const val SYS_ZIT = "You are an assistant designed to generate high-quality images based on user prompts."

        val PRESET_MAP = linkedMapOf(
            "Default" to SYS_DEFAULT,
            "FLUX.2 Upsampling T2I" to SYS_UPSAMPLE_T2I,
            "FLUX.2 Upsampling I2I" to SYS_UPSAMPLE_I2I,
            "Klein" to SYS_KLEIN,
            "Z-Image Turbo" to SYS_ZIT,
        )
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("SamplingParameters") {
            displayName = "Sampling Parameters"
            category = "SamplingUtils"
            intInput("width", default = 1024, min = 64, max = 8192, step = 8)
            intInput("height", default = 1024, min = 64, max = 8192, step = 8)
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("cfg", default = 4.0, min = 0.0, max = 100.0, step = 0.1)
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            comboInput("sampler_name", default = "euler") { SamplerRegistry.allNames() }
            comboInput("scheduler", default = "simple") { SchedulerRegistry.allNames() }
            output("width", "INT")
            output("height", "INT")
            output("steps", "INT")
            output("cfg", "FLOAT")
            output("denoise", "FLOAT")
            output("seed", "INT")
            output("sampler_name", "STRING")
            output("scheduler", "STRING")
            output("json", "STRING")
            execute { inp ->
                val w = inp.int("width", 1024)
                val h = inp.int("height", 1024)
                val steps = inp.int("steps", 20)
                val cfg = inp.double("cfg", 4.0)
                val den = inp.double("denoise", 1.0)
                val seed = inp.long("seed", 0L)
                val samp = inp.string("sampler_name", "euler")
                val sched = inp.string("scheduler", "simple")
                val js = buildJsonObject {
                    put("width", w); put("height", h); put("steps", steps)
                    put("cfg", cfg); put("denoise", den); put("seed", seed)
                    put("sampler_name", samp); put("scheduler", sched)
                }.toString()
                NodeResult(listOf(w, h, steps, cfg, den, seed, samp, sched, js))
            }
        },

        quirkyNode("GetJsonKeyValue") {
            displayName = "Get JSON Key Value"
            category = "SamplingUtils"
            stringInput("json_string", default = "{}", multiline = true)
            stringInput("key", default = "")
            stringInput("default_value", default = "")
            output("value", "STRING")
            output("int_value", "INT")
            output("float_value", "FLOAT")
            execute { inp ->
                val raw = inp.string("json_string", "{}")
                val key = inp.string("key", "")
                val def = inp.string("default_value", "")
                val str = runCatching {
                    var cur: JsonElement? = Json.parseToJsonElement(raw)
                    for (part in key.split('.').filter { it.isNotEmpty() }) {
                        cur = when (cur) {
                            is JsonObject -> cur[part]
                            is JsonArray -> part.toIntOrNull()?.let { cur.getOrNull(it) }
                            else -> null
                        }
                    }
                    when (cur) {
                        is JsonPrimitive -> cur.content
                        null -> def
                        else -> cur.toString()
                    }
                }.getOrDefault(def)
                NodeResult(listOf(str, str.toLongOrNull() ?: 0L, str.toDoubleOrNull() ?: 0.0))
            }
        },

        quirkyNode("Image_Color_Noise") {
            displayName = "Image Color Noise"
            category = "SamplingUtils/image"
            intInput("width", default = 1024, min = 16, max = 8192, step = 8)
            intInput("height", default = 1024, min = 16, max = 8192, step = 8)
            intInput("batch_size", default = 1, min = 1, max = 64)
            floatInput("r", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            floatInput("g", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            floatInput("b", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            floatInput("noise_strength", default = 0.25, min = 0.0, max = 1.0, step = 0.01)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val w = inp.int("width", 1024).toLong()
                val h = inp.int("height", 1024).toLong()
                val bs = inp.int("batch_size", 1).toLong()
                val r = inp.float("r", 0.5f); val g = inp.float("g", 0.5f); val b = inp.float("b", 0.5f)
                val ns = inp.double("noise_strength", 0.25)
                val seed = inp.long("seed", 0L)
                val img = untrackedScope {
                    tensorScope {
                        val base = Tensor.fromFloatArray(floatArrayOf(r, g, b), 1L, 1L, 1L, 3L).expand(bs, h, w, 3L)
                        val noise = Tensor.randn(longArrayOf(bs, h, w, 3L), seed = seed, dtype = DType.FLOAT32, device = Device.CPU)
                        (base + noise * ns).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(img)))
            }
        },

        quirkyNode("SystemMessagePresets") {
            displayName = "System Message Presets"
            category = "SamplingUtils/conditioning"
            comboInput("preset", PRESET_MAP.keys.toList(), default = "Default")
            output("system_prompt", "STRING")
            execute { inp ->
                val key = inp.string("preset", "Default")
                NodeResult(listOf(PRESET_MAP[key] ?: SYS_DEFAULT))
            }
        },

        systemPromptNode("TextEncodeFlux2SystemPrompt", "Text Encode Flux2 System Prompt", SYS_DEFAULT),
        systemPromptNode("TextEncodeKleinSystemPrompt", "Text Encode Klein System Prompt", SYS_KLEIN),
        systemPromptNode("TextEncodeZITSystemPrompt", "Text Encode ZIT System Prompt", SYS_ZIT),
        systemPromptNode("TextEncodeSystemPrompt", "Text Encode System Prompt", SYS_DEFAULT),

        quirkyNode("ModifyMask") {
            displayName = "Modify Mask"
            category = "SamplingUtils/mask"
            input("mask", "MASK")
            intInput("expand", default = 0, min = -256, max = 256)
            floatInput("blur_radius", default = 0.0, min = 0.0, max = 128.0, step = 0.5)
            boolInput("invert", default = false)
            output("MASK", "MASK")
            execute { inp ->
                val mask = inp.require<Tensor>("mask")
                val expand = inp.int("expand", 0)
                val blur = inp.double("blur_radius", 0.0)
                val invert = inp.bool("invert", false)
                val out = untrackedScope {
                    tensorScope {
                        var m = if (mask.ndim == 2) mask.unsqueeze(0).unsqueeze(0) else if (mask.ndim == 3) mask.unsqueeze(1) else mask
                        m = m.float32().clamp(0.0, 1.0)
                        if (expand != 0) {
                            val r = kotlin.math.abs(expand).coerceAtMost(32)
                            val k = 2 * r + 1
                            m = if (expand > 0) {
                                m.maxPool2d(k, stride = 1, padding = r)
                            } else {
                                -( (-m).maxPool2d(k, stride = 1, padding = r) )
                            }
                        }
                        if (blur > 0.1) {
                            val k = (blur.roundToInt() * 2 + 1).coerceIn(3, 63)
                            val half = (k - 1) * 0.5
                            val k1d = FloatArray(k) { i ->
                                val d = (i - half) / (blur / 2.0).coerceAtLeast(0.5)
                                exp(-0.5 * d * d).toFloat()
                            }
                            val s = k1d.sum()
                            val k2d = FloatArray(k * k)
                            for (y in 0 until k) for (x in 0 until k) k2d[y * k + x] = (k1d[y] / s) * (k1d[x] / s)
                            val kern = Tensor.fromFloatArray(k2d, 1L, 1L, k.toLong(), k.toLong()).to(m.device)
                            val pad = (k / 2).toLong()
                            m = m.pad(longArrayOf(pad, pad, pad, pad), mode = "reflect").conv2d(kern)
                        }
                        if (invert) m = -(m - 1.0)
                        m.clamp(0.0, 1.0).squeeze(1).detachFromScope()
                    }
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("ImageBlendByMask") {
            displayName = "Image Blend By Mask"
            category = "SamplingUtils/image"
            input("image_a", "IMAGE")
            input("image_b", "IMAGE")
            input("mask", "MASK")
            floatInput("blend_factor", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val a = inp.require<ImageBatch>("image_a")
                val b = inp.require<ImageBatch>("image_b")
                val mask = inp.require<Tensor>("mask")
                val factor = inp.double("blend_factor", 1.0)
                val out = untrackedScope {
                    tensorScope {
                        val aT = a.tensor.float32()
                        var bT = b.tensor.float32()
                        if (bT.size(1) != aT.size(1) || bT.size(2) != aT.size(2)) {
                            bT = bT.permute(0, 3, 1, 2).contiguous()
                                .interpolate2d(aT.size(1), aT.size(2), mode = "bilinear")
                                .permute(0, 2, 3, 1).contiguous()
                        }
                        var m = if (mask.ndim == 2) mask.unsqueeze(0) else mask
                        m = m.float32().unsqueeze(1)
                        if (m.size(2) != aT.size(1) || m.size(3) != aT.size(2)) {
                            m = m.interpolate2d(aT.size(1), aT.size(2), mode = "bilinear")
                        }
                        val mHwc = (m.permute(0, 2, 3, 1).contiguous() * factor).clamp(0.0, 1.0)
                        val oneMinus = -(mHwc - 1.0)
                        (aT * oneMinus + bT * mHwc).clamp(0.0, 1.0).detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("FrakturPadNode") {
            displayName = "Fraktur Pad"
            category = "SamplingUtils/image"
            input("image", "IMAGE")
            intInput("multiple", default = 16, min = 2, max = 256)
            comboInput("mode", listOf("reflect", "replicate", "constant"), default = "reflect")
            output("IMAGE", "IMAGE")
            output("pad_right", "INT")
            output("pad_bottom", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val mult = inp.int("multiple", 16).coerceAtLeast(1)
                val mode = inp.string("mode", "reflect")
                val padH = (mult - (img.height % mult)) % mult
                val padW = (mult - (img.width % mult)) % mult
                val out = untrackedScope {
                    if (padH == 0 && padW == 0) img.tensor.clone()
                    else tensorScope {
                        img.tensor.permute(0, 3, 1, 2).contiguous()
                            .pad(longArrayOf(0, padW.toLong(), 0, padH.toLong()), mode = mode)
                            .permute(0, 2, 3, 1).contiguous()
                            .detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out), padW, padH))
            }
        },

        quirkyNode("UnFrakturPadNode") {
            displayName = "UnFraktur Pad"
            category = "SamplingUtils/image"
            input("image", "IMAGE")
            intInput("pad_right", default = 0, min = 0, max = 4096)
            intInput("pad_bottom", default = 0, min = 0, max = 4096)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val pr = inp.int("pad_right", 0).coerceIn(0, img.width - 1)
                val pb = inp.int("pad_bottom", 0).coerceIn(0, img.height - 1)
                val out = untrackedScope {
                    img.tensor.slice(1, 0, (img.height - pb).toLong())
                        .slice(2, 0, (img.width - pr).toLong())
                        .contiguous()
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("SU_LoadImagePath") {
            displayName = "Load Image From Path (SU)"
            category = "SamplingUtils/image"
            stringInput("image_path", default = "")
            output("IMAGE", "IMAGE")
            output("MASK", "MASK")
            execute { inp ->
                val path = inp.string("image_path").trim()
                val file = File(path).takeIf { it.isFile }
                    ?: File(FolderPaths.inputDir, path).takeIf { it.isFile }
                    ?: error("Image file not found: '$path'")
                val bi = ImageIO.read(file) ?: error("Could not decode image: ${file.absolutePath}")
                val img = ImageCodec.bufferedImageToTensor(bi)
                val mask = untrackedScope { Tensor.zeros(1L, bi.height.toLong(), bi.width.toLong()) }
                NodeResult(listOf(img, mask))
            }
        },
    )

    private fun systemPromptNode(classType: String, title: String, defaultSys: String): NodeDefinition = quirkyNode(classType) {
        displayName = title
        category = "SamplingUtils/conditioning"
        input("clip", "CLIP")
        stringInput("system_prompt", default = defaultSys, multiline = true)
        stringInput("prompt", default = "", multiline = true, dynamicPrompts = true)
        output("CONDITIONING", "CONDITIONING")
        execute { inp ->
            val clip = inp.require<TextEncoderModel>("clip")
            val sys = inp.string("system_prompt", defaultSys)
            val prompt = inp.string("prompt", "")
            val cond = clip.encode(prompt, mapOf("system_prompt" to sys))
            NodeResult(listOf(cond))
        }
    }
}
