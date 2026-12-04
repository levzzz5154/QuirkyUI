package ai.quirkyui.plugins.rgthree

import ai.quirkyui.core.*
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Kotlin port of `rgthree-comfy` core nodes:
 * - `Context (rgthree)`, `Context Big (rgthree)`, `Context Switch (rgthree)`, `Context Switch Big (rgthree)`,
 *   `Context Merge (rgthree)`, `Context Merge Big (rgthree)`
 * - `Power Lora Loader (rgthree)`, `Lora Loader Stack (rgthree)`
 * - `Seed (rgthree)`, `Display Any (rgthree)`, `Display Int (rgthree)`, `Any Switch (rgthree)`
 * - `Image Inset Crop (rgthree)`, `Image Comparer (rgthree)`, `Image or Latent Size (rgthree)`,
 *   `Image Resize (rgthree)`, `Power Primitive (rgthree)`, `Power Prompt - Simple (rgthree)`
 */
class RgthreePlugin : QuirkyPlugin {
    override val name: String = "rgthree-comfy"

    data class RgthreeCtx(
        val model: DiffusionModel? = null,
        val clip: TextEncoderModel? = null,
        val vae: VaeModel? = null,
        val positive: Conditioning? = null,
        val negative: Conditioning? = null,
        val latent: Latent? = null,
        val images: ImageBatch? = null,
        val seed: Long? = null,
        val steps: Int? = null,
        val cfg: Double? = null,
        val sampler: String? = null,
        val scheduler: String? = null,
        val posText: String? = null,
        val negText: String? = null,
    ) {
        fun mergeFrom(o: RgthreeCtx?): RgthreeCtx {
            if (o == null) return this
            return RgthreeCtx(
                model = o.model ?: model,
                clip = o.clip ?: clip,
                vae = o.vae ?: vae,
                positive = o.positive ?: positive,
                negative = o.negative ?: negative,
                latent = o.latent ?: latent,
                images = o.images ?: images,
                seed = o.seed ?: seed,
                steps = o.steps ?: steps,
                cfg = o.cfg ?: cfg,
                sampler = o.sampler ?: sampler,
                scheduler = o.scheduler ?: scheduler,
                posText = o.posText ?: posText,
                negText = o.negText ?: negText,
            )
        }
    }

    private fun ctxToTuple(ctx: RgthreeCtx, big: Boolean): List<Any?> = if (!big) {
        listOf(ctx, ctx.model, ctx.clip, ctx.vae, ctx.positive, ctx.negative, ctx.latent, ctx.images, ctx.seed)
    } else {
        listOf(
            ctx, ctx.model, ctx.clip, ctx.vae, ctx.positive, ctx.negative, ctx.latent, ctx.images,
            ctx.seed, ctx.steps, ctx.cfg, ctx.sampler, ctx.scheduler, ctx.posText, ctx.negText,
        )
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        contextNode("Context (rgthree)", big = false),
        contextNode("Context Big (rgthree)", big = true),
        contextSwitchNode("Context Switch (rgthree)", big = false),
        contextSwitchNode("Context Switch Big (rgthree)", big = true),
        contextMergeNode("Context Merge (rgthree)", big = false),
        contextMergeNode("Context Merge Big (rgthree)", big = true),

        quirkyNode("Power Lora Loader (rgthree)") {
            displayName = "Power Lora Loader (rgthree)"
            category = "rgthree"
            input("model", "MODEL")
            input("clip", "CLIP", required = false)
            for (i in 1..6) {
                boolInput("lora_${i}_on", default = false, required = false)
                comboInput("lora_${i}_name", default = "none", required = false) { listOf("none") + FolderPaths.listFiles("loras") }
                floatInput("lora_${i}_strength", default = 1.0, min = -20.0, max = 20.0, step = 0.01, required = false)
            }
            output("MODEL", "MODEL")
            output("CLIP", "CLIP")
            execute { inp ->
                var curModel: DiffusionModel? = inp.require("model")
                var curClip: TextEncoderModel? = inp.optional("clip")
                for (i in 1..6) {
                    val on = inp.bool("lora_${i}_on", false)
                    val name = inp.string("lora_${i}_name", "none")
                    val str = inp.float("lora_${i}_strength", 1.0f)
                    if (on && name != "none" && name.isNotBlank() && str != 0f) {
                        val file = FolderPaths.resolveFile("loras", name)
                        if (file != null) {
                            val (m2, c2) = MossLoader.applyLoraAuto(curModel, curClip, file, str, str)
                            curModel = m2 ?: curModel
                            curClip = c2 ?: curClip
                        }
                    }
                }
                NodeResult(listOf(curModel, curClip))
            }
        },

        quirkyNode("Lora Loader Stack (rgthree)") {
            displayName = "Lora Loader Stack (rgthree)"
            category = "rgthree"
            input("model", "MODEL")
            input("clip", "CLIP")
            for (i in 1..4) {
                comboInput("lora_0$i", default = "none", required = false) { listOf("none") + FolderPaths.listFiles("loras") }
                floatInput("strength_0$i", default = 1.0, min = -20.0, max = 20.0, step = 0.01, required = false)
            }
            output("MODEL", "MODEL")
            output("CLIP", "CLIP")
            execute { inp ->
                var curModel: DiffusionModel? = inp.require("model")
                var curClip: TextEncoderModel? = inp.optional("clip")
                for (i in 1..4) {
                    val name = inp.string("lora_0$i", "none")
                    val str = inp.float("strength_0$i", 1.0f)
                    if (name != "none" && name.isNotBlank() && str != 0f) {
                        val file = FolderPaths.resolveFile("loras", name)
                        if (file != null) {
                            val (m2, c2) = MossLoader.applyLoraAuto(curModel, curClip, file, str, str)
                            curModel = m2 ?: curModel
                            curClip = c2 ?: curClip
                        }
                    }
                }
                NodeResult(listOf(curModel, curClip))
            }
        },

        quirkyNode("Seed (rgthree)") {
            displayName = "Seed (rgthree)"
            category = "rgthree"
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("SEED", "INT")
            execute { inp ->
                NodeResult(listOf(inp.long("seed", 0L)))
            }
        },

        quirkyNode("Display Any (rgthree)") {
            displayName = "Display Any (rgthree)"
            category = "rgthree"
            isOutputNode = true
            input("source", "*")
            execute { inp ->
                val text = inp["source"]?.toString() ?: "null"
                NodeResult(emptyList(), ui = buildJsonObject { put("text", buildJsonArray { add(text) }) })
            }
        },

        quirkyNode("Display Int (rgthree)") {
            displayName = "Display Int (rgthree)"
            category = "rgthree"
            isOutputNode = true
            input("input", "INT")
            execute { inp ->
                val text = inp.long("input", 0L).toString()
                NodeResult(emptyList(), ui = buildJsonObject { put("text", buildJsonArray { add(text) }) })
            }
        },

        quirkyNode("Any Switch (rgthree)") {
            displayName = "Any Switch (rgthree)"
            category = "rgthree"
            for (i in 1..5) {
                input("any_0$i", "*", required = false)
            }
            output("*", "*")
            execute { inp ->
                val first = (1..5).firstNotNullOfOrNull { inp["any_0$it"] }
                NodeResult(listOf(first))
            }
        },

        quirkyNode("Image Inset Crop (rgthree)") {
            displayName = "Image Inset Crop (rgthree)"
            category = "rgthree"
            input("image", "IMAGE")
            comboInput("measurement", listOf("Pixels", "Percentage"), default = "Pixels")
            intInput("left", default = 0, min = 0, max = 8192)
            intInput("right", default = 0, min = 0, max = 8192)
            intInput("top", default = 0, min = 0, max = 8192)
            intInput("bottom", default = 0, min = 0, max = 8192)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val pct = inp.string("measurement", "Pixels") == "Percentage"
                val l = if (pct) (img.width * inp.int("left", 0) / 100) else inp.int("left", 0)
                val r = if (pct) (img.width * inp.int("right", 0) / 100) else inp.int("right", 0)
                val t = if (pct) (img.height * inp.int("top", 0) / 100) else inp.int("top", 0)
                val b = if (pct) (img.height * inp.int("bottom", 0) / 100) else inp.int("bottom", 0)
                val y0 = t.coerceIn(0, img.height - 1).toLong()
                val y1 = (img.height - b).coerceIn(y0.toInt() + 1, img.height).toLong()
                val x0 = l.coerceIn(0, img.width - 1).toLong()
                val x1 = (img.width - r).coerceIn(x0.toInt() + 1, img.width).toLong()
                val cropped = untrackedScope { img.tensor.slice(1, y0, y1).slice(2, x0, x1).contiguous() }
                NodeResult(listOf(ImageBatch(cropped)))
            }
        },

        quirkyNode("Image Comparer (rgthree)") {
            displayName = "Image Comparer (rgthree)"
            category = "rgthree"
            isOutputNode = true
            input("image_a", "IMAGE", required = false)
            input("image_b", "IMAGE", required = false)
            execute { inp ->
                val a = inp.optional<ImageBatch>("image_a")
                val b = inp.optional<ImageBatch>("image_b")
                val imgs = buildJsonArray {
                    for ((tag, batch) in listOf("a" to a, "b" to b)) {
                        if (batch != null) {
                            val bi = ImageCodec.tensorToBufferedImages(batch).first()
                            val fn = "rgthree_cmp_${tag}_${System.currentTimeMillis()}.png"
                            ImageIO.write(bi, "png", File(FolderPaths.tempDir, fn))
                            add(buildJsonObject {
                                put("filename", fn); put("subfolder", ""); put("type", "temp"); put("is_rgthree_compare", tag)
                            })
                        }
                    }
                }
                NodeResult(emptyList(), ui = buildJsonObject { put("images", imgs) })
            }
        },

        quirkyNode("Image or Latent Size (rgthree)") {
            displayName = "Image or Latent Size (rgthree)"
            category = "rgthree"
            input("input", "*")
            output("WIDTH", "INT")
            output("HEIGHT", "INT")
            execute { inp ->
                val v = inp["input"]
                val (w, h) = when (v) {
                    is ImageBatch -> v.width to v.height
                    is Latent -> (v.samples.size(-1).toInt() * 8) to (v.samples.size(-2).toInt() * 8)
                    is Tensor -> v.size(-1).toInt() to v.size(-2).toInt()
                    else -> 0 to 0
                }
                NodeResult(listOf(w, h))
            }
        },

        quirkyNode("Image Resize (rgthree)") {
            displayName = "Image Resize (rgthree)"
            category = "rgthree"
            input("image", "IMAGE")
            comboInput("measurement", listOf("pixels", "percentage"), default = "pixels")
            intInput("width", default = 1024, min = 0, max = 16384)
            intInput("height", default = 1024, min = 0, max = 16384)
            comboInput("fit", listOf("crop", "pad", "contain"), default = "contain")
            comboInput("method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "bicubic")
            output("IMAGE", "IMAGE")
            output("WIDTH", "INT")
            output("HEIGHT", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val isPct = inp.string("measurement", "pixels") == "percentage"
                val wArg = inp.int("width", 1024)
                val hArg = inp.int("height", 1024)
                val method = inp.string("method", "bicubic")
                val targetW = max(1, if (isPct) (img.width * wArg / 100.0).roundToInt() else if (wArg > 0) wArg else img.width)
                val targetH = max(1, if (isPct) (img.height * hArg / 100.0).roundToInt() else if (hArg > 0) hArg else img.height)
                val out = untrackedScope {
                    tensorScope {
                        img.tensor.permute(0, 3, 1, 2).contiguous()
                            .interpolate2d(targetH.toLong(), targetW.toLong(), mode = method)
                            .clamp(0.0, 1.0)
                            .permute(0, 2, 3, 1).contiguous()
                            .detachFromScope()
                    }
                }
                NodeResult(listOf(ImageBatch(out), targetW, targetH))
            }
        },

        quirkyNode("Power Primitive (rgthree)") {
            displayName = "Power Primitive (rgthree)"
            category = "rgthree"
            comboInput("type", listOf("STRING", "INT", "FLOAT", "BOOLEAN"), default = "STRING")
            stringInput("value", default = "", multiline = true)
            output("*", "*")
            execute { inp ->
                val s = inp.string("value", "")
                val v: Any = when (inp.string("type", "STRING")) {
                    "INT" -> s.trim().toLongOrNull() ?: 0L
                    "FLOAT" -> s.trim().toDoubleOrNull() ?: 0.0
                    "BOOLEAN" -> s.trim().equals("true", ignoreCase = true)
                    else -> s
                }
                NodeResult(listOf(v))
            }
        },

        quirkyNode("Power Prompt - Simple (rgthree)") {
            displayName = "Power Prompt - Simple (rgthree)"
            category = "rgthree"
            stringInput("prompt", default = "", multiline = true, dynamicPrompts = true)
            input("opt_clip", "CLIP", required = false)
            output("CONDITIONING", "CONDITIONING")
            output("TEXT", "STRING")
            execute { inp ->
                val prompt = inp.string("prompt", "")
                val clip = inp.optional<TextEncoderModel>("opt_clip")
                val cond = clip?.encode(prompt)
                NodeResult(listOf(cond, prompt))
            }
        },
    )

    private fun contextNode(classType: String, big: Boolean): NodeDefinition = quirkyNode(classType) {
        displayName = classType
        category = "rgthree"
        input("base_ctx", "RGTHREE_CONTEXT", required = false)
        input("model", "MODEL", required = false)
        input("clip", "CLIP", required = false)
        input("vae", "VAE", required = false)
        input("positive", "CONDITIONING", required = false)
        input("negative", "CONDITIONING", required = false)
        input("latent", "LATENT", required = false)
        input("images", "IMAGE", required = false)
        input("seed", "INT", required = false)
        if (big) {
            input("steps", "INT", required = false)
            input("cfg", "FLOAT", required = false)
            input("sampler", "STRING", required = false)
            input("scheduler", "STRING", required = false)
            input("pos_text", "STRING", required = false)
            input("neg_text", "STRING", required = false)
        }
        output("CONTEXT", "RGTHREE_CONTEXT")
        output("MODEL", "MODEL")
        output("CLIP", "CLIP")
        output("VAE", "VAE")
        output("POSITIVE", "CONDITIONING")
        output("NEGATIVE", "CONDITIONING")
        output("LATENT", "LATENT")
        output("IMAGE", "IMAGE")
        output("SEED", "INT")
        if (big) {
            output("STEPS", "INT")
            output("CFG", "FLOAT")
            output("SAMPLER", "STRING")
            output("SCHEDULER", "STRING")
            output("POS_TEXT", "STRING")
            output("NEG_TEXT", "STRING")
        }
        execute { inp ->
            val base = inp.optional<RgthreeCtx>("base_ctx") ?: RgthreeCtx()
            val cur = base.mergeFrom(
                RgthreeCtx(
                    model = inp.optional("model"),
                    clip = inp.optional("clip"),
                    vae = inp.optional("vae"),
                    positive = inp.optional("positive"),
                    negative = inp.optional("negative"),
                    latent = inp.optional("latent"),
                    images = inp.optional("images"),
                    seed = if (inp.contains("seed")) inp.long("seed") else null,
                    steps = if (big && inp.contains("steps")) inp.int("steps") else null,
                    cfg = if (big && inp.contains("cfg")) inp.double("cfg") else null,
                    sampler = if (big && inp.contains("sampler")) inp.string("sampler") else null,
                    scheduler = if (big && inp.contains("scheduler")) inp.string("scheduler") else null,
                    posText = if (big && inp.contains("pos_text")) inp.string("pos_text") else null,
                    negText = if (big && inp.contains("neg_text")) inp.string("neg_text") else null,
                )
            )
            NodeResult(ctxToTuple(cur, big))
        }
    }

    private fun contextSwitchNode(classType: String, big: Boolean): NodeDefinition = quirkyNode(classType) {
        displayName = classType
        category = "rgthree"
        for (i in 1..5) input("ctx_0$i", "RGTHREE_CONTEXT", required = false)
        output("CONTEXT", "RGTHREE_CONTEXT")
        output("MODEL", "MODEL")
        output("CLIP", "CLIP")
        output("VAE", "VAE")
        output("POSITIVE", "CONDITIONING")
        output("NEGATIVE", "CONDITIONING")
        output("LATENT", "LATENT")
        output("IMAGE", "IMAGE")
        output("SEED", "INT")
        if (big) {
            output("STEPS", "INT"); output("CFG", "FLOAT"); output("SAMPLER", "STRING")
            output("SCHEDULER", "STRING"); output("POS_TEXT", "STRING"); output("NEG_TEXT", "STRING")
        }
        execute { inp ->
            val hit = (1..5).firstNotNullOfOrNull { inp.optional<RgthreeCtx>("ctx_0$it") } ?: RgthreeCtx()
            NodeResult(ctxToTuple(hit, big))
        }
    }

    private fun contextMergeNode(classType: String, big: Boolean): NodeDefinition = quirkyNode(classType) {
        displayName = classType
        category = "rgthree"
        for (i in 1..5) input("ctx_0$i", "RGTHREE_CONTEXT", required = false)
        output("CONTEXT", "RGTHREE_CONTEXT")
        output("MODEL", "MODEL")
        output("CLIP", "CLIP")
        output("VAE", "VAE")
        output("POSITIVE", "CONDITIONING")
        output("NEGATIVE", "CONDITIONING")
        output("LATENT", "LATENT")
        output("IMAGE", "IMAGE")
        output("SEED", "INT")
        if (big) {
            output("STEPS", "INT"); output("CFG", "FLOAT"); output("SAMPLER", "STRING")
            output("SCHEDULER", "STRING"); output("POS_TEXT", "STRING"); output("NEG_TEXT", "STRING")
        }
        execute { inp ->
            var acc = RgthreeCtx()
            for (i in 1..5) acc = acc.mergeFrom(inp.optional("ctx_0$i"))
            NodeResult(ctxToTuple(acc, big))
        }
    }
}
