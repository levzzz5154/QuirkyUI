package ai.quirkyui.nodes.builtin

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong

/** Typealiases kept for backward compatibility (canonical definitions live in `ai.quirkyui.models.samplers`). */
typealias NoiseSpec = ai.quirkyui.models.samplers.NoiseSpec
typealias SamplerSpec = ai.quirkyui.models.samplers.SamplerSpec
typealias SigmasSpec = ai.quirkyui.models.samplers.SigmasSpec
typealias GuiderSpec = ai.quirkyui.models.samplers.GuiderSpec

/**
 * Extended set of ComfyUI-compatible built-in nodes:
 * KSamplerAdvanced, SamplerCustomAdvanced/Guider/Scheduler/Noise, RescaleCFG,
 * ModelSamplingSD3/Flux, ReferenceLatent, Conditioning ops,
 * Latent ops, Image & Mask ops, and Primitive utilities.
 */
object ExtraBuiltinNodes {

    fun all(): List<NodeDefinition> = listOf(
        // ==================== ADVANCED SAMPLING & MODEL PATCHES ====================
        quirkyNode("KSamplerAdvanced") {
            displayName = "KSampler (Advanced)"
            category = "sampling"
            input("model", "MODEL")
            comboInput("add_noise", listOf("enable", "disable"), default = "enable")
            intInput("noise_seed", default = 0, min = 0, max = 0xffffffffffffffffUL.toLong().ushr(1), controlAfterGenerate = true)
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("cfg", default = 7.0, min = 0.0, max = 100.0, step = 0.1, round = 0.01)
            comboInput("sampler_name", default = "euler") { SamplerRegistry.allNames() }
            comboInput("scheduler", default = "normal") { SchedulerRegistry.allNames() }
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("latent_image", "LATENT")
            intInput("start_at_step", default = 0, min = 0, max = 10000)
            intInput("end_at_step", default = 10000, min = 0, max = 10000)
            comboInput("return_with_leftover_noise", listOf("disable", "enable"), default = "disable")
            output("LATENT", "LATENT")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val positive = inp.require<Conditioning>("positive")
                val negative = inp.require<Conditioning>("negative")
                val latent = inp.require<Latent>("latent_image")
                val steps = inp.int("steps", 20)
                val sampled = KSamplerEngine.sample(
                    model = model,
                    latentInput = latent,
                    positive = positive,
                    negative = negative,
                    seed = inp.long("noise_seed", 0L),
                    steps = steps,
                    cfg = inp.float("cfg", 7.0f),
                    samplerName = inp.string("sampler_name", "euler"),
                    scheduler = inp.string("scheduler", "normal"),
                    denoise = 1.0f,
                    addNoise = inp.string("add_noise", "enable") != "disable",
                    startStep = inp.int("start_at_step", 0),
                    endStep = inp.int("end_at_step", steps),
                    forceFullDenoise = inp.string("return_with_leftover_noise", "disable") != "enable",
                    checkCancelled = { checkCancelled() },
                    onStep = { step, total, preview -> reportProgress(step, total, preview) },
                )
                NodeResult(listOf(sampled))
            }
        },

        quirkyNode("RescaleCFG") {
            displayName = "RescaleCFG"
            category = "advanced/model"
            input("model", "MODEL")
            floatInput("multiplier", default = 0.7, min = 0.0, max = 1.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val mult = inp.float("multiplier", 0.7f)
                NodeResult(listOf(model.withCfgRescale(mult)))
            }
        },

        quirkyNode("ModelSamplingSD3") {
            displayName = "ModelSamplingSD3"
            category = "advanced/model"
            input("model", "MODEL")
            floatInput("shift", default = 3.0, min = 0.0, max = 100.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val shift = inp.float("shift", 3.0f)
                NodeResult(listOf(model.withSampling(ModelSamplingDiscreteFlow(shift = shift, multiplier = 1000.0f))))
            }
        },

        quirkyNode("ModelSamplingFlux") {
            displayName = "ModelSamplingFlux"
            category = "advanced/model"
            input("model", "MODEL")
            floatInput("max_shift", default = 1.15, min = 0.0, max = 100.0, step = 0.01)
            floatInput("base_shift", default = 0.5, min = 0.0, max = 100.0, step = 0.01)
            intInput("width", default = 1024, min = 16, max = 16384, step = 8)
            intInput("height", default = 1024, min = 16, max = 16384, step = 8)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val maxShift = inp.float("max_shift", 1.15f)
                val baseShift = inp.float("base_shift", 0.5f)
                val w = inp.int("width", 1024)
                val h = inp.int("height", 1024)
                val x1 = 256f; val x2 = 4096f
                val seqLen = ((w / 16f) * (h / 16f)).coerceIn(x1, x2)
                val mm = (maxShift - baseShift) / (x2 - x1)
                val b = baseShift - mm * x1
                val mu = seqLen * mm + b
                NodeResult(listOf(model.withSampling(ModelSamplingFlux(shift = mu))))
            }
        },

        // ==================== MODULAR CUSTOM SAMPLING (KREA 2 / FLUX) ====================
        quirkyNode("RandomNoise") {
            displayName = "RandomNoise"
            category = "sampling/custom_sampling/noise"
            intInput("noise_seed", default = 0, min = 0, max = 0xffffffffffffffffUL.toLong().ushr(1), controlAfterGenerate = true)
            output("NOISE", "NOISE")
            execute { inp ->
                NodeResult(listOf(NoiseSpec(inp.long("noise_seed", 0L), enabled = true)))
            }
        },

        quirkyNode("DisableNoise") {
            displayName = "DisableNoise"
            category = "sampling/custom_sampling/noise"
            output("NOISE", "NOISE")
            execute {
                NodeResult(listOf(NoiseSpec(0L, enabled = false)))
            }
        },

        quirkyNode("KSamplerSelect") {
            displayName = "KSamplerSelect"
            category = "sampling/custom_sampling/samplers"
            comboInput("sampler_name", default = "euler") { SamplerRegistry.allNames() }
            output("SAMPLER", "SAMPLER")
            execute { inp ->
                NodeResult(listOf(SamplerSpec(inp.string("sampler_name", "euler"))))
            }
        },

        quirkyNode("BasicScheduler") {
            displayName = "BasicScheduler"
            category = "sampling/custom_sampling/schedulers"
            input("model", "MODEL")
            comboInput("scheduler", default = "simple") { SchedulerRegistry.allNames() }
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val scheduler = inp.string("scheduler", "simple")
                val steps = inp.int("steps", 20)
                val denoise = inp.float("denoise", 1.0f)
                val sigmas = Schedulers.computeSigmas(model.modelSampling, scheduler, steps, denoise)
                NodeResult(listOf(SigmasSpec(sigmas, denoise)))
            }
        },

        quirkyNode("BasicGuider") {
            displayName = "BasicGuider"
            category = "sampling/custom_sampling/guiders"
            input("model", "MODEL")
            input("conditioning", "CONDITIONING")
            output("GUIDER", "GUIDER")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val cond = inp.require<Conditioning>("conditioning")
                NodeResult(listOf(GuiderSpec(model = model, positive = cond, negative = null, cfg = 1.0f)))
            }
        },

        quirkyNode("CFGGuider") {
            displayName = "CFGGuider"
            category = "sampling/custom_sampling/guiders"
            input("model", "MODEL")
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            floatInput("cfg", default = 4.0, min = 0.0, max = 100.0, step = 0.1, round = 0.01)
            output("GUIDER", "GUIDER")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val pos = inp.require<Conditioning>("positive")
                val neg = inp.require<Conditioning>("negative")
                val cfg = inp.float("cfg", 4.0f)
                NodeResult(listOf(GuiderSpec(model = model, positive = pos, negative = neg, cfg = cfg)))
            }
        },

        quirkyNode("SamplerCustomAdvanced") {
            displayName = "SamplerCustomAdvanced"
            category = "sampling/custom_sampling"
            input("noise", "NOISE")
            input("guider", "GUIDER")
            input("sampler", "SAMPLER")
            input("sigmas", "SIGMAS")
            input("latent_image", "LATENT")
            output("output", "LATENT")
            output("denoised_output", "LATENT")
            execute { inp ->
                val noise = inp.require<NoiseSpec>("noise")
                val guider = inp.require<GuiderSpec>("guider")
                val sampler = inp.require<SamplerSpec>("sampler")
                val sigmas = inp.require<SigmasSpec>("sigmas")
                val latent = inp.require<Latent>("latent_image")
                val (sampled, denoised) = KSamplerEngine.sampleWithSamplerDetailed(
                    model = guider.model,
                    latentInput = latent,
                    positive = guider.positive,
                    negative = guider.negative,
                    sigmas = sigmas.sigmas,
                    seed = noise.seed,
                    cfg = guider.cfg,
                    sampler = sampler,
                    denoise = sigmas.denoise,
                    addNoise = noise.enabled,
                    checkCancelled = { checkCancelled() },
                    onStep = { step, total, preview -> reportProgress(step, total, preview) },
                )
                NodeResult(listOf(sampled, denoised))
            }
        },

        quirkyNode("ReferenceLatent") {
            displayName = "ReferenceLatent"
            category = "advanced/conditioning/edit_models"
            input("conditioning", "CONDITIONING")
            input("latent", "LATENT", required = false)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val cond = inp.require<Conditioning>("conditioning")
                val lat = inp.optional<Latent>("latent")
                if (lat == null) {
                    NodeResult(listOf(cond))
                } else {
                    val out = cond.map { entry ->
                        @Suppress("UNCHECKED_CAST")
                        val existing = (entry.metadata["reference_latents"] as? List<Tensor>) ?: emptyList()
                        val newMeta = LinkedHashMap<String, Any?>(entry.metadata)
                        newMeta["reference_latents"] = existing + lat.samples
                        ConditioningEntry(entry.cond, newMeta)
                    }
                    NodeResult(listOf(out))
                }
            }
        },

        // ==================== CONDITIONING ====================
        quirkyNode("ConditioningCombine") {
            displayName = "Conditioning (Combine)"
            category = "conditioning"
            input("conditioning_1", "CONDITIONING")
            input("conditioning_2", "CONDITIONING")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val c1 = inp.require<Conditioning>("conditioning_1")
                val c2 = inp.require<Conditioning>("conditioning_2")
                NodeResult(listOf(c1 + c2))
            }
        },

        quirkyNode("ConditioningConcat") {
            displayName = "Conditioning (Concat)"
            category = "conditioning"
            input("conditioning_to", "CONDITIONING")
            input("conditioning_from", "CONDITIONING")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val to = inp.require<Conditioning>("conditioning_to")
                val from = inp.require<Conditioning>("conditioning_from")
                val fromEmb = from.first().cond
                val outItems = to.map { item ->
                    val combined = untrackedScope {
                        Tensor.cat(listOf(item.cond, fromEmb.to(device = item.cond.device, dtype = item.cond.dtype)), dim = 1)
                    }
                    item.copy(cond = combined)
                }
                NodeResult(listOf(outItems))
            }
        },

        quirkyNode("ConditioningAverage") {
            displayName = "Conditioning (Average)"
            category = "conditioning"
            input("conditioning_to", "CONDITIONING")
            input("conditioning_from", "CONDITIONING")
            floatInput("conditioning_to_strength", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val to = inp.require<Conditioning>("conditioning_to")
                val from = inp.require<Conditioning>("conditioning_from")
                val strength = inp.double("conditioning_to_strength", 1.0)
                val fromItem = from.first()
                val outItems = to.map { item ->
                    val blended = untrackedScope {
                        val a = item.cond.float32()
                        val b = fromItem.cond.to(device = a.device, dtype = DType.FLOAT32)
                        val minLen = min(a.size(1), b.size(1))
                        val aS = a.slice(1, 0, minLen)
                        val bS = b.slice(1, 0, minLen)
                        (aS * strength + bS * (1.0 - strength)).to(dtype = item.cond.dtype)
                    }
                    val pA = item.metadata["pooled_output"] as? Tensor
                    val pB = fromItem.metadata["pooled_output"] as? Tensor
                    val newMeta = if (pA != null && pB != null) {
                        val blendedPool = untrackedScope {
                            val pa = pA.float32()
                            val pb = pB.to(device = pa.device, dtype = DType.FLOAT32)
                            (pa * strength + pb * (1.0 - strength)).to(dtype = pA.dtype)
                        }
                        item.metadata + ("pooled_output" to blendedPool)
                    } else item.metadata
                    item.copy(cond = blended, metadata = newMeta)
                }
                NodeResult(listOf(outItems))
            }
        },

        quirkyNode("ConditioningZeroOut") {
            displayName = "ConditioningZeroOut"
            category = "conditioning"
            input("conditioning", "CONDITIONING")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val c = inp.require<Conditioning>("conditioning")
                val outItems = c.map { item ->
                    val zCross = untrackedScope { Tensor.zeros(*item.cond.shape, dtype = item.cond.dtype, device = item.cond.device) }
                    val p = item.metadata["pooled_output"] as? Tensor
                    val newMeta = if (p != null) {
                        val zPool = untrackedScope { Tensor.zeros(*p.shape, dtype = p.dtype, device = p.device) }
                        item.metadata + ("pooled_output" to zPool)
                    } else item.metadata
                    item.copy(cond = zCross, metadata = newMeta)
                }
                NodeResult(listOf(outItems))
            }
        },

        // ==================== LATENT ====================
        quirkyNode("LatentUpscaleBy") {
            displayName = "Upscale Latent By"
            category = "latent"
            input("samples", "LATENT")
            comboInput("upscale_method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "nearest-exact")
            floatInput("scale_by", default = 1.5, min = 0.01, max = 8.0, step = 0.01)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val mode = inp.string("upscale_method", "nearest-exact")
                val scale = inp.double("scale_by", 1.5)
                val scaled = untrackedScope {
                    val s = lat.samples
                    val is5d = s.ndim == 5
                    val s4 = if (is5d) s.select(2, 0) else s
                    val outH = max(1L, (s4.size(2) * scale).roundToLong())
                    val outW = max(1L, (s4.size(3) * scale).roundToLong())
                    val up = s4.interpolate2d(outH, outW, mode = mode)
                    if (is5d) up.unsqueeze(2) else up
                }
                NodeResult(listOf(Latent(scaled, lat.noiseMask)))
            }
        },

        quirkyNode("RepeatLatentBatch") {
            displayName = "Repeat Latent Batch"
            category = "latent/batch"
            input("samples", "LATENT")
            intInput("amount", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val amount = inp.int("amount", 1).coerceIn(1, 64)
                val out = untrackedScope {
                    if (amount == 1) lat.samples.clone()
                    else Tensor.cat(List(amount) { lat.samples }, dim = 0)
                }
                NodeResult(listOf(Latent(out)))
            }
        },

        quirkyNode("LatentFromBatch") {
            displayName = "Latent From Batch"
            category = "latent/batch"
            input("samples", "LATENT")
            intInput("batch_index", default = 0, min = 0, max = 63)
            intInput("length", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val total = lat.samples.size(0)
                val start = inp.int("batch_index", 0).toLong().coerceIn(0L, (total - 1).coerceAtLeast(0L))
                val len = inp.int("length", 1).toLong().coerceAtLeast(1L)
                val end = min(total, start + len)
                val out = untrackedScope { lat.samples.slice(0, start, end).contiguous() }
                NodeResult(listOf(Latent(out)))
            }
        },

        quirkyNode("LatentCrop") {
            displayName = "Crop Latent"
            category = "latent/transform"
            input("samples", "LATENT")
            intInput("width", default = 512, min = 64, max = 8192, step = 8)
            intInput("height", default = 512, min = 64, max = 8192, step = 8)
            intInput("x", default = 0, min = 0, max = 8192, step = 8)
            intInput("y", default = 0, min = 0, max = 8192, step = 8)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val w = max(1L, inp.int("width", 512) / 8L)
                val h = max(1L, inp.int("height", 512) / 8L)
                val x0 = max(0L, inp.int("x", 0) / 8L)
                val y0 = max(0L, inp.int("y", 0) / 8L)
                val out = untrackedScope {
                    val s = lat.samples
                    val hDim = if (s.ndim == 5) 3L else 2L
                    val wDim = if (s.ndim == 5) 4L else 3L
                    val sy = y0.coerceAtMost((s.size(hDim.toInt()) - 1).coerceAtLeast(0))
                    val sx = x0.coerceAtMost((s.size(wDim.toInt()) - 1).coerceAtLeast(0))
                    val ey = min(s.size(hDim.toInt()), sy + h)
                    val ex = min(s.size(wDim.toInt()), sx + w)
                    s.slice(hDim, sy, ey).slice(wDim, sx, ex).contiguous()
                }
                NodeResult(listOf(Latent(out)))
            }
        },

        quirkyNode("LatentBlend") {
            displayName = "Latent Blend"
            category = "latent"
            input("samples1", "LATENT")
            input("samples2", "LATENT")
            floatInput("blend_factor", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            output("LATENT", "LATENT")
            execute { inp ->
                val l1 = inp.require<Latent>("samples1")
                val l2 = inp.require<Latent>("samples2")
                val f = inp.double("blend_factor", 0.5)
                val out = untrackedScope {
                    val a = l1.samples.float32()
                    val b = l2.samples.to(device = a.device, dtype = DType.FLOAT32)
                    a * f + b * (1.0 - f)
                }
                NodeResult(listOf(Latent(out)))
            }
        },

        quirkyNode("SetLatentNoiseMask") {
            displayName = "Set Latent Noise Mask"
            category = "latent/inpaint"
            input("samples", "LATENT")
            input("mask", "MASK")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val mask = inp.require<Tensor>("mask")
                NodeResult(listOf(Latent(lat.samples, mask)))
            }
        },

        // ==================== IMAGE ====================
        quirkyNode("ImageScaleBy") {
            displayName = "Upscale Image By"
            category = "image/upscaling"
            input("image", "IMAGE")
            comboInput("upscale_method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "bicubic")
            floatInput("scale_by", default = 1.5, min = 0.01, max = 8.0, step = 0.01)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val mode = inp.string("upscale_method", "bicubic")
                val scale = inp.double("scale_by", 1.5)
                val out = untrackedScope {
                    tensorScope {
                        val nchw = img.tensor.permute(0, 3, 1, 2).contiguous()
                        val outH = max(1L, (nchw.size(2) * scale).roundToLong())
                        val outW = max(1L, (nchw.size(3) * scale).roundToLong())
                        nchw.interpolate2d(outH, outW, mode = mode).permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageBatch") {
            displayName = "Batch Images"
            category = "image"
            input("image1", "IMAGE")
            input("image2", "IMAGE")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val i1 = inp.require<ImageBatch>("image1")
                val i2 = inp.require<ImageBatch>("image2")
                val out = untrackedScope {
                    tensorScope {
                        val a = i1.tensor.float32().cpu()
                        var b = i2.tensor.float32().cpu()
                        if (b.size(1) != a.size(1) || b.size(2) != a.size(2)) {
                            b = b.permute(0, 3, 1, 2).contiguous()
                                .interpolate2d(a.size(1), a.size(2), mode = "bilinear")
                                .permute(0, 2, 3, 1).contiguous()
                        }
                        Tensor.cat(listOf(a, b), dim = 0).clamp(0.0, 1.0)
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageBlend") {
            displayName = "ImageBlend"
            category = "image/postprocessing"
            input("image1", "IMAGE")
            input("image2", "IMAGE")
            floatInput("blend_factor", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            comboInput("blend_mode", listOf("normal", "multiply", "screen", "difference"), default = "normal")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val i1 = inp.require<ImageBatch>("image1")
                val i2 = inp.require<ImageBatch>("image2")
                val f = inp.double("blend_factor", 0.5)
                val mode = inp.string("blend_mode", "normal")
                val out = untrackedScope {
                    tensorScope {
                        val a = i1.tensor.float32().cpu()
                        var b = i2.tensor.float32().cpu()
                        if (b.size(1) != a.size(1) || b.size(2) != a.size(2)) {
                            b = b.permute(0, 3, 1, 2).contiguous()
                                .interpolate2d(a.size(1), a.size(2), mode = "bilinear")
                                .permute(0, 2, 3, 1).contiguous()
                        }
                        val blended = when (mode) {
                            "multiply" -> a * b
                            "screen" -> (a * -1.0 + 1.0) * (b * -1.0 + 1.0) * -1.0 + 1.0
                            "difference" -> (a - b).abs()
                            else -> b
                        }
                        (a * (1.0 - f) + blended * f).clamp(0.0, 1.0)
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageCrop") {
            displayName = "ImageCrop"
            category = "image/transform"
            input("image", "IMAGE")
            intInput("width", default = 512, min = 1, max = 16384, step = 1)
            intInput("height", default = 512, min = 1, max = 16384, step = 1)
            intInput("x", default = 0, min = 0, max = 16384, step = 1)
            intInput("y", default = 0, min = 0, max = 16384, step = 1)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val w = inp.int("width", 512).toLong()
                val h = inp.int("height", 512).toLong()
                val x = inp.int("x", 0).toLong()
                val y = inp.int("y", 0).toLong()
                val out = untrackedScope {
                    val t = img.tensor
                    val sy = y.coerceIn(0L, (t.size(1) - 1).coerceAtLeast(0L))
                    val sx = x.coerceIn(0L, (t.size(2) - 1).coerceAtLeast(0L))
                    val ey = min(t.size(1), sy + h)
                    val ex = min(t.size(2), sx + w)
                    t.slice(1, sy, ey).slice(2, sx, ex).contiguous()
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("EmptyImage") {
            displayName = "EmptyImage"
            category = "image"
            intInput("width", default = 512, min = 1, max = 16384, step = 1)
            intInput("height", default = 512, min = 1, max = 16384, step = 1)
            intInput("batch_size", default = 1, min = 1, max = 64)
            intInput("color", default = 0, min = 0, max = 0xFFFFFF)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val w = inp.int("width", 512).toLong()
                val h = inp.int("height", 512).toLong()
                val b = inp.int("batch_size", 1).toLong()
                val c = inp.int("color", 0)
                val r = ((c ushr 16) and 0xFF) / 255.0
                val g = ((c ushr 8) and 0xFF) / 255.0
                val bl = (c and 0xFF) / 255.0
                val out = untrackedScope {
                    tensorScope {
                        val tr = Tensor.full(longArrayOf(b, h, w, 1), r)
                        val tg = Tensor.full(longArrayOf(b, h, w, 1), g)
                        val tb = Tensor.full(longArrayOf(b, h, w, 1), bl)
                        Tensor.cat(listOf(tr, tg, tb), dim = 3)
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageFromBatch") {
            displayName = "ImageFromBatch"
            category = "image/batch"
            input("image", "IMAGE")
            intInput("batch_index", default = 0, min = 0, max = 63)
            intInput("length", default = 1, min = 1, max = 64)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val total = img.tensor.size(0)
                val start = inp.int("batch_index", 0).toLong().coerceIn(0L, (total - 1).coerceAtLeast(0L))
                val end = min(total, start + inp.int("length", 1).toLong().coerceAtLeast(1L))
                val out = untrackedScope { img.tensor.slice(0, start, end).contiguous() }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        // ==================== MASK ====================
        quirkyNode("SolidMask") {
            displayName = "SolidMask"
            category = "mask"
            floatInput("value", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            intInput("width", default = 512, min = 1, max = 16384, step = 1)
            intInput("height", default = 512, min = 1, max = 16384, step = 1)
            output("MASK", "MASK")
            execute { inp ->
                val v = inp.double("value", 1.0)
                val w = inp.int("width", 512).toLong()
                val h = inp.int("height", 512).toLong()
                val out = untrackedScope { Tensor.full(longArrayOf(1, h, w), v) }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("InvertMask") {
            displayName = "InvertMask"
            category = "mask"
            input("mask", "MASK")
            output("MASK", "MASK")
            execute { inp ->
                val m = inp.require<Tensor>("mask")
                val out = untrackedScope { (m * -1.0 + 1.0).clamp(0.0, 1.0) }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("MaskToImage") {
            displayName = "Convert Mask to Image"
            category = "mask"
            input("mask", "MASK")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val m = inp.require<Tensor>("mask")
                val out = untrackedScope {
                    tensorScope {
                        val m3 = if (m.ndim == 2) m.unsqueeze(0) else m
                        val c1 = m3.unsqueeze(3)
                        Tensor.cat(listOf(c1, c1, c1), dim = 3).clamp(0.0, 1.0)
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageToMask") {
            displayName = "Convert Image to Mask"
            category = "mask"
            input("image", "IMAGE")
            comboInput("channel", listOf("red", "green", "blue", "alpha"), default = "red")
            output("MASK", "MASK")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val ch = when (inp.string("channel", "red")) {
                    "green" -> 1L
                    "blue" -> 2L
                    "alpha" -> 3L
                    else -> 0L
                }
                val out = untrackedScope {
                    val idx = min(ch, img.tensor.size(3) - 1)
                    img.tensor.select(3, idx).contiguous().clamp(0.0, 1.0)
                }
                NodeResult(listOf(out))
            }
        },

        quirkyNode("LoadImageMask") {
            displayName = "Load Image (as Mask)"
            category = "mask"
            comboInput("image") { FolderPaths.listInputImages().ifEmpty { listOf("none") } }
            comboInput("channel", listOf("alpha", "red", "green", "blue"), default = "alpha")
            output("MASK", "MASK")
            isChanged { inp ->
                val name = inp.string("image")
                val file = FolderPaths.resolveAnnotatedImageFile(name)
                    ?: java.io.File(FolderPaths.inputDir, name).takeIf { it.isFile }
                    ?: java.io.File(name)
                if (file.isFile) "${file.canonicalPath}:${file.lastModified()}:${file.length()}:${inp.string("channel")}" else "missing:$name"
            }
            execute { inp ->
                val name = inp.string("image")
                val channel = inp.string("channel", "alpha")
                val file = FolderPaths.resolveAnnotatedImageFile(name)
                    ?: java.io.File(FolderPaths.inputDir, name).takeIf { it.isFile }
                    ?: java.io.File(name)
                require(file.isFile) { "Input mask image not found: $name" }
                val bi = javax.imageio.ImageIO.read(file) ?: error("Could not decode image: ${file.absolutePath}")
                val mask = untrackedScope { ImageCodec.extractChannelMask(bi, channel) }
                NodeResult(listOf(mask))
            }
        },

        // ==================== PRIMITIVES & STRING UTILITIES ====================
        quirkyNode("PrimitiveInt") {
            displayName = "Int"
            category = "utils/primitive"
            intInput("value", default = 0, min = Long.MIN_VALUE / 2, max = Long.MAX_VALUE / 2)
            output("INT", "INT")
            execute { inp -> NodeResult(listOf(inp.long("value", 0L))) }
        },

        quirkyNode("PrimitiveFloat") {
            displayName = "Float"
            category = "utils/primitive"
            floatInput("value", default = 0.0, min = -1e9, max = 1e9, step = 0.01)
            output("FLOAT", "FLOAT")
            execute { inp -> NodeResult(listOf(inp.double("value", 0.0))) }
        },

        quirkyNode("PrimitiveString") {
            displayName = "String"
            category = "utils/primitive"
            stringInput("value", default = "", multiline = true)
            output("STRING", "STRING")
            execute { inp -> NodeResult(listOf(inp.string("value", ""))) }
        },

        quirkyNode("StringConcatenate") {
            displayName = "String Concatenate"
            category = "utils/string"
            stringInput("string_a", default = "", multiline = false)
            stringInput("string_b", default = "", multiline = false)
            stringInput("delimiter", default = ", ", multiline = false)
            output("STRING", "STRING")
            execute { inp ->
                val a = inp.string("string_a", "")
                val b = inp.string("string_b", "")
                val delim = inp.string("delimiter", ", ")
                val out = listOf(a, b).filter { it.isNotEmpty() }.joinToString(delim)
                NodeResult(listOf(out))
            }
        },
    )
}
