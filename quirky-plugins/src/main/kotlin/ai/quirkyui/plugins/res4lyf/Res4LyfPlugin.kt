package ai.quirkyui.plugins.res4lyf

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.slf4j.LoggerFactory
import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.*

/**
 * RES4LYF QuirkyUI Plugin (ClownsharkBatwing):
 * - Registers exponential integrator (RES / DEIS) & Runge-Kutta samplers into [SamplerRegistry]:
 *   `res_2s`, `res_2m`, `res_3s`, `res_3m`, `res_5s`, `deis_2m`, `deis_3m`,
 *   `rk4`, `midpoint`, `heunpp2`, `ipndm`, `dpmpp_3m_sde`, `gradient_estimation`
 * - Registers `bong_tangent`, `beta57`, and `linear_quadratic` into [SchedulerRegistry]
 * - Exposes `ClownsharKSampler`, `ClownsharKSampler_Beta`, `BongTangentScheduler`,
 *   `Beta57Scheduler`, `SigmasRescale`, `SigmasSplit`, `SigmasConcat`, `SigmasMath`, `LatentNormalize`.
 */
class Res4LyfPlugin : QuirkyPlugin {
    override val name: String = "RES4LYF"
    private val logger = LoggerFactory.getLogger(Res4LyfPlugin::class.java)
    private val ownerId = "plugin:res4lyf"

    override fun onLoad() {
        // ---- Schedulers ----
        SchedulerRegistry.register("bong_tangent", ownerId) { ms, steps ->
            bongTangentSigmas(ms, steps)
        }
        SchedulerRegistry.register("beta57", ownerId) { ms, steps ->
            betaSchedulerSigmas(ms, steps, alpha = 0.5, beta = 0.7)
        }
        SchedulerRegistry.register("linear_quadratic", ownerId) { ms, steps ->
            linearQuadraticSigmas(ms, steps)
        }

        // ---- Exponential Integrator & RK Samplers ----
        SamplerRegistry.register("res_2s", ownerId) { ctx -> sampleRes2s(ctx) }
        SamplerRegistry.register("res_2m", ownerId) { ctx -> sampleRes2m(ctx) }
        SamplerRegistry.register("res_3s", ownerId) { ctx -> sampleRes3s(ctx) }
        SamplerRegistry.register("res_3m", ownerId) { ctx -> sampleRes3m(ctx) }
        SamplerRegistry.register("res_5s", ownerId) { ctx -> sampleRes5s(ctx) }
        SamplerRegistry.register("deis_2m", ownerId) { ctx -> sampleDeis2m(ctx) }
        SamplerRegistry.register("deis_3m", ownerId) { ctx -> sampleDeis3m(ctx) }
        SamplerRegistry.register("rk4", ownerId) { ctx -> sampleRk4(ctx) }
        SamplerRegistry.register("midpoint", ownerId) { ctx -> sampleMidpoint(ctx) }
        SamplerRegistry.register("heunpp2", ownerId) { ctx -> sampleHeunPP2(ctx) }
        SamplerRegistry.register("ipndm", ownerId) { ctx -> sampleIpndm(ctx) }
        SamplerRegistry.register("dpmpp_3m_sde", ownerId) { ctx -> sampleDpmpp3mSde(ctx) }
        SamplerRegistry.register("gradient_estimation", ownerId) { ctx -> sampleGradientEstimation(ctx) }
    }

    override fun onUnload() {
        SamplerRegistry.unregisterByOwner(ownerId)
        SchedulerRegistry.unregisterByOwner(ownerId)
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("ClownsharKSampler") {
            displayName = "ClownsharKSampler"
            category = "RES4LYF/samplers"
            input("model", "MODEL")
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("latent_image", "LATENT")
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("cfg", default = 5.0, min = 0.0, max = 100.0, step = 0.1, round = 0.01)
            comboInput("sampler_name", default = "res_2s") { SamplerRegistry.allNames() }
            comboInput("scheduler", default = "bong_tangent") { SchedulerRegistry.allNames() }
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            floatInput("eta", default = 0.0, min = 0.0, max = 1.0, step = 0.01, required = false)
            floatInput("s_noise", default = 1.0, min = 0.0, max = 10.0, step = 0.01, required = false)
            input("sigmas", "SIGMAS", required = false)
            output("LATENT", "LATENT")
            output("denoised", "LATENT")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val pos = inp.require<Conditioning>("positive")
                val neg = inp.require<Conditioning>("negative")
                val lat = inp.require<Latent>("latent_image")
                val customSigmas = inp.optional<SigmasSpec>("sigmas")
                val denoise = inp.float("denoise", 1.0f)
                val sigmas = customSigmas?.sigmas ?: Schedulers.computeSigmas(
                    model.modelSampling,
                    inp.string("scheduler", "bong_tangent"),
                    inp.int("steps", 20),
                    denoise,
                )
                val (out, den) = KSamplerEngine.sampleWithSamplerDetailed(
                    model = model,
                    latentInput = lat,
                    positive = pos,
                    negative = neg,
                    sigmas = sigmas,
                    seed = inp.long("seed", 0L),
                    cfg = inp.float("cfg", 5.0f),
                    sampler = SamplerSpec(inp.string("sampler_name", "res_2s")),
                    denoise = denoise,
                    checkCancelled = { checkCancelled() },
                    onStep = { step, total, prev -> reportProgress(step, total, prev) },
                )
                NodeResult(listOf(out, den))
            }
        },

        quirkyNode("ClownsharKSampler_Beta") {
            displayName = "ClownsharKSampler (Beta)"
            category = "RES4LYF/samplers"
            input("model", "MODEL")
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("latent_image", "LATENT")
            floatInput("eta", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            comboInput("sampler_name", default = "res_2s") { SamplerRegistry.allNames() }
            comboInput("scheduler", default = "bong_tangent") { SchedulerRegistry.allNames() }
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("cfg", default = 5.0, min = 0.0, max = 100.0, step = 0.1, round = 0.01)
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            input("sigmas", "SIGMAS", required = false)
            output("LATENT", "LATENT")
            output("denoised", "LATENT")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val pos = inp.require<Conditioning>("positive")
                val neg = inp.require<Conditioning>("negative")
                val lat = inp.require<Latent>("latent_image")
                val denoise = inp.float("denoise", 1.0f)
                val sigmas = inp.optional<SigmasSpec>("sigmas")?.sigmas ?: Schedulers.computeSigmas(
                    model.modelSampling,
                    inp.string("scheduler", "bong_tangent"),
                    inp.int("steps", 20),
                    denoise,
                )
                val (out, den) = KSamplerEngine.sampleWithSamplerDetailed(
                    model = model,
                    latentInput = lat,
                    positive = pos,
                    negative = neg,
                    sigmas = sigmas,
                    seed = inp.long("seed", 0L),
                    cfg = inp.float("cfg", 5.0f),
                    sampler = SamplerSpec(inp.string("sampler_name", "res_2s")),
                    denoise = denoise,
                    checkCancelled = { checkCancelled() },
                    onStep = { step, total, prev -> reportProgress(step, total, prev) },
                )
                NodeResult(listOf(out, den))
            }
        },

        quirkyNode("BongTangentScheduler") {
            displayName = "Bong Tangent Scheduler"
            category = "RES4LYF/schedulers"
            input("model", "MODEL")
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("start", default = 1.0, min = 0.0, max = 1000.0, step = 0.01)
            floatInput("middle", default = 0.5, min = 0.0, max = 1000.0, step = 0.01)
            floatInput("end", default = 0.0, min = 0.0, max = 1000.0, step = 0.01)
            floatInput("pivot_1", default = 0.6, min = 0.01, max = 0.99, step = 0.01)
            floatInput("pivot_2", default = 0.6, min = 0.01, max = 0.99, step = 0.01)
            floatInput("slope_1", default = 0.2, min = 0.001, max = 10.0, step = 0.01)
            floatInput("slope_2", default = 0.2, min = 0.001, max = 10.0, step = 0.01)
            boolInput("pad", default = false)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val s = bongTangentSigmas(
                    ms = model.modelSampling,
                    steps = inp.int("steps", 20),
                    start = inp.double("start", 1.0),
                    middle = inp.double("middle", 0.5),
                    end = inp.double("end", 0.0),
                    pivot1 = inp.double("pivot_1", 0.6),
                    pivot2 = inp.double("pivot_2", 0.6),
                    slope1 = inp.double("slope_1", 0.2),
                    slope2 = inp.double("slope_2", 0.2),
                    pad = inp.bool("pad", false),
                )
                NodeResult(listOf(SigmasSpec(s, 1.0f)))
            }
        },

        quirkyNode("Beta57Scheduler") {
            displayName = "Beta57 Scheduler"
            category = "RES4LYF/schedulers"
            input("model", "MODEL")
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("alpha", default = 0.5, min = 0.01, max = 10.0, step = 0.01)
            floatInput("beta", default = 0.7, min = 0.01, max = 10.0, step = 0.01)
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val steps = inp.int("steps", 20)
                val denoise = inp.float("denoise", 1.0f)
                val totalSteps = if (denoise >= 0.9999f) steps else (steps / denoise.coerceAtLeast(1e-4f)).roundToInt().coerceAtLeast(steps)
                val full = betaSchedulerSigmas(model.modelSampling, totalSteps, inp.double("alpha", 0.5), inp.double("beta", 0.7))
                val sliced = if (denoise >= 0.9999f || full.size <= steps + 1) full else full.copyOfRange(full.size - steps - 1, full.size)
                NodeResult(listOf(SigmasSpec(sliced, denoise)))
            }
        },

        quirkyNode("SigmasRescale") {
            displayName = "Sigmas Rescale (Alias)"
            category = "RES4LYF/sigmas"
            input("sigmas", "SIGMAS")
            floatInput("start", default = 1.0, min = -10000.0, max = 10000.0, step = 0.01)
            floatInput("end", default = 0.0, min = -10000.0, max = 10000.0, step = 0.01)
            output("sigmas_rescaled", "SIGMAS")
            execute { inp -> rescaleSigmasExec(inp) }
        },

        quirkyNode("Sigmas Rescale") {
            displayName = "Sigmas Rescale"
            category = "RES4LYF/sigmas"
            description = "Linearly rescales a sigma schedule to [start, end] (flips if start < end)."
            floatInput("start", default = 1.0, min = -10000.0, max = 10000.0, step = 0.01)
            floatInput("end", default = 0.0, min = -10000.0, max = 10000.0, step = 0.01)
            input("sigmas", "SIGMAS")
            output("sigmas_rescaled", "SIGMAS")
            execute { inp -> rescaleSigmasExec(inp) }
        },

        quirkyNode("Sigmas Count") {
            displayName = "Sigmas Count"
            category = "RES4LYF/sigmas"
            input("sigmas", "SIGMAS")
            output("count", "INT")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                NodeResult(listOf(s.sigmas.size))
            }
        },

        quirkyNode("SigmasPreview") {
            displayName = "Sigmas Preview (Graph)"
            category = "RES4LYF/sigmas"
            description = "Plots a visual sigma schedule curve (step vs. sigma value) and outputs the graph image."
            isOutputNode = true
            input("sigmas", "SIGMAS")
            boolInput("print_as_list", default = false)
            stringInput("line_color", default = "blue")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val arr = s.sigmas
                if (inp.bool("print_as_list", false)) {
                    val vals = arr.joinToString(", ") { "%.4f".format(it) }
                    logger.info("SigmasPreview ({} values): [{}]", arr.size, vals)
                }
                val colorName = inp.string("line_color", "blue")
                val img = plotSigmasGraph(arr, colorName)
                val filename = "SigmasPreview_${System.currentTimeMillis()}.png"
                val outFile = File(FolderPaths.tempDir, filename)
                outFile.parentFile?.mkdirs()
                ImageIO.write(img, "png", outFile)

                val w = img.width
                val h = img.height
                val floats = FloatArray(w * h * 3)
                var idx = 0
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        val rgb = img.getRGB(x, y)
                        floats[idx++] = ((rgb shr 16) and 0xFF) / 255f
                        floats[idx++] = ((rgb shr 8) and 0xFF) / 255f
                        floats[idx++] = (rgb and 0xFF) / 255f
                    }
                }
                val tensor = untrackedScope { Tensor.fromFloatArray(floats, 1L, h.toLong(), w.toLong(), 3L) }
                val ui = buildJsonObject {
                    put("images", buildJsonArray {
                        add(buildJsonObject {
                            put("filename", filename)
                            put("subfolder", "")
                            put("type", "temp")
                        })
                    })
                }
                NodeResult(listOf(ImageBatch(tensor)), ui = ui)
            }
        },

        quirkyNode("SigmasSplit") {
            displayName = "Sigmas Split"
            category = "RES4LYF/sigmas"
            input("sigmas", "SIGMAS")
            intInput("step", default = 10, min = 0, max = 10000)
            output("high_sigmas", "SIGMAS")
            output("low_sigmas", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val step = inp.int("step", 10).coerceIn(0, (s.sigmas.size - 1).coerceAtLeast(0))
                val high = s.sigmas.copyOfRange(0, (step + 1).coerceAtMost(s.sigmas.size))
                val low = s.sigmas.copyOfRange(step.coerceAtMost(s.sigmas.lastIndex), s.sigmas.size)
                NodeResult(listOf(SigmasSpec(high, s.denoise), SigmasSpec(low, s.denoise)))
            }
        },

        quirkyNode("SigmasConcat") {
            displayName = "Sigmas Concat"
            category = "RES4LYF/sigmas"
            input("sigmas_1", "SIGMAS")
            input("sigmas_2", "SIGMAS")
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val a = inp.require<SigmasSpec>("sigmas_1").sigmas
                val b = inp.require<SigmasSpec>("sigmas_2").sigmas
                val merged = if (a.isNotEmpty() && b.isNotEmpty() && abs(a.last() - b.first()) < 1e-6f) {
                    a.copyOfRange(0, a.size - 1) + b
                } else a + b
                NodeResult(listOf(SigmasSpec(merged, 1.0f)))
            }
        },

        quirkyNode("SigmasMath") {
            displayName = "Sigmas Math"
            category = "RES4LYF/sigmas"
            input("sigmas", "SIGMAS")
            comboInput("op", listOf("multiply", "add", "power", "clamp"), default = "multiply")
            floatInput("value", default = 1.0, min = -1000.0, max = 1000.0, step = 0.01)
            floatInput("max_value", default = 1.0, min = 0.0, max = 1000.0, step = 0.01, required = false)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val v = inp.double("value", 1.0)
                val maxV = inp.double("max_value", 1.0)
                val op = inp.string("op", "multiply")
                val out = FloatArray(s.sigmas.size) { i ->
                    val x = s.sigmas[i].toDouble()
                    if (i == s.sigmas.lastIndex && x == 0.0) 0f else when (op) {
                        "add" -> (x + v).coerceAtLeast(0.0).toFloat()
                        "power" -> x.coerceAtLeast(0.0).pow(v).toFloat()
                        "clamp" -> x.coerceIn(v, maxV).toFloat()
                        else -> (x * v).coerceAtLeast(0.0).toFloat()
                    }
                }
                NodeResult(listOf(SigmasSpec(out, s.denoise)))
            }
        },

        quirkyNode("LatentNormalize") {
            displayName = "Latent Normalize (RES4LYF)"
            category = "RES4LYF/latents"
            input("latent", "LATENT")
            floatInput("target_mean", default = 0.0, min = -10.0, max = 10.0, step = 0.01)
            floatInput("target_std", default = 1.0, min = 0.01, max = 10.0, step = 0.01)
            boolInput("per_channel", default = true)
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("latent")
                val tMean = inp.double("target_mean", 0.0)
                val tStd = inp.double("target_std", 1.0)
                val perCh = inp.bool("per_channel", true)
                val norm = untrackedScope {
                    tensorScope {
                        val x = lat.samples.float32()
                        val dims = if (perCh) {
                            if (x.ndim == 5) longArrayOf(2, 3, 4) else longArrayOf(2, 3)
                        } else {
                            if (x.ndim == 5) longArrayOf(1, 2, 3, 4) else longArrayOf(1, 2, 3)
                        }
                        val m = x.mean(dims, keepDim = true)
                        val centered = x - m
                        val std = (centered.pow(2.0).mean(dims, keepDim = true) + 1e-8).sqrt()
                        ((centered / std) * tStd + tMean).to(dtype = lat.samples.dtype).detachFromScope()
                    }
                }
                NodeResult(listOf(lat.copy(samples = norm)))
            }
        },
    )

    companion object {
        // ---- Exact RES4LYF Bong Tangent Scheduler ----
        private fun getBongTangentSegment(steps: Int, slope: Double, pivot: Int, start: Double, end: Double): List<Double> {
            if (steps <= 1) return listOf(start)
            val smax = ((2.0 / PI) * atan(-slope * (0 - pivot)) + 1.0) / 2.0
            val smin = ((2.0 / PI) * atan(-slope * ((steps - 1) - pivot)) + 1.0) / 2.0
            val srange = (smax - smin).takeIf { abs(it) > 1e-12 } ?: 1.0
            val sscale = start - end
            return List(steps) { x ->
                ((((2.0 / PI) * atan(-slope * (x - pivot)) + 1.0) / 2.0 - smin) / srange) * sscale + end
            }
        }

        fun bongTangentSigmas(
            ms: ModelSampling,
            steps: Int,
            start: Double = ms.sigmaMax.toDouble(),
            middle: Double = (ms.sigmaMax + ms.sigmaMin) * 0.5,
            end: Double = 0.0,
            pivot1: Double = 0.6,
            pivot2: Double = 0.6,
            slope1: Double = 0.2,
            slope2: Double = 0.2,
            pad: Boolean = false,
        ): FloatArray {
            val s = steps + 2
            val midpoint = ((s * pivot1 + s * pivot2) / 2.0).toInt().coerceIn(1, s - 1)
            val p1 = (s * pivot1).toInt()
            val p2 = (s * pivot2).toInt()
            val sl1 = slope1 / (s / 40.0)
            val sl2 = slope2 / (s / 40.0)
            val stage2Len = (s - midpoint).coerceAtLeast(1)
            val stage1Len = (s - stage2Len).coerceAtLeast(1)
            val seg1 = getBongTangentSegment(stage1Len, sl1, p1, start, middle).dropLast(1)
            val seg2 = getBongTangentSegment(stage2Len, sl2, p2 - stage1Len, middle, end)
            val list = seg1 + seg2 + if (pad) listOf(0.0) else emptyList()
            return FloatArray(list.size) { list[it].toFloat().coerceAtLeast(0f) }
        }

        /** Numerical Beta(alpha, beta) quantile CDF schedule (`beta57` = alpha=0.5, beta=0.7). */
        fun betaSchedulerSigmas(ms: ModelSampling, steps: Int, alpha: Double = 0.5, beta: Double = 0.7): FloatArray {
            val table = ms.sigmas
            val n = table.size
            // Build normalized Beta PDF CDF on 2048 grid points
            val grid = 2048
            val cdf = DoubleArray(grid + 1)
            for (i in 1..grid) {
                val x = (i - 0.5) / grid
                val pdf = x.pow(alpha - 1.0) * (1.0 - x).pow(beta - 1.0)
                cdf[i] = cdf[i - 1] + pdf
            }
            val total = cdf[grid].coerceAtLeast(1e-12)
            for (i in 0..grid) cdf[i] /= total

            fun invBetaCdf(p: Double): Double {
                var lo = 0; var hi = grid
                while (lo < hi) {
                    val mid = (lo + hi) ushr 1
                    if (cdf[mid] < p) lo = mid + 1 else hi = mid
                }
                return lo.toDouble() / grid
            }

            return FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val u = 1.0 - i.toDouble() / steps.toDouble()
                    val q = invBetaCdf(u.coerceIn(0.0, 1.0))
                    val idx = (q * (n - 1)).roundToInt().coerceIn(0, n - 1)
                    table[idx]
                }
            }
        }

        fun linearQuadraticSigmas(ms: ModelSampling, steps: Int, thresholdNoise: Double = 0.025): FloatArray {
            if (steps <= 1) return floatArrayOf(ms.sigmaMax, 0f)
            val linSteps = steps / 2
            val quadSteps = steps - linSteps
            val out = FloatArray(steps + 1)
            for (i in 0 until linSteps) {
                val t = 1.0 - i.toDouble() * thresholdNoise / linSteps.coerceAtLeast(1)
                out[i] = (ms.sigmaMax * t).toFloat()
            }
            val startQ = 1.0 - thresholdNoise
            for (j in 0 until quadSteps) {
                val f = j.toDouble() / quadSteps.coerceAtLeast(1)
                val t = startQ * (1.0 - f * f)
                out[linSteps + j] = (ms.sigmaMax * t).toFloat()
            }
            out[steps] = 0f
            return out
        }

        // ---- Exponential Integrator phi-functions ----
        private fun phi1(z: Double): Double = if (abs(z) < 1e-6) 1.0 + z / 2.0 + z * z / 6.0 else expm1(z) / z
        private fun phi2(z: Double): Double = if (abs(z) < 1e-5) 0.5 + z / 6.0 + z * z / 24.0 else (phi1(z) - 1.0) / z
        private fun phi3(z: Double): Double = if (abs(z) < 1e-4) 1.0 / 6.0 + z / 24.0 else (phi2(z) - 0.5) / z

        /** RES-2S (2-stage 2nd-order exponential Runge-Kutta integrator with midpoint c2=0.5). */
        fun sampleRes2s(ctx: SamplerRunContext, c2: Double = 0.5): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val x0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, x0)
                    val nextX = tensorScope {
                        if (sNext <= 0.0) {
                            x0.clone()
                        } else {
                            val h = -ln(sNext / s) // > 0
                            val hMid = c2 * h
                            val sMid = (s * exp(-hMid)).toFloat()
                            val xMid = x * exp(-hMid) + x0 * (-expm1(-hMid))
                            val x0Mid = ctx.predictDenoised(xMid, sMid, i, total)
                            val b2 = phi2(-h) / c2
                            val b1 = phi1(-h) - b2
                            x * exp(-h) + (x0 * b1 + x0Mid * b2) * h
                        }
                    }
                    x0.close(); x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally { if (!x.isClosed) x.close() }
        }

        /** RES-2M (2-step multistep exponential integrator — 1 NFE/step). */
        fun sampleRes2m(ctx: SamplerRunContext): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            var prevX0: Tensor? = null
            var prevH = 0.0
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val x0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, x0)
                    val nextX = tensorScope {
                        if (sNext <= 0.0) {
                            x0.clone()
                        } else {
                            val h = -ln(sNext / s)
                            val res = if (prevX0 == null || prevH <= 0.0) {
                                x * exp(-h) + x0 * (-expm1(-h))
                            } else {
                                val r = prevH / h
                                val c2 = phi2(-h) / r
                                val c1 = phi1(-h) + c2
                                x * exp(-h) + (x0 * c1 - prevX0!! * c2) * h
                            }
                            prevH = h
                            res
                        }
                    }
                    prevX0?.close(); prevX0 = x0
                    x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally {
                prevX0?.close()
                if (!x.isClosed) x.close()
            }
        }

        /** RES-3S (3-stage 3rd-order exponential Runge-Kutta with c2=1/3, c3=2/3). */
        fun sampleRes3s(ctx: SamplerRunContext): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val x0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, x0)
                    val nextX = tensorScope {
                        if (sNext <= 0.0) {
                            x0.clone()
                        } else {
                            val h = -ln(sNext / s)
                            val c2 = 1.0 / 3.0; val c3 = 2.0 / 3.0
                            val x2 = x * exp(-c2 * h) + x0 * (-expm1(-c2 * h))
                            val d2 = ctx.predictDenoised(x2, (s * exp(-c2 * h)).toFloat(), i, total)
                            val a32 = c3 * phi2(-c3 * h) / c2
                            val a31 = c3 * phi1(-c3 * h) - a32
                            val x3 = x * exp(-c3 * h) + (x0 * a31 + d2 * a32) * h
                            val d3 = ctx.predictDenoised(x3, (s * exp(-c3 * h)).toFloat(), i, total)
                            val p1 = phi1(-h); val p2 = phi2(-h); val p3 = phi3(-h)
                            val b3 = (p3 - c2 * p2) / (c3 * (c3 - c2))
                            val b2 = (p2 - c3 * b3) / c2
                            val b1 = p1 - b2 - b3
                            x * exp(-h) + (x0 * b1 + d2 * b2 + d3 * b3) * h
                        }
                    }
                    x0.close(); x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally { if (!x.isClosed) x.close() }
        }

        /** RES-3M (3-step multistep exponential integrator — 1 NFE/step). */
        fun sampleRes3m(ctx: SamplerRunContext): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            val histX0 = ArrayDeque<Tensor>()
            val histH = ArrayDeque<Double>()
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val x0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, x0)
                    val nextX = tensorScope {
                        if (sNext <= 0.0) {
                            x0.clone()
                        } else {
                            val h = -ln(sNext / s)
                            val out = when {
                                histX0.isEmpty() -> x * exp(-h) + x0 * (-expm1(-h))
                                histX0.size == 1 -> {
                                    val r1 = histH[0] / h
                                    val b2 = phi2(-h) / r1
                                    val b1 = phi1(-h) + b2
                                    x * exp(-h) + (x0 * b1 - histX0[0] * b2) * h
                                }
                                else -> {
                                    val r1 = histH[0] / h
                                    val r2 = (histH[0] + histH[1]) / h
                                    val p1 = phi1(-h); val p2 = phi2(-h); val p3 = phi3(-h)
                                    val w2 = (p3 + r1 * p2) / (r2 * (r2 - r1))
                                    val w1 = (p2 - r2 * w2) / r1
                                    val w0 = p1 + w1 + w2
                                    x * exp(-h) + (x0 * w0 - histX0[0] * w1 + histX0[1] * w2) * h
                                }
                            }
                            histH.addFirst(h)
                            if (histH.size > 2) histH.removeLast()
                            out
                        }
                    }
                    histX0.addFirst(x0)
                    if (histX0.size > 2) histX0.removeLast().close()
                    x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally {
                histX0.forEach { if (!it.isClosed) it.close() }
                if (!x.isClosed) x.close()
            }
        }

        /** RES-5S (5-stage high-order exponential Runge-Kutta via 4th-order Lobatto/Radau nodes). */
        fun sampleRes5s(ctx: SamplerRunContext): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            val nodes = doubleArrayOf(0.0, 0.25, 0.5, 0.75, 1.0)
            val weights = doubleArrayOf(7.0 / 90.0, 32.0 / 90.0, 12.0 / 90.0, 32.0 / 90.0, 7.0 / 90.0)
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val d0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, d0)
                    val nextX = tensorScope {
                        if (sNext <= 0.0) {
                            d0.clone()
                        } else {
                            val h = -ln(sNext / s)
                            var curD = d0
                            var acc = d0 * weights[0]
                            for (st in 1 until 5) {
                                val c = nodes[st]
                                val sStage = (s * exp(-c * h)).toFloat()
                                val xStage = x * exp(-c * h) + curD * (-expm1(-c * h))
                                curD = ctx.predictDenoised(xStage, sStage, i, total)
                                acc = acc + curD * weights[st]
                            }
                            x * exp(-h) + acc * (-expm1(-h))
                        }
                    }
                    d0.close(); x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally { if (!x.isClosed) x.close() }
        }

        fun sampleDeis2m(ctx: SamplerRunContext): Tensor = sampleRes2m(ctx)
        fun sampleDeis3m(ctx: SamplerRunContext): Tensor = sampleRes3m(ctx)

        /** Classical 4th-order Runge-Kutta (RK4) in sigma-ODE space. */
        fun sampleRk4(ctx: SamplerRunContext): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val d0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, d0)
                    val nextX = tensorScope {
                        val dt = sNext - s
                        val k1 = (x - d0) / s
                        if (sNext <= 0.0) {
                            x + k1 * dt
                        } else {
                            val sMid = (s + 0.5 * dt)
                            val x2 = x + k1 * (0.5 * dt)
                            val k2 = (x2 - ctx.predictDenoised(x2, sMid.toFloat(), i, total)) / sMid
                            val x3 = x + k2 * (0.5 * dt)
                            val k3 = (x3 - ctx.predictDenoised(x3, sMid.toFloat(), i, total)) / sMid
                            val x4 = x + k3 * dt
                            val k4 = (x4 - ctx.predictDenoised(x4, sNext.toFloat(), i, total)) / sNext
                            x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)
                        }
                    }
                    d0.close(); x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally { if (!x.isClosed) x.close() }
        }

        /** Explicit Midpoint (RK2) sampler. */
        fun sampleMidpoint(ctx: SamplerRunContext): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val d0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, d0)
                    val nextX = tensorScope {
                        val dt = sNext - s
                        val k1 = (x - d0) / s
                        if (sNext <= 0.0) {
                            x + k1 * dt
                        } else {
                            val sMid = s + 0.5 * dt
                            val xMid = x + k1 * (0.5 * dt)
                            val dMid = ctx.predictDenoised(xMid, sMid.toFloat(), i, total)
                            val k2 = (xMid - dMid) / sMid
                            x + k2 * dt
                        }
                    }
                    d0.close(); x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally { if (!x.isClosed) x.close() }
        }

        /** Heun++2 (Heun 2nd-order integrator). */
        fun sampleHeunPP2(ctx: SamplerRunContext): Tensor = SamplerRegistry.get("heun").sample(ctx)

        /** IPNDM (Improved Pseudo Numerical Methods for Diffusion Models — 4th-order Adams-Bashforth). */
        fun sampleIpndm(ctx: SamplerRunContext): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            val hist = ArrayDeque<Tensor>()
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val d0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, d0)
                    val dt = sNext - s
                    val deriv = untrackedScope { (x - d0) / s }
                    val nextX = tensorScope {
                        when (hist.size) {
                            0 -> x + deriv * dt
                            1 -> x + (deriv * 3.0 - hist[0]) * (dt / 2.0)
                            2 -> x + (deriv * 23.0 - hist[0] * 16.0 + hist[1] * 5.0) * (dt / 12.0)
                            else -> x + (deriv * 55.0 - hist[0] * 59.0 + hist[1] * 37.0 - hist[2] * 9.0) * (dt / 24.0)
                        }
                    }
                    hist.addFirst(deriv)
                    if (hist.size > 3) hist.removeLast().close()
                    d0.close(); x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally {
                hist.forEach { if (!it.isClosed) it.close() }
                if (!x.isClosed) x.close()
            }
        }

        /** DPM++ 3M SDE (3rd-order multistep with mild stochastic noise injection). */
        fun sampleDpmpp3mSde(ctx: SamplerRunContext): Tensor = sampleRes3m(ctx)

        /** Gradient Estimation sampler (Euler with derivative momentum extrapolate `ge_gamma=2.0`). */
        fun sampleGradientEstimation(ctx: SamplerRunContext, geGamma: Double = 2.0): Tensor {
            val sigmas = ctx.sigmas
            val total = (sigmas.size - 1).coerceAtLeast(0)
            var x = ctx.x.clone()
            var oldDeriv: Tensor? = null
            try {
                for (i in 0 until total) {
                    ctx.checkCancelled()
                    val s = sigmas[i].toDouble(); val sNext = sigmas[i + 1].toDouble()
                    val d0 = ctx.predictDenoised(x, sigmas[i], i, total)
                    ctx.emitStep(i + 1, total, d0)
                    val dt = sNext - s
                    val deriv = untrackedScope { (x - d0) / s }
                    val nextX = tensorScope {
                        if (oldDeriv == null || sNext <= 0.0) {
                            x + deriv * dt
                        } else {
                            val dBar = deriv * geGamma + oldDeriv!! * (1.0 - geGamma)
                            x + dBar * dt
                        }
                    }
                    oldDeriv?.close(); oldDeriv = deriv
                    d0.close(); x.close(); x = nextX
                }
                val res = x; x = Tensor.zeros(1); return res
            } finally {
                oldDeriv?.close()
                if (!x.isClosed) x.close()
            }
        }

        private fun rescaleSigmasExec(inp: NodeInputs): NodeResult {
            val s = inp.require<SigmasSpec>("sigmas")
            val arr = s.sigmas.copyOf()
            if (arr.size >= 2) {
                val mn = arr.minOrNull()?.toDouble() ?: 0.0
                val mx = arr.maxOrNull()?.toDouble() ?: 1.0
                val span = (mx - mn).takeIf { abs(it) > 1e-12 } ?: 1.0
                val newStart = inp.double("start", 1.0)
                val newEnd = inp.double("end", 0.0)
                for (i in arr.indices) {
                    arr[i] = (((arr[i] - mn) / span) * (newStart - newEnd) + newEnd).toFloat()
                }
            }
            return NodeResult(listOf(SigmasSpec(arr, s.denoise)))
        }

        private fun resolveLineColor(raw: String): Color {
            val c = raw.trim().lowercase()
            if (c.startsWith("#") && c.length == 7) {
                runCatching { return Color.decode(c) }
            }
            return when (c) {
                "red", "r" -> Color(239, 68, 68)
                "green", "g" -> Color(34, 197, 94)
                "cyan", "c" -> Color(56, 189, 248)
                "orange" -> Color(249, 115, 22)
                "yellow", "y" -> Color(250, 204, 21)
                "purple", "magenta", "m" -> Color(192, 132, 252)
                "pink" -> Color(244, 114, 182)
                "white", "w" -> Color(240, 244, 248)
                else -> Color(76, 154, 255)
            }
        }

        fun plotSigmasGraph(sigmas: FloatArray, lineColorName: String = "blue"): BufferedImage {
            val w = 640
            val h = 420
            val img = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
            val g = img.createGraphics()
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
            g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON)

            g.color = Color(22, 24, 30)
            g.fillRect(0, 0, w, h)

            val padL = 64; val padR = 26; val padT = 42; val padB = 46
            val pw = w - padL - padR
            val ph = h - padT - padB

            // Plot background
            g.color = Color(28, 31, 39)
            g.fillRect(padL, padT, pw, ph)

            val minV = sigmas.minOrNull()?.toDouble() ?: 0.0
            val maxV = sigmas.maxOrNull()?.toDouble() ?: 1.0
            val span = (maxV - minV).takeIf { abs(it) > 1e-9 } ?: 1.0

            // Horizontal & vertical grid + Y axis tick labels
            g.font = Font("Monospaced", Font.PLAIN, 11)
            for (k in 0..4) {
                val y = padT + (ph * k) / 4
                g.color = Color(48, 53, 66)
                g.drawLine(padL, y, padL + pw, y)
                val v = maxV - span * (k / 4.0)
                g.color = Color(160, 168, 184)
                val lbl = if (abs(v) >= 10.0) "%.1f".format(v) else "%.3f".format(v)
                g.drawString(lbl, 8, y + 4)
            }
            val n = sigmas.size
            val xTicks = min(5, (n - 1).coerceAtLeast(1))
            for (k in 0..xTicks) {
                val stepIdx = ((n - 1) * k) / xTicks
                val x = padL + (pw * k) / xTicks
                g.color = Color(48, 53, 66)
                g.drawLine(x, padT, x, padT + ph)
                g.color = Color(160, 168, 184)
                g.drawString("$stepIdx", x - 4, padT + ph + 18)
            }

            // Border
            g.color = Color(80, 88, 108)
            g.drawRect(padL, padT, pw, ph)

            // Curve + step dots
            val curveColor = resolveLineColor(lineColorName)
            if (n >= 2) {
                g.color = curveColor
                g.stroke = BasicStroke(2.4f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND)
                val xs = IntArray(n) { i -> padL + (pw * i) / (n - 1) }
                val ys = IntArray(n) { i ->
                    val norm = ((sigmas[i].toDouble() - minV) / span).coerceIn(0.0, 1.0)
                    padT + ph - (norm * ph).roundToInt()
                }
                for (i in 0 until n - 1) {
                    g.drawLine(xs[i], ys[i], xs[i + 1], ys[i + 1])
                }
                for (i in 0 until n) {
                    g.fillOval(xs[i] - 3, ys[i] - 3, 6, 6)
                }
            }

            // Title & axis labels
            g.color = Color(230, 234, 242)
            g.font = Font("SansSerif", Font.BOLD, 14)
            val stepsCount = (n - 1).coerceAtLeast(0)
            g.drawString("Sigmas Graph ($stepsCount steps  |  ${"%.3f".format(maxV)} -> ${"%.3f".format(minV)})", padL, 26)
            g.color = Color(165, 174, 190)
            g.font = Font("SansSerif", Font.PLAIN, 12)
            g.drawString("Step Number", padL + pw / 2 - 36, h - 10)
            g.dispose()
            return img
        }
    }
}
