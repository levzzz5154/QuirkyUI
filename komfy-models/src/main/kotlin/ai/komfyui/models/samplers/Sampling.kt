package ai.komfyui.models.samplers

import ai.komfyui.core.Conditioning
import ai.komfyui.core.ConditioningEntry
import ai.komfyui.core.KomfyRuntimeSettings
import ai.komfyui.core.Latent
import ai.komfyui.core.LatentPreviewMode
import ai.komfyui.torch.*
import java.awt.image.BufferedImage
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.math.*

/**
 * Modular custom sampling payloads used by `SamplerCustomAdvanced`, `DetailDaemon`,
 * `AdaptiveSamplerCustom`, `RES4LYF`, etc.
 */
data class NoiseSpec(val seed: Long, val enabled: Boolean = true)

fun interface SamplerImpl {
    fun sample(ctx: SamplerRunContext): Tensor
}

data class SamplerSpec(
    val samplerName: String,
    val customSampler: SamplerImpl? = null,
) {
    fun resolve(): SamplerImpl = customSampler ?: SamplerRegistry.get(samplerName)
}

data class SigmasSpec(val sigmas: FloatArray, val denoise: Float = 1.0f) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SigmasSpec) return false
        return denoise == other.denoise && sigmas.contentEquals(other.sigmas)
    }

    override fun hashCode(): Int = 31 * sigmas.contentHashCode() + denoise.hashCode()
}

data class GuiderSpec(
    val model: DiffusionModel,
    val positive: Conditioning,
    val negative: Conditioning? = null,
    val cfg: Float = 1.0f,
)

/**
 * Runtime context passed to every [SamplerImpl] (built-in and extension samplers).
 */
class SamplerRunContext(
    val model: DiffusionModel,
    val x: Tensor,
    val sigmas: FloatArray,
    val seed: Long,
    val device: Device,
    val checkCancelled: () -> Unit,
    private val predictFn: (curX: Tensor, sigma: Float, stepIndex: Int, totalSteps: Int) -> Tensor,
    private val emitStepFn: (step: Int, total: Int, denoised: Tensor) -> Unit,
    val cfgScale: Float = 1.0f,
) {
    val totalSteps: Int get() = (sigmas.size - 1).coerceAtLeast(0)

    fun predictDenoised(curX: Tensor, sigma: Float, stepIndex: Int = 0, totalSteps: Int = this.totalSteps.coerceAtLeast(1)): Tensor =
        predictFn(curX, sigma, stepIndex, totalSteps)

    fun emitStep(step: Int, total: Int, denoised: Tensor) = emitStepFn(step, total, denoised)

    fun copyWith(
        x: Tensor = this.x,
        sigmas: FloatArray = this.sigmas,
        predictFn: (curX: Tensor, sigma: Float, stepIndex: Int, totalSteps: Int) -> Tensor = this.predictFn,
        emitStepFn: (step: Int, total: Int, denoised: Tensor) -> Unit = this.emitStepFn,
        cfgScale: Float = this.cfgScale,
    ): SamplerRunContext = SamplerRunContext(
        model = model,
        x = x,
        sigmas = sigmas,
        seed = seed,
        device = device,
        checkCancelled = checkCancelled,
        predictFn = predictFn,
        emitStepFn = emitStepFn,
        cfgScale = cfgScale,
    )

    /** Wraps the model-evaluation sigma (used by DetailDaemonSampler & LyingSigmaSampler). */
    fun withModelSigmaTransform(transform: (sigma: Float, stepIndex: Int, totalSteps: Int) -> Float): SamplerRunContext =
        copyWith(predictFn = { curX, sigma, stepIdx, total ->
            predictFn(curX, transform(sigma, stepIdx, total), stepIdx, total)
        })
}

/**
 * Exact Kotlin port of ComfyUI `comfy/model_sampling.py` (`EPS`, `V_PREDICTION`, `ZSNR`, `CONST` / `DiscreteFlow`).
 */
interface ModelSampling {
    val sigmas: FloatArray
    val sigmaMin: Float get() = sigmas.first()
    val sigmaMax: Float get() = sigmas.last()

    fun timestep(sigma: Float): Float
    fun sigma(timestep: Float): Float
    fun calculateInput(sigma: Float, x: Tensor): Tensor
    fun calculateDenoised(sigma: Float, modelOutput: Tensor, modelInput: Tensor): Tensor
    fun noiseScaling(sigma: Float, noise: Tensor, latentImage: Tensor, maxDenoise: Boolean): Tensor
    fun inverseNoiseScaling(sigma: Float, latent: Tensor): Tensor = latent

    /** Converts progress `percent` in `[0, 1]` (0 = start/max noise, 1 = end/clean) to sigma. */
    fun percentToSigma(percent: Float): Float {
        if (percent <= 0f) return sigmaMax + 1e-4f
        if (percent >= 1f) return 0f
        val idx = ((1f - percent) * (sigmas.size - 1)).roundToInt().coerceIn(0, sigmas.size - 1)
        return sigmas[idx]
    }
}

enum class PredictionType { EPS, V_PREDICTION }

class ModelSamplingDiscrete(
    val predictionType: PredictionType = PredictionType.EPS,
    val zsnr: Boolean = false,
    linearStart: Double = 0.00085,
    linearEnd: Double = 0.012,
    timesteps: Int = 1000,
) : ModelSampling {
    override val sigmas: FloatArray
    private val logSigmas: FloatArray
    private val sigmaData = 1.0

    init {
        val sqrtStart = sqrt(linearStart)
        val sqrtEnd = sqrt(linearEnd)
        val alphasCumprod = DoubleArray(timesteps)
        var prod = 1.0
        for (i in 0 until timesteps) {
            val t = i.toDouble() / (timesteps - 1)
            val beta = (sqrtStart + t * (sqrtEnd - sqrtStart)).pow(2.0)
            prod *= (1.0 - beta)
            alphasCumprod[i] = prod
        }
        var rawSigmas = DoubleArray(timesteps) { i ->
            sqrt((1.0 - alphasCumprod[i]) / alphasCumprod[i])
        }
        if (zsnr) {
            rawSigmas = rescaleZeroTerminalSnr(rawSigmas)
        }
        sigmas = FloatArray(timesteps) { rawSigmas[it].toFloat() }
        logSigmas = FloatArray(timesteps) { ln(rawSigmas[it]).toFloat() }
    }

    private fun rescaleZeroTerminalSnr(s: DoubleArray): DoubleArray {
        val n = s.size
        val sqrtAlpha = DoubleArray(n) { i -> sqrt(1.0 / (s[i] * s[i] + 1.0)) }
        val a0 = sqrtAlpha[0]
        val aT = sqrtAlpha[n - 1]
        val out = DoubleArray(n)
        for (i in 0 until n) {
            val shifted = (sqrtAlpha[i] - aT) * (a0 / (a0 - aT))
            val alphaBar = if (i == n - 1) 4.8973451890853435e-08 else shifted * shifted
            out[i] = sqrt((1.0 - alphaBar) / alphaBar)
        }
        return out
    }

    override fun timestep(sigma: Float): Float {
        val ls = ln(sigma.coerceAtLeast(1e-8f))
        var bestIdx = 0
        var bestDist = Float.MAX_VALUE
        for (i in logSigmas.indices) {
            val d = abs(ls - logSigmas[i])
            if (d < bestDist) {
                bestDist = d
                bestIdx = i
            }
        }
        return bestIdx.toFloat()
    }

    override fun sigma(timestep: Float): Float {
        val t = timestep.coerceIn(0f, (sigmas.size - 1).toFloat())
        val lo = floor(t).toInt()
        val hi = ceil(t).toInt()
        val w = t - lo
        val logS = (1f - w) * logSigmas[lo] + w * logSigmas[hi]
        return exp(logS)
    }

    override fun calculateInput(sigma: Float, x: Tensor): Tensor {
        val denom = sqrt(sigma.toDouble().pow(2.0) + sigmaData * sigmaData)
        return x / denom
    }

    override fun calculateDenoised(sigma: Float, modelOutput: Tensor, modelInput: Tensor): Tensor {
        val s = sigma.toDouble()
        return when (predictionType) {
            PredictionType.EPS -> modelInput - modelOutput * s
            PredictionType.V_PREDICTION -> {
                val cSkip = sigmaData * sigmaData / (s * s + sigmaData * sigmaData)
                val cOut = s * sigmaData / sqrt(s * s + sigmaData * sigmaData)
                modelInput * cSkip - modelOutput * cOut
            }
        }
    }

    override fun noiseScaling(sigma: Float, noise: Tensor, latentImage: Tensor, maxDenoise: Boolean): Tensor {
        val scale = if (maxDenoise) sqrt(1.0 + sigma.toDouble().pow(2.0)) else sigma.toDouble()
        return noise * scale + latentImage
    }
}

/**
 * Exact ComfyUI `CONST` + `ModelSamplingDiscreteFlow` used by Anima (`shift=3.0, multiplier=1.0`),
 * Microraptor (`shift=4.0/2.0, multiplier=1000.0`), AuraFlow, Lumina2, SD3, Flux.
 */
class ModelSamplingDiscreteFlow(
    val shift: Float = 3.0f,
    val multiplier: Float = 1.0f,
    timesteps: Int = 1000,
) : ModelSampling {
    override val sigmas: FloatArray = FloatArray(timesteps) { i ->
        val t = (i + 1).toFloat() / timesteps.toFloat()
        timeSnrShift(shift, t)
    }

    override fun timestep(sigma: Float): Float = sigma * multiplier

    override fun sigma(timestep: Float): Float = timeSnrShift(shift, timestep / multiplier)

    override fun percentToSigma(percent: Float): Float {
        if (percent <= 0f) return 1.0f
        if (percent >= 1f) return 0.0f
        return timeSnrShift(shift, 1.0f - percent)
    }

    override fun calculateInput(sigma: Float, x: Tensor): Tensor = x

    override fun calculateDenoised(sigma: Float, modelOutput: Tensor, modelInput: Tensor): Tensor =
        modelInput - modelOutput * sigma.toDouble()

    override fun noiseScaling(sigma: Float, noise: Tensor, latentImage: Tensor, maxDenoise: Boolean): Tensor {
        val s = sigma.toDouble()
        return noise * s + latentImage * (1.0 - s)
    }

    override fun inverseNoiseScaling(sigma: Float, latent: Tensor): Tensor =
        latent / (1.0 - sigma.toDouble())

    companion object {
        fun timeSnrShift(alpha: Float, t: Float): Float {
            if (alpha == 1.0f) return t
            return alpha * t / (1.0f + (alpha - 1.0f) * t)
        }
    }
}

/**
 * Exact ComfyUI `CONST` + `ModelSamplingFlux` used by Krea 2 (`shift = 1.15`, `timesteps = 10000`) and Flux.
 */
class ModelSamplingFlux(
    val shift: Float = 1.15f,
    timesteps: Int = 10000,
) : ModelSampling {
    override val sigmas: FloatArray = FloatArray(timesteps) { i ->
        val t = (i + 1).toFloat() / timesteps.toFloat()
        fluxTimeShift(shift, 1.0f, t)
    }

    override fun timestep(sigma: Float): Float = sigma

    override fun sigma(timestep: Float): Float = fluxTimeShift(shift, 1.0f, timestep)

    override fun percentToSigma(percent: Float): Float {
        if (percent <= 0f) return 1f
        if (percent >= 1f) return 0f
        return fluxTimeShift(shift, 1.0f, 1f - percent)
    }

    override fun calculateInput(sigma: Float, x: Tensor): Tensor = x

    override fun calculateDenoised(sigma: Float, modelOutput: Tensor, modelInput: Tensor): Tensor =
        modelInput - modelOutput * sigma.toDouble()

    override fun noiseScaling(sigma: Float, noise: Tensor, latentImage: Tensor, maxDenoise: Boolean): Tensor {
        val s = sigma.toDouble()
        return noise * s + latentImage * (1.0 - s)
    }

    override fun inverseNoiseScaling(sigma: Float, latent: Tensor): Tensor =
        latent / (1.0 - sigma.toDouble())

    companion object {
        fun fluxTimeShift(mu: Float, sigma: Float, t: Float): Float {
            if (t <= 0f) return 0f
            if (t >= 1f) return 1f
            val eMu = exp(mu.toDouble())
            return (eMu / (eMu + (1.0 / t.toDouble() - 1.0).pow(sigma.toDouble()))).toFloat()
        }
    }
}

/**
 * Pluggable scheduler registry (built-ins + custom plugin schedulers like `bong_tangent`, `beta57`, `sigmoid_offset`).
 */
object SchedulerRegistry {
    data class Entry(
        val name: String,
        val owner: String,
        val fn: (ModelSampling, Int) -> FloatArray,
    )

    private val entries = CopyOnWriteArrayList<Entry>()

    init {
        registerBuiltin("normal") { sampling, steps ->
            val start = sampling.timestep(sampling.sigmaMax)
            val end = sampling.timestep(sampling.sigmaMin)
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val frac = if (steps == 1) 0f else i.toFloat() / (steps - 1)
                    sampling.sigma(start + (end - start) * frac)
                }
            }
        }
        registerBuiltin("karras") { sampling, steps ->
            val rho = 7.0
            val minInv = sampling.sigmaMin.toDouble().pow(1.0 / rho)
            val maxInv = sampling.sigmaMax.toDouble().pow(1.0 / rho)
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val ramp = if (steps == 1) 0.0 else i.toDouble() / (steps - 1)
                    (maxInv + ramp * (minInv - maxInv)).pow(rho).toFloat()
                }
            }
        }
        registerBuiltin("exponential") { sampling, steps ->
            val logMax = ln(sampling.sigmaMax.toDouble())
            val logMin = ln(sampling.sigmaMin.toDouble())
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val ramp = if (steps == 1) 0.0 else i.toDouble() / (steps - 1)
                    exp(logMax + ramp * (logMin - logMax)).toFloat()
                }
            }
        }
        registerBuiltin("sgm_uniform") { sampling, steps ->
            val start = sampling.timestep(sampling.sigmaMax)
            val end = sampling.timestep(sampling.sigmaMin)
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val t = start + (end - start) * (i.toFloat() / steps.toFloat())
                    sampling.sigma(t)
                }
            }
        }
        registerBuiltin("simple") { sampling, steps ->
            val table = sampling.sigmas
            val n = table.size
            val step = n.toFloat() / steps.toFloat()
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val idx = (n - 1 - (i * step).toInt()).coerceIn(0, n - 1)
                    table[idx]
                }
            }
        }
        registerBuiltin("ddim_uniform") { sampling, steps ->
            val table = sampling.sigmas
            val n = table.size
            val step = n / steps
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val idx = (n - 1 - i * step).coerceIn(0, n - 1)
                    table[idx]
                }
            }
        }
        registerBuiltin("beta") { sampling, steps ->
            val table = sampling.sigmas
            val n = table.size
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val u = 1.0 - i.toDouble() / steps.toDouble()
                    val warped = 0.5 - 0.5 * cos(PI * u)
                    val idx = ((warped * (n - 1)).roundToInt()).coerceIn(0, n - 1)
                    table[idx]
                }
            }
        }
    }

    private fun registerBuiltin(name: String, fn: (ModelSampling, Int) -> FloatArray) {
        entries.add(Entry(name, "builtin", fn))
    }

    fun register(name: String, owner: String = "custom", fn: (ModelSampling, Int) -> FloatArray) {
        entries.removeIf { it.name.equals(name, ignoreCase = true) }
        entries.add(Entry(name, owner, fn))
    }

    fun unregisterByOwner(owner: String) {
        entries.removeIf { it.owner == owner }
    }

    fun allNames(): List<String> = entries.map { it.name }

    fun computeFull(sampling: ModelSampling, name: String, steps: Int): FloatArray {
        val hit = entries.firstOrNull { it.name.equals(name, ignoreCase = true) }
            ?: entries.first()
        return hit.fn(sampling, steps)
    }
}

object Schedulers {
    val ALL_NAMES: List<String> get() = SchedulerRegistry.allNames()

    fun computeSigmas(sampling: ModelSampling, scheduler: String, steps: Int, denoise: Float = 1.0f): FloatArray {
        if (steps <= 0) return floatArrayOf()
        val totalSteps = if (denoise >= 0.9999f) steps else (steps.toFloat() / denoise.coerceAtLeast(1e-4f)).roundToInt().coerceAtLeast(steps)
        val full = SchedulerRegistry.computeFull(sampling, scheduler, totalSteps)
        return if (denoise >= 0.9999f || full.size <= steps + 1) {
            full
        } else {
            full.copyOfRange(full.size - steps - 1, full.size)
        }
    }
}

/**
 * Pluggable sampler registry (built-in Euler/Heun/DPM++/ER-SDE/LCM + extension samplers like RES4LYF `res_2s`/`res_2m`/`res_3s`/`rk4`).
 */
object SamplerRegistry {
    data class Entry(
        val name: String,
        val owner: String,
        val impl: SamplerImpl,
    )

    private val entries = CopyOnWriteArrayList<Entry>()

    init {
        registerBuiltin("euler") { ctx -> runStandardLoop(ctx, "euler") }
        registerBuiltin("euler_ancestral") { ctx -> runStandardLoop(ctx, "euler_ancestral") }
        registerBuiltin("heun") { ctx -> runStandardLoop(ctx, "heun") }
        registerBuiltin("dpmpp_2m") { ctx -> runStandardLoop(ctx, "dpmpp_2m") }
        registerBuiltin("dpmpp_2m_sde") { ctx -> runStandardLoop(ctx, "dpmpp_2m_sde") }
        registerBuiltin("dpmpp_sde") { ctx -> runStandardLoop(ctx, "dpmpp_sde") }
        registerBuiltin("er_sde") { ctx -> runStandardLoop(ctx, "er_sde") }
        registerBuiltin("lcm") { ctx -> runStandardLoop(ctx, "lcm") }
    }

    private fun registerBuiltin(name: String, impl: SamplerImpl) {
        entries.add(Entry(name, "builtin", impl))
    }

    fun register(name: String, owner: String = "custom", impl: SamplerImpl) {
        entries.removeIf { it.name.equals(name, ignoreCase = true) }
        entries.add(Entry(name, owner, impl))
    }

    fun unregisterByOwner(owner: String) {
        entries.removeIf { it.owner == owner }
    }

    fun allNames(): List<String> = entries.map { it.name }

    fun get(name: String): SamplerImpl =
        entries.firstOrNull { it.name.equals(name, ignoreCase = true) }?.impl
            ?: entries.first().impl

    private fun isConstFlow(sampling: ModelSampling): Boolean =
        sampling is ModelSamplingDiscreteFlow || sampling is ModelSamplingFlux

    private fun erSdeNoiseScaler(x: Double): Double = x * (exp(x.pow(0.3)) + 10.0)

    internal fun runStandardLoop(ctx: SamplerRunContext, samplerName: String): Tensor {
        val sampling = ctx.model.modelSampling
        val isErSde = samplerName.lowercase() == "er_sde"
        val effSigmas = ctx.sigmas.copyOf()
        val erLambdas = DoubleArray(effSigmas.size)
        if (isErSde && effSigmas.isNotEmpty()) {
            val constFlow = isConstFlow(sampling)
            if (constFlow && effSigmas[0] >= 1.0f) {
                effSigmas[0] = when (sampling) {
                    is ModelSamplingFlux -> sampling.percentToSigma(1e-4f)
                    is ModelSamplingDiscreteFlow -> ModelSamplingDiscreteFlow.timeSnrShift(sampling.shift, 1.0f - 1e-4f)
                    else -> 0.9999f
                }
            }
            for (k in effSigmas.indices) {
                val s = effSigmas[k].toDouble()
                erLambdas[k] = when {
                    s <= 0.0 -> 0.0
                    constFlow -> s / (1.0 - s).coerceAtLeast(1e-8)
                    else -> s
                }
            }
        }

        val totalSteps = (effSigmas.size - 1).coerceAtLeast(0)
        var x = ctx.x.clone()
        var oldDenoised: Tensor? = null
        var oldDenoisedD: Tensor? = null
        var lastH = 0.0
        var returned = false

        try {
            for (i in 0 until totalSteps) {
                ctx.checkCancelled()
                val sigma = effSigmas[i]
                val sigmaNext = effSigmas[i + 1]
                val denoised = ctx.predictDenoised(x, sigma, i, totalSteps)
                ctx.emitStep(i + 1, totalSteps, denoised)

                var nextDenoisedD: Tensor? = null
                val nextX = tensorScope {
                    when (samplerName.lowercase()) {
                        "er_sde" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val lamS = erLambdas[i]
                                val lamT = erLambdas[i + 1]
                                val alphaS = sigma.toDouble() / lamS
                                val alphaT = sigmaNext.toDouble() / lamT
                                val rAlpha = alphaT / alphaS
                                val scaleT = erSdeNoiseScaler(lamT)
                                val scaleS = erSdeNoiseScaler(lamS)
                                val r = scaleT / scaleS

                                var cur = x * (rAlpha * r) + denoised * (alphaT * (1.0 - r))

                                val stageUsed = min(3, i + 1)
                                if (stageUsed >= 2 && oldDenoised != null) {
                                    val dt = lamT - lamS
                                    val numPts = 200
                                    val lamStep = -dt / numPts.toDouble()
                                    var sumInv = 0.0
                                    var sumU = 0.0
                                    for (p in 0 until numPts) {
                                        val lamPos = lamT + p * lamStep
                                        val sc = erSdeNoiseScaler(lamPos)
                                        sumInv += 1.0 / sc
                                        sumU += (lamPos - lamS) / sc
                                    }
                                    val sInt = sumInv * lamStep
                                    val dDenoised = untrackedScope {
                                        tensorScope {
                                            (denoised - oldDenoised!!) / (lamS - erLambdas[i - 1])
                                        }
                                    }
                                    nextDenoisedD = dDenoised
                                    cur = cur + dDenoised * (alphaT * (dt + sInt * scaleT))

                                    if (stageUsed >= 3 && oldDenoisedD != null) {
                                        val sU = sumU * lamStep
                                        val denoisedU = (dDenoised - oldDenoisedD!!) / ((lamS - erLambdas[i - 2]) / 2.0)
                                        cur = cur + denoisedU * (alphaT * ((dt * dt) / 2.0 + sU * scaleT))
                                    }
                                }

                                val noiseVar = lamT * lamT - lamS * lamS * r * r
                                if (noiseVar > 0.0) {
                                    val stepNoise = Tensor.randn(x.shape, seed = ctx.seed + 3000L + i, dtype = DType.FLOAT32, device = Device.CPU).to(ctx.device)
                                    cur = cur + stepNoise * (alphaT * sqrt(noiseVar))
                                }
                                cur
                            }
                        }
                        "euler_ancestral" -> {
                            val sigmaDown = if (sigmaNext <= 0f) 0.0 else
                                min(sigmaNext.toDouble(), sqrt(sigmaNext.toDouble().pow(2.0) * (sigma.toDouble().pow(2.0) - sigmaNext.toDouble().pow(2.0)) / sigma.toDouble().pow(2.0)))
                            val sigmaUp = if (sigmaNext <= 0f) 0.0 else sqrt(max(0.0, sigmaNext.toDouble().pow(2.0) - sigmaDown * sigmaDown))
                            val d = (x - denoised) / sigma.toDouble()
                            val dt = sigmaDown - sigma.toDouble()
                            var stepped = x + d * dt
                            if (sigmaUp > 0.0) {
                                val stepNoise = Tensor.randn(x.shape, seed = ctx.seed + 1000L + i, dtype = DType.FLOAT32, device = Device.CPU).to(ctx.device)
                                stepped = stepped + stepNoise * sigmaUp
                            }
                            stepped
                        }
                        "heun" -> {
                            val d = (x - denoised) / sigma.toDouble()
                            val dt = (sigmaNext - sigma).toDouble()
                            if (sigmaNext <= 0f) {
                                x + d * dt
                            } else {
                                val xEuler = x + d * dt
                                val denoised2 = ctx.predictDenoised(xEuler, sigmaNext, i, totalSteps)
                                val d2 = (xEuler - denoised2) / sigmaNext.toDouble()
                                x + (d + d2) * (dt * 0.5)
                            }
                        }
                        "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val t = -ln(sigma.toDouble())
                                val tNext = -ln(sigmaNext.toDouble())
                                val h = tNext - t
                                val prev = oldDenoised
                                val step = if (prev == null || lastH == 0.0) {
                                    x * (sigmaNext.toDouble() / sigma.toDouble()) - denoised * expm1(-h)
                                } else {
                                    val r = lastH / h
                                    val denoisedD = denoised * (1.0 + 1.0 / (2.0 * r)) - prev * (1.0 / (2.0 * r))
                                    x * (sigmaNext.toDouble() / sigma.toDouble()) - denoisedD * expm1(-h)
                                }
                                lastH = h
                                step
                            }
                        }
                        "lcm" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val stepNoise = Tensor.randn(x.shape, seed = ctx.seed + 2000L + i, dtype = DType.FLOAT32, device = Device.CPU).to(ctx.device)
                                denoised + stepNoise * sigmaNext.toDouble()
                            }
                        }
                        else -> { // "euler"
                            val d = (x - denoised) / sigma.toDouble()
                            val dt = (sigmaNext - sigma).toDouble()
                            x + d * dt
                        }
                    }
                }

                if (nextDenoisedD != null) {
                    oldDenoisedD?.close()
                    oldDenoisedD = nextDenoisedD
                }
                oldDenoised?.close()
                oldDenoised = denoised
                x.close()
                x = nextX
            }
            returned = true
            return x
        } finally {
            oldDenoised?.close()
            oldDenoisedD?.close()
            if (!returned && !x.isClosed) x.close()
        }
    }
}

object KSamplerEngine {
    val ALL_SAMPLERS: List<String> get() = SamplerRegistry.allNames()

    fun sample(
        model: DiffusionModel,
        latentInput: Latent,
        positive: Conditioning,
        negative: Conditioning,
        seed: Long,
        steps: Int,
        cfg: Float,
        samplerName: String,
        scheduler: String,
        denoise: Float = 1.0f,
        device: Device = Device.default(),
        addNoise: Boolean = true,
        startStep: Int = 0,
        endStep: Int = steps,
        forceFullDenoise: Boolean = true,
        checkCancelled: () -> Unit = {},
        onStep: (step: Int, total: Int, preview: BufferedImage?) -> Unit = { _, _, _ -> },
    ): Latent {
        val fullSigmas = Schedulers.computeSigmas(model.modelSampling, scheduler, steps, denoise)
        val sStart = startStep.coerceIn(0, (fullSigmas.size - 1).coerceAtLeast(0))
        val sEnd = endStep.coerceIn(sStart, (fullSigmas.size - 1).coerceAtLeast(0))
        val sigmas = fullSigmas.sliceArray(sStart..sEnd).also { arr ->
            if (forceFullDenoise && arr.isNotEmpty()) arr[arr.lastIndex] = 0f
        }
        return sampleWithSampler(
            model = model,
            latentInput = latentInput,
            positive = positive,
            negative = negative,
            sigmas = sigmas,
            seed = seed,
            cfg = cfg,
            sampler = SamplerSpec(samplerName),
            denoise = denoise,
            device = device,
            addNoise = addNoise,
            checkCancelled = checkCancelled,
            onStep = onStep,
        )
    }

    fun sampleWithSigmas(
        model: DiffusionModel,
        latentInput: Latent,
        positive: Conditioning,
        negative: Conditioning? = null,
        sigmas: FloatArray,
        seed: Long,
        cfg: Float,
        samplerName: String,
        denoise: Float = 1.0f,
        device: Device = Device.default(),
        addNoise: Boolean = true,
        checkCancelled: () -> Unit = {},
        onStep: (step: Int, total: Int, preview: BufferedImage?) -> Unit = { _, _, _ -> },
    ): Latent = sampleWithSampler(
        model = model,
        latentInput = latentInput,
        positive = positive,
        negative = negative,
        sigmas = sigmas,
        seed = seed,
        cfg = cfg,
        sampler = SamplerSpec(samplerName),
        denoise = denoise,
        device = device,
        addNoise = addNoise,
        checkCancelled = checkCancelled,
        onStep = onStep,
    )

    fun sampleWithSampler(
        model: DiffusionModel,
        latentInput: Latent,
        positive: Conditioning,
        negative: Conditioning? = null,
        sigmas: FloatArray,
        seed: Long,
        cfg: Float,
        sampler: SamplerSpec,
        denoise: Float = 1.0f,
        device: Device = Device.default(),
        addNoise: Boolean = true,
        checkCancelled: () -> Unit = {},
        onStep: (step: Int, total: Int, preview: BufferedImage?) -> Unit = { _, _, _ -> },
    ): Latent = sampleWithSamplerDetailed(
        model = model,
        latentInput = latentInput,
        positive = positive,
        negative = negative,
        sigmas = sigmas,
        seed = seed,
        cfg = cfg,
        sampler = sampler,
        denoise = denoise,
        device = device,
        addNoise = addNoise,
        checkCancelled = checkCancelled,
        onStep = onStep,
    ).first

    /** Runs sampling and returns `(outputLatent, denoisedLatent)`. */
    fun sampleWithSamplerDetailed(
        model: DiffusionModel,
        latentInput: Latent,
        positive: Conditioning,
        negative: Conditioning? = null,
        sigmas: FloatArray,
        seed: Long,
        cfg: Float,
        sampler: SamplerSpec,
        denoise: Float = 1.0f,
        device: Device = Device.default(),
        addNoise: Boolean = true,
        checkCancelled: () -> Unit = {},
        onStep: (step: Int, total: Int, preview: BufferedImage?) -> Unit = { _, _, _ -> },
    ): Pair<Latent, Latent> {
        val settingsBackend = AttentionBackend.fromComfyName(KomfyRuntimeSettings.defaultAttentionBackend)
        val modelPreferred = model.weightStore?.preferredAttentionBackend?.takeIf {
            it != AttentionBackend.COMFY_KITCHEN_INT8 || TorchRuntime.int8AttentionAvailable
        }
        val defaultBackend = if (settingsBackend == AttentionBackend.COMFY_KITCHEN_INT8) {
            settingsBackend
        } else {
            modelPreferred ?: settingsBackend
        }
        return AttentionContext.withBackend(defaultBackend) {
            sampleInternal(
                model = model,
                latentInput = latentInput,
                positive = positive,
                negative = negative,
                sigmas = sigmas,
                seed = seed,
                cfg = cfg,
                sampler = sampler,
                denoise = denoise,
                device = device,
                addNoise = addNoise,
                checkCancelled = checkCancelled,
                onStep = onStep,
            )
        }
    }

    private fun sampleInternal(
        model: DiffusionModel,
        latentInput: Latent,
        positive: Conditioning,
        negative: Conditioning?,
        sigmas: FloatArray,
        seed: Long,
        cfg: Float,
        sampler: SamplerSpec,
        denoise: Float,
        device: Device,
        addNoise: Boolean,
        checkCancelled: () -> Unit,
        onStep: (step: Int, total: Int, preview: BufferedImage?) -> Unit,
    ): Pair<Latent, Latent> {
        if (sigmas.size < 2) return latentInput to latentInput
        model.prepareForInference(device)
        val sampling = model.modelSampling

        val initX = untrackedScope {
            tensorScope {
                val fixedLatent = model.latentFormat.fixEmptyLatent(latentInput.samples)
                val latentImage = model.latentFormat.processIn(fixedLatent.float32().to(device))
                val maxDenoise = denoise >= 0.9999f || (sampling.sigmaMax - sigmas[0]) < 1e-3f
                if (addNoise) {
                    val noise = Tensor.randn(latentImage.shape, seed = seed, dtype = DType.FLOAT32, device = Device.CPU).to(device)
                    sampling.noiseScaling(sigmas[0], noise, latentImage, maxDenoise)
                } else {
                    latentImage.clone()
                }
            }
        }

        val ownedTempTensors = ArrayList<Tensor>(6)
        val inputCondSet = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Tensor, Boolean>()).apply {
            for (e in positive) add(e.cond)
            if (negative != null) for (e in negative) add(e.cond)
        }
        fun trackPrepared(cond: Conditioning) {
            for (e in cond) {
                if (e.cond !in inputCondSet) ownedTempTensors.add(e.cond)
            }
        }

        val posReady = model.prepareConditioning(positive, device).also(::trackPrepared)
        val hasCfg = negative != null && abs(cfg - 1.0f) >= 1e-4f
        val negReady = if (hasCfg) model.prepareConditioning(negative!!, device).also(::trackPrepared) else null
        val rescaleMult = model.cfgRescaleMultiplier
        val customCfgPatch = model.cfgPatch
        val postCfgPatches = model.postCfgPatches

        // Pre-batch `[pos, neg]` into a single B=2 forward pass when safe and VRAM allows (matching ComfyUI).
        // When not batching (e.g. different prompt lengths in MOSS-Image), still pre-stage pos/neg on GPU once!
        val batchedCond: Conditioning? = if (
            negReady != null &&
            model.supportsBatchedCfg &&
            initX.size(0) == 1L &&
            posReady.size == 1 && negReady.size == 1 &&
            AttentionContext.currentHook == null &&
            WeightStore.linearInputHookLocal.get() == null &&
            posReady[0].cond.shape.contentEquals(negReady[0].cond.shape) &&
            posReady[0].metadata["control"] == null && negReady[0].metadata["control"] == null &&
            posReady[0].metadata["area"] == null && negReady[0].metadata["area"] == null &&
            (!device.isCuda || runCatching { TorchRuntime.cudaMemoryInfo(device.index).effectiveFreeBytes > 1024L * 1024 * 1024 }.getOrDefault(false))
        ) {
            untrackedScope {
                val pDev = posReady[0].cond.to(device = device, dtype = model.computeDtype)
                val nDev = negReady[0].cond.to(device = device, dtype = model.computeDtype)
                val cat = Tensor.cat(listOf(pDev, nDev), dim = 0)
                if (pDev !== posReady[0].cond) pDev.close()
                if (nDev !== negReady[0].cond) nDev.close()
                ownedTempTensors.add(cat)
                listOf(ConditioningEntry(cond = cat, metadata = posReady[0].metadata))
            }
        } else null

        fun stageCondOnDevice(cond: Conditioning): Conditioning =
            if (!device.isCuda || batchedCond != null) cond
            else untrackedScope {
                cond.map { entry ->
                    if (entry.cond.device == device && entry.cond.dtype == model.computeDtype) {
                        entry
                    } else {
                        val moved = entry.cond.to(device = device, dtype = model.computeDtype)
                        ownedTempTensors.add(moved)
                        ConditioningEntry(cond = moved, metadata = entry.metadata)
                    }
                }
            }

        val posExec = stageCondOnDevice(posReady)
        val negExec = negReady?.let { stageCondOnDevice(it) }

        fun predictDenoised(curX: Tensor, sigma: Float, stepIndex: Int, totalSteps: Int): Tensor = tensorScope {
            val modelIn = sampling.calculateInput(sigma, curX)
            val posOut: Tensor
            val negOut: Tensor?
            if (batchedCond != null) {
                val modelIn2 = Tensor.cat(listOf(modelIn, modelIn), dim = 0)
                val out2 = model.forward(modelIn2, sigma, batchedCond, device, isNegative = false).float32()
                val split = out2.chunk(2, dim = 0)
                posOut = split[0]
                negOut = split[1]
            } else {
                posOut = model.forward(modelIn, sigma, posExec, device, isNegative = false).float32()
                negOut = if (negExec != null) {
                    model.forward(modelIn, sigma, negExec, device, isNegative = true).float32()
                } else null
            }
            val posDenoised = sampling.calculateDenoised(sigma, posOut, curX)

            var negDenoised: Tensor? = null
            var result = if (negOut == null) {
                posDenoised
            } else {
                val nd = sampling.calculateDenoised(sigma, negOut, curX)
                negDenoised = nd
                if (customCfgPatch != null) {
                    customCfgPatch(
                        CfgPatchContext(
                            x = curX,
                            sigma = sigma,
                            stepIndex = stepIndex,
                            totalSteps = totalSteps,
                            condDenoised = posDenoised,
                            uncondDenoised = nd,
                            condPred = posOut,
                            uncondPred = negOut,
                            cfgScale = cfg,
                            device = device,
                            model = model,
                        )
                    )
                } else {
                    val cfgPred = nd + (posDenoised - nd) * cfg.toDouble()
                    if (rescaleMult > 1e-5f) {
                        val posMean = posDenoised.mean(longArrayOf(1, 2, 3), keepDim = true)
                        val cfgMean = cfgPred.mean(longArrayOf(1, 2, 3), keepDim = true)
                        val posStd = ((posDenoised - posMean).pow(2.0).mean(longArrayOf(1, 2, 3), keepDim = true) + 1e-8).sqrt()
                        val cfgStd = ((cfgPred - cfgMean).pow(2.0).mean(longArrayOf(1, 2, 3), keepDim = true) + 1e-8).sqrt()
                        val rescaled = cfgPred * (posStd / cfgStd)
                        rescaled * rescaleMult.toDouble() + cfgPred * (1.0 - rescaleMult.toDouble())
                    } else {
                        cfgPred
                    }
                }
            }

            for (postPatch in postCfgPatches) {
                result = postPatch(
                    PostCfgPatchContext(
                        x = curX,
                        sigma = sigma,
                        stepIndex = stepIndex,
                        totalSteps = totalSteps,
                        denoised = result,
                        condDenoised = posDenoised,
                        uncondDenoised = negDenoised,
                        cfgScale = cfg,
                        device = device,
                        model = model,
                    )
                )
            }
            result
        }

        // Keep lastDenoised on GPU during the loop so we don't force a blocking DtoH sync on every step!
        var lastDenoisedDev: Tensor? = null
        val ctx = SamplerRunContext(
            model = model,
            x = initX,
            sigmas = sigmas,
            seed = seed,
            device = device,
            checkCancelled = checkCancelled,
            predictFn = ::predictDenoised,
            emitStepFn = { step, total, denoised ->
                untrackedScope {
                    lastDenoisedDev?.close()
                    lastDenoisedDev = denoised.clone()
                }
                val preview = when (KomfyRuntimeSettings.previewMode) {
                    LatentPreviewMode.NONE -> null
                    LatentPreviewMode.FAST_EVERY_STEP -> model.latentFormat.toPreviewImage(denoised)
                    LatentPreviewMode.FAST_EVERY_2 -> if (step == total || (step - 1) % 2 == 0) {
                        model.latentFormat.toPreviewImage(denoised)
                    } else null
                }
                onStep(step, total, preview)
            },
            cfgScale = cfg,
        )

        var sampledX: Tensor? = null
        try {
            sampledX = sampler.resolve().sample(ctx)
            val outLatent = untrackedScope {
                tensorScope {
                    model.latentFormat.processOut(sampledX).cpu()
                }
            }
            val denoisedLatent = untrackedScope {
                tensorScope {
                    val ld = lastDenoisedDev
                    if (ld != null && !ld.isClosed) {
                        model.latentFormat.processOut(ld).cpu()
                    } else {
                        outLatent.clone()
                    }
                }
            }
            return Latent(samples = outLatent, noiseMask = latentInput.noiseMask) to
                Latent(samples = denoisedLatent, noiseMask = latentInput.noiseMask)
        } finally {
            if (!initX.isClosed) initX.close()
            if (sampledX != null && !sampledX.isClosed) sampledX.close()
            lastDenoisedDev?.let { if (!it.isClosed) it.close() }
            for (t in ownedTempTensors) { if (!t.isClosed) t.close() }
        }
    }
}
