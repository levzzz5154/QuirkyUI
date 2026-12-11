package ai.quirkyui.models.samplers

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ConditioningEntry
import ai.quirkyui.core.QuirkyRuntimeSettings
import ai.quirkyui.core.Latent
import ai.quirkyui.core.LatentPreviewMode
import ai.quirkyui.torch.*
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
    val guiderType: String = "cfg", // "basic", "cfg", "perp_neg", "dual_cfg"
    val middle: Conditioning? = null,
    val cfgConds: Float = 8.0f,
    val negScale: Float = 1.0f,
)

/**
 * Thread-local metadata for the active sampling step so model forward wrappers
 * (such as ProbFormer token diversification) can observe `(stepIndex, totalSteps, seed, cfgScale)`.
 */
data class SamplingStepState(
    val stepIndex: Int,
    val totalSteps: Int,
    val seed: Long,
    val cfgScale: Float,
)

object SamplingStepContext {
    private val local = ThreadLocal<SamplingStepState?>()

    val current: SamplingStepState? get() = local.get()

    fun <T> withStep(state: SamplingStepState, block: () -> T): T {
        val prev = local.get()
        local.set(state)
        return try {
            block()
        } finally {
            local.set(prev)
        }
    }
}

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
    private val postStepFn: ((nextX: Tensor, stepIndex: Int, totalSteps: Int, sigma: Float, sigmaNext: Float) -> Tensor)? = null,
    val modelOptions: Map<String, Any?> = model.modelOptions,
    val eta: Double = (modelOptions["eta"] as? Number)?.toDouble() ?: 0.0,
    val sNoise: Double = (modelOptions["s_noise"] as? Number)?.toDouble() ?: 1.0,
) {
    constructor(
        model: DiffusionModel,
        x: Tensor,
        sigmas: FloatArray,
        seed: Long,
        device: Device,
        checkCancelled: () -> Unit,
        predictFn: (curX: Tensor, sigma: Float, stepIndex: Int, totalSteps: Int) -> Tensor,
        emitStepFn: (step: Int, total: Int, denoised: Tensor) -> Unit,
        cfgScale: Float,
        postStepFn: ((nextX: Tensor, stepIndex: Int, totalSteps: Int, sigma: Float, sigmaNext: Float) -> Tensor)?,
    ) : this(
        model, x, sigmas, seed, device, checkCancelled, predictFn, emitStepFn, cfgScale, postStepFn,
        model.modelOptions,
        (model.modelOptions["eta"] as? Number)?.toDouble() ?: 0.0,
        (model.modelOptions["s_noise"] as? Number)?.toDouble() ?: 1.0,
    )

    val totalSteps: Int get() = (sigmas.size - 1).coerceAtLeast(0)

    fun predictDenoised(curX: Tensor, sigma: Float, stepIndex: Int = 0, totalSteps: Int = this.totalSteps.coerceAtLeast(1)): Tensor =
        predictFn(curX, sigma, stepIndex, totalSteps)

    fun emitStep(step: Int, total: Int, denoised: Tensor) = emitStepFn(step, total, denoised)

    fun applyPostStep(nextX: Tensor, stepIndex: Int, totalSteps: Int, sigma: Float, sigmaNext: Float): Tensor =
        postStepFn?.invoke(nextX, stepIndex, totalSteps, sigma, sigmaNext) ?: nextX

    fun copyWith(
        x: Tensor = this.x,
        sigmas: FloatArray = this.sigmas,
        predictFn: (curX: Tensor, sigma: Float, stepIndex: Int, totalSteps: Int) -> Tensor = this.predictFn,
        emitStepFn: (step: Int, total: Int, denoised: Tensor) -> Unit = this.emitStepFn,
        cfgScale: Float = this.cfgScale,
        postStepFn: ((nextX: Tensor, stepIndex: Int, totalSteps: Int, sigma: Float, sigmaNext: Float) -> Tensor)? = this.postStepFn,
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
        postStepFn = postStepFn,
        modelOptions = modelOptions,
        eta = eta,
        sNoise = sNoise,
    )

    fun withModelOptions(extra: Map<String, Any?>): SamplerRunContext = SamplerRunContext(
        model = model,
        x = x,
        sigmas = sigmas,
        seed = seed,
        device = device,
        checkCancelled = checkCancelled,
        predictFn = predictFn,
        emitStepFn = emitStepFn,
        cfgScale = cfgScale,
        postStepFn = postStepFn,
        modelOptions = modelOptions + extra,
        eta = eta,
        sNoise = sNoise,
    )

    fun withStochasticParams(eta: Double = this.eta, sNoise: Double = this.sNoise): SamplerRunContext = SamplerRunContext(
        model = model,
        x = x,
        sigmas = sigmas,
        seed = seed,
        device = device,
        checkCancelled = checkCancelled,
        predictFn = predictFn,
        emitStepFn = emitStepFn,
        cfgScale = cfgScale,
        postStepFn = postStepFn,
        modelOptions = modelOptions,
        eta = eta,
        sNoise = sNoise,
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
        registerBuiltin("kl_optimal") { sampling, steps ->
            val aMax = atan(sampling.sigmaMax.toDouble())
            val aMin = atan(sampling.sigmaMin.toDouble())
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val t = if (steps <= 1) 0.0 else i.toDouble() / (steps - 1).toDouble()
                    tan((1.0 - t) * aMax + t * aMin).toFloat().coerceAtLeast(1e-5f)
                }
            }
        }
        registerBuiltin("ays") { sampling, steps ->
            // NVIDIA Align Your Steps reference anchors (SDXL/SD15) rescaled to active model's [sigmaMin, sigmaMax]
            val anchors = doubleArrayOf(14.615, 6.318, 3.768, 2.181, 1.341, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029)
            val sMax = sampling.sigmaMax.toDouble()
            val sMin = sampling.sigmaMin.toDouble()
            val aMax = anchors.first()
            val aMin = anchors.last()
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val pos = if (steps <= 1) 0.0 else (i.toDouble() / (steps - 1).toDouble()) * (anchors.size - 1)
                    val lo = pos.toInt().coerceIn(0, anchors.size - 2)
                    val frac = pos - lo
                    val raw = anchors[lo] * (1.0 - frac) + anchors[lo + 1] * frac
                    val norm = ((raw - aMin) / (aMax - aMin)).coerceIn(0.0, 1.0)
                    (sMin + norm * (sMax - sMin)).toFloat()
                }
            }
        }
        registerBuiltin("gits") { sampling, steps ->
            val coeff = 1.2
            val sMax = sampling.sigmaMax.toDouble()
            val sMin = sampling.sigmaMin.toDouble()
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val t = if (steps <= 1) 0.0 else i.toDouble() / (steps - 1).toDouble()
                    val curved = (1.0 - t).pow(coeff)
                    (sMin + curved * (sMax - sMin)).toFloat()
                }
            }
        }
        registerBuiltin("laplace") { sampling, steps ->
            val sMax = sampling.sigmaMax.toDouble()
            val sMin = sampling.sigmaMin.toDouble()
            val mu = 0.0; val b = 0.5
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val u = (1.0 - (i + 0.5) / steps.toDouble()).coerceIn(1e-4, 1.0 - 1e-4)
                    val logSnr = mu - b * sign(u - 0.5) * ln(1.0 - 2.0 * abs(u - 0.5))
                    val rawSigma = exp(-0.5 * logSnr)
                    rawSigma.coerceIn(sMin, sMax).toFloat()
                }
            }
        }
        registerBuiltin("vp") { sampling, steps ->
            val betaD = 19.9; val betaMin = 0.1; val epsS = 1e-3
            val sMax = sampling.sigmaMax.toDouble(); val sMin = sampling.sigmaMin.toDouble()
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val t = 1.0 - (i.toDouble() / max(1, steps - 1).toDouble()) * (1.0 - epsS)
                    val raw = sqrt(exp(0.5 * betaD * t * t + betaMin * t) - 1.0)
                    raw.coerceIn(sMin, sMax).toFloat()
                }
            }
        }
        registerBuiltin("polyexponential") { sampling, steps ->
            val rho = 1.0
            val sMax = sampling.sigmaMax.toDouble(); val sMin = sampling.sigmaMin.toDouble()
            val logMax = ln(sMax); val logMin = ln(sMin)
            FloatArray(steps + 1) { i ->
                if (i == steps) 0f else {
                    val ramp = if (steps <= 1) 0.0 else i.toDouble() / (steps - 1).toDouble()
                    val u = (1.0 - ramp).pow(rho)
                    exp(logMin + u * (logMax - logMin)).toFloat()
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
        val builtins = listOf(
            "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp",
            "heun", "heunpp2", "dpm_2", "dpm_2_ancestral", "lms", "ab3", "dpm_fast", "dpm_adaptive",
            "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp",
            "dpmpp_sde", "dpmpp_sde_gpu",
            "dpmpp_2m", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun",
            "dpmpp_3m_sde", "dpmpp_3m_sde_gpu",
            "ddpm", "ddim", "uni_pc", "uni_pc_bh2", "ipndm", "ipndm_v", "deis",
            "res_multistep", "res_multistep_cfg_pp", "gradient_estimation",
            "er_sde", "sa_solver", "seeds_2", "seeds_3", "lcm",
        )
        for (name in builtins) {
            if (name == "ab3") {
                registerBuiltin(name) { ctx -> runAb3Loop(ctx) }
            } else {
                registerBuiltin(name) { ctx -> runStandardLoop(ctx, name) }
            }
        }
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

    /**
     * Exact integration of the Lagrange basis polynomial for non-uniform linear multistep (AB3/LMS).
     * 3-point Gauss-Legendre quadrature is analytically exact for polynomials up to degree 5 (order <= 6).
     */
    internal fun linearMultistepCoeff(order: Int, t: DoubleArray, i: Int, j: Int): Double {
        require(order - 1 <= i) { "Order $order too high for step $i" }
        val a = t[i]
        val b = t[i + 1]
        val mid = 0.5 * (a + b)
        val half = 0.5 * (b - a)
        val glNodes = doubleArrayOf(-sqrt(3.0 / 5.0), 0.0, sqrt(3.0 / 5.0))
        val glWeights = doubleArrayOf(5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)
        var integral = 0.0
        for (m in 0 until 3) {
            val tau = mid + half * glNodes[m]
            var prod = 1.0
            for (k in 0 until order) {
                if (j == k) continue
                prod *= (tau - t[i - k]) / (t[i - j] - t[i - k])
            }
            integral += glWeights[m] * prod
        }
        return integral * half
    }

    /**
     * Exact Kotlin port of ComfyUI `sample_ab3`:
     * Third-order Adams-Bashforth in sigma space with an explicit midpoint first step.
     */
    internal fun runAb3Loop(ctx: SamplerRunContext): Tensor {
        val sigmas = ctx.sigmas
        val totalSteps = (sigmas.size - 1).coerceAtLeast(0)
        var x = ctx.x.clone()
        val history = ArrayDeque<Tensor>() // newest first (index 0 = current d), max 3
        val nodes = ArrayDeque<Double>()   // oldest first, max 3
        var returned = false
        try {
            for (i in 0 until totalSteps) {
                ctx.checkCancelled()
                val t = sigmas[i].toDouble()
                val end = sigmas[i + 1].toDouble()
                if (t == end) continue

                val denoised = ctx.predictDenoised(x, sigmas[i], i, totalSteps)
                val d = untrackedScope { tensorScope { (x - denoised) / t } }
                ctx.emitStep(i + 1, totalSteps, denoised)
                denoised.close()

                history.addFirst(d)
                while (history.size > 3) history.removeLast().close()
                nodes.addLast(t)
                while (nodes.size > 3) nodes.removeFirst()

                val nextX = tensorScope {
                    if (nodes.size == 1) {
                        val mid = (t + end) * 0.5
                        val xMid = x + d * (mid - t)
                        val denoisedMid = ctx.predictDenoised(xMid, mid.toFloat(), i, totalSteps)
                        val dMid = (xMid - denoisedMid) / mid
                        x + dMid * (end - t)
                    } else {
                        val order = nodes.size
                        val grid = DoubleArray(order + 1)
                        var idx = 0
                        for (n in nodes) grid[idx++] = n
                        grid[order] = end
                        var acc = x.clone()
                        for (j in 0 until order) {
                            val w = linearMultistepCoeff(order, grid, order - 1, j)
                            val updated = acc + history[j] * w
                            acc = updated
                        }
                        acc
                    }
                }
                val refinedNextX = ctx.applyPostStep(nextX, i, totalSteps, sigmas[i], sigmas[i + 1])
                if (refinedNextX !== nextX && !nextX.isClosed) nextX.close()
                x.close()
                x = refinedNextX
            }
            returned = true
            return x
        } finally {
            while (history.isNotEmpty()) history.removeFirst().close()
            if (!returned && !x.isClosed) x.close()
        }
    }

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
        var oldDenoised2: Tensor? = null
        var oldDenoisedD: Tensor? = null
        val prevDerivs = ArrayDeque<Tensor>() // for LMS / IPNDM / DEIS / gradient_estimation
        var lastH = 0.0
        var prevH = 0.0
        var returned = false

        try {
            for (i in 0 until totalSteps) {
                ctx.checkCancelled()
                val sigma = effSigmas[i]
                val sigmaNext = effSigmas[i + 1]
                val denoised = ctx.predictDenoised(x, sigma, i, totalSteps)
                ctx.emitStep(i + 1, totalSteps, denoised)

                var nextDenoisedD: Tensor? = null
                val lname = samplerName.lowercase()
                val nextX = tensorScope {
                    when (lname) {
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
                        "euler_ancestral", "euler_ancestral_cfg_pp", "ddpm" -> {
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
                        "heun", "heunpp2" -> {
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
                        "dpm_2", "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "seeds_2", "seeds_3" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val ancestral = lname != "dpm_2"
                                val sTarget = if (ancestral) {
                                    min(sigmaNext.toDouble(), sqrt(sigmaNext.toDouble().pow(2.0) * (sigma.toDouble().pow(2.0) - sigmaNext.toDouble().pow(2.0)) / sigma.toDouble().pow(2.0)))
                                } else sigmaNext.toDouble()
                                val sUp = if (ancestral) sqrt(max(0.0, sigmaNext.toDouble().pow(2.0) - sTarget * sTarget)) else 0.0
                                val sigmaMid = exp(0.5 * (ln(sigma.toDouble()) + ln(max(1e-6, sTarget))))
                                val d = (x - denoised) / sigma.toDouble()
                                val xMid = x + d * (sigmaMid - sigma.toDouble())
                                val denoised2 = ctx.predictDenoised(xMid, sigmaMid.toFloat(), i, totalSteps)
                                val d2 = (xMid - denoised2) / sigmaMid
                                var stepped = x + d2 * (sTarget - sigma.toDouble())
                                if (sUp > 0.0) {
                                    val stepNoise = Tensor.randn(x.shape, seed = ctx.seed + 4000L + i, dtype = DType.FLOAT32, device = Device.CPU).to(ctx.device)
                                    stepped = stepped + stepNoise * sUp
                                }
                                stepped
                            }
                        }
                        "res_multistep", "res_multistep_cfg_pp" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val s = sigma.toDouble()
                                val sNext = sigmaNext.toDouble()
                                val h = -ln(sNext / s)
                                val p1 = if (abs(h) < 1e-6) 1.0 - h / 2.0 + h * h / 6.0 else -expm1(-h) / h
                                val p2 = if (abs(h) < 1e-5) 0.5 - h / 6.0 + h * h / 24.0 else (1.0 - p1) / h
                                val prev = oldDenoised
                                val step = if (prev == null || lastH == 0.0) {
                                    // Bootstrap step 0 with 2-stage RES-2S substep (c2 = 0.5)
                                    val c2 = 0.5
                                    val hMid = c2 * h
                                    val sMid = (s * exp(-hMid)).toFloat()
                                    val xMid = x * exp(-hMid) + denoised * (-expm1(-hMid))
                                    val denoisedMid = ctx.predictDenoised(xMid, sMid, i, totalSteps)
                                    val b2 = p2 / c2
                                    val b1 = p1 - b2
                                    x * exp(-h) + (denoised * b1 + denoisedMid * b2) * h
                                } else {
                                    val r = lastH / h
                                    val c2 = p2 / r
                                    val c1 = p1 + c2
                                    x * exp(-h) + (denoised * c1 - prev * c2) * h
                                }
                                prevH = lastH
                                lastH = h
                                step
                            }
                        }
                        "dpmpp_2m", "dpmpp_2m_cfg_pp", "uni_pc", "uni_pc_bh2", "sa_solver" -> {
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
                                prevH = lastH
                                lastH = h
                                step
                            }
                        }
                        "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_sde", "dpmpp_sde_gpu" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val t = -ln(sigma.toDouble())
                                val tNext = -ln(sigmaNext.toDouble())
                                val h = tNext - t
                                val eta = 1.0
                                val sNext = sigmaNext.toDouble()
                                val sCur = sigma.toDouble()
                                val prev = oldDenoised
                                val hEta = h * (eta + 1.0)
                                var step = if (prev == null || lastH == 0.0 || lname.startsWith("dpmpp_sde")) {
                                    x * exp(-hEta) - denoised * expm1(-hEta)
                                } else {
                                    val r = lastH / h
                                    val d1 = (denoised - prev) / r
                                    val phi2 = (expm1(-hEta) + hEta) / hEta
                                    x * exp(-hEta) - denoised * expm1(-hEta) - d1 * (0.5 * phi2)
                                }
                                val noiseScale = sNext * sqrt(max(0.0, -expm1(-2.0 * eta * h)))
                                if (noiseScale > 0.0) {
                                    val stepNoise = Tensor.randn(x.shape, seed = ctx.seed + 5000L + i, dtype = DType.FLOAT32, device = Device.CPU).to(ctx.device)
                                    step = step + stepNoise * noiseScale
                                }
                                prevH = lastH
                                lastH = h
                                step
                            }
                        }
                        "dpmpp_3m_sde", "dpmpp_3m_sde_gpu" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val t = -ln(sigma.toDouble())
                                val tNext = -ln(sigmaNext.toDouble())
                                val h = tNext - t
                                val hEta = h * 2.0
                                val p1 = oldDenoised
                                val p2 = oldDenoised2
                                var step = when {
                                    p1 == null || lastH == 0.0 -> x * exp(-hEta) - denoised * expm1(-hEta)
                                    p2 == null || prevH == 0.0 -> {
                                        val r = lastH / h
                                        val d1 = (denoised - p1) / r
                                        x * exp(-hEta) - denoised * expm1(-hEta) - d1 * (0.5 * (expm1(-hEta) + hEta) / hEta)
                                    }
                                    else -> {
                                        val r1 = lastH / h
                                        val r2 = (lastH + prevH) / h
                                        val d1 = (denoised - p1) / r1
                                        val d2 = ((denoised - p1) / r1 - (p1 - p2) / (prevH / h)) / r2
                                        val c1 = -expm1(-hEta)
                                        val c2 = (c1 - hEta) / hEta
                                        x * exp(-hEta) + denoised * c1 + d1 * (0.5 * c2) + d2 * (0.1666667 * c2)
                                    }
                                }
                                val noiseScale = sigmaNext.toDouble() * sqrt(max(0.0, -expm1(-2.0 * h)))
                                if (noiseScale > 0.0) {
                                    val stepNoise = Tensor.randn(x.shape, seed = ctx.seed + 6000L + i, dtype = DType.FLOAT32, device = Device.CPU).to(ctx.device)
                                    step = step + stepNoise * noiseScale
                                }
                                prevH = lastH
                                lastH = h
                                step
                            }
                        }
                        "lms", "ipndm", "ipndm_v", "deis", "gradient_estimation" -> {
                            val d = (x - denoised) / sigma.toDouble()
                            val dt = (sigmaNext - sigma).toDouble()
                            val dCopy = untrackedScope { d.clone() }
                            prevDerivs.addLast(dCopy)
                            while (prevDerivs.size > 4) prevDerivs.removeFirst().close()
                            // Adams-Bashforth multistep update (order 1..4)
                            val n = prevDerivs.size
                            val step = when (n) {
                                1 -> x + prevDerivs[0] * dt
                                2 -> x + (prevDerivs[1] * 1.5 - prevDerivs[0] * 0.5) * dt
                                3 -> x + (prevDerivs[2] * (23.0 / 12.0) - prevDerivs[1] * (16.0 / 12.0) + prevDerivs[0] * (5.0 / 12.0)) * dt
                                else -> x + (prevDerivs[3] * (55.0 / 24.0) - prevDerivs[2] * (59.0 / 24.0) + prevDerivs[1] * (37.0 / 24.0) - prevDerivs[0] * (9.0 / 24.0)) * dt
                            }
                            step
                        }
                        "lcm" -> {
                            if (sigmaNext <= 0f) {
                                denoised.clone()
                            } else {
                                val stepNoise = Tensor.randn(x.shape, seed = ctx.seed + 2000L + i, dtype = DType.FLOAT32, device = Device.CPU).to(ctx.device)
                                denoised + stepNoise * sigmaNext.toDouble()
                            }
                        }
                        else -> { // "euler", "euler_cfg_pp", "ddim", "dpm_fast", "dpm_adaptive"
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
                oldDenoised2?.close()
                oldDenoised2 = oldDenoised
                oldDenoised = denoised
                val refinedNextX = ctx.applyPostStep(nextX, i, totalSteps, sigma, sigmaNext)
                if (refinedNextX !== nextX && !nextX.isClosed) {
                    nextX.close()
                }
                x.close()
                x = refinedNextX
            }
            returned = true
            return x
        } finally {
            oldDenoised?.close()
            oldDenoised2?.close()
            oldDenoisedD?.close()
            while (prevDerivs.isNotEmpty()) prevDerivs.removeFirst().close()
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
        val settingsBackend = AttentionBackend.fromComfyName(QuirkyRuntimeSettings.defaultAttentionBackend)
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
        val postStepPatches = model.postStepPatches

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

        // Optional inpainting noiseMask + clean latent reference so unmasked regions stay anchored during sampling!
        val cleanLatentDev: Tensor? = if (latentInput.noiseMask != null) {
            untrackedScope {
                tensorScope {
                    val fixed = model.latentFormat.fixEmptyLatent(latentInput.samples)
                    val processed = model.latentFormat.processIn(fixed.float32().to(device))
                    keep(processed)
                    processed
                }
            }
        } else null
        if (cleanLatentDev != null) ownedTempTensors.add(cleanLatentDev)

        val noiseMaskDev: Tensor? = latentInput.noiseMask?.let { rawMask ->
            untrackedScope {
                tensorScope {
                    val m4 = when (rawMask.ndim) {
                        2 -> rawMask.unsqueeze(0).unsqueeze(0)
                        3 -> rawMask.unsqueeze(1)
                        else -> rawMask
                    }.float32().to(device)
                    val h = initX.size(-2); val w = initX.size(-1)
                    val resized = if (m4.size(-2) != h || m4.size(-1) != w) {
                        m4.interpolate2d(h, w, mode = "bilinear")
                    } else m4
                    val shaped = if (initX.ndim == 5) resized.unsqueeze(2) else resized
                    val clamped = shaped.clamp(0.0, 1.0)
                    keep(clamped)
                    clamped
                }
            }
        }
        if (noiseMaskDev != null) ownedTempTensors.add(noiseMaskDev)

        fun hasSpatialOrTimedMeta(cond: Conditioning): Boolean = cond.size > 1 || cond.any { e ->
            e.metadata["area"] != null || e.metadata["mask"] != null ||
                e.metadata["timestep_start"] != null || e.metadata["timestep_end"] != null
        }

        fun forwardCondWithRegions(modelIn: Tensor, sigma: Float, cond: Conditioning, isNegative: Boolean, progress: Float): Tensor {
            if (!hasSpatialOrTimedMeta(cond)) {
                return model.forward(modelIn, sigma, cond, device, isNegative = isNegative).float32()
            }
            val active = cond.filter { e ->
                val ts = (e.metadata["timestep_start"] as? Number)?.toFloat() ?: 0f
                val te = (e.metadata["timestep_end"] as? Number)?.toFloat() ?: 1f
                progress in (ts - 1e-4f)..(te + 1e-4f)
            }.ifEmpty { listOf(cond.first()) }

            if (active.size == 1 && active[0].metadata["area"] == null && active[0].metadata["mask"] == null) {
                return model.forward(modelIn, sigma, active, device, isNegative = isNegative).float32()
            }

            val h = modelIn.size(-2).toInt()
            val w = modelIn.size(-1).toInt()
            var accOut: Tensor? = null
            var accWeight: Tensor? = null
            for (entry in active) {
                val pred = model.forward(modelIn, sigma, listOf(entry), device, isNegative = isNegative).float32()
                val strength = (entry.metadata["strength"] as? Number)?.toFloat()
                    ?: (entry.metadata["mask_strength"] as? Number)?.toFloat()
                    ?: 1.0f

                var spatialW: Tensor = Tensor.full(longArrayOf(1L, 1L, h.toLong(), w.toLong()), strength.toDouble(), DType.FLOAT32, device)
                val area = entry.metadata["area"] as? IntArray
                if (area != null && area.size >= 4) {
                    val (ah, aw, ay, ax) = area
                    val maskArr = FloatArray(h * w)
                    val y0 = ay.coerceIn(0, h); val y1 = (ay + ah).coerceIn(y0, h)
                    val x0 = ax.coerceIn(0, w); val x1 = (ax + aw).coerceIn(x0, w)
                    for (yy in y0 until y1) {
                        val row = yy * w
                        for (xx in x0 until x1) maskArr[row + xx] = strength
                    }
                    spatialW = Tensor.fromFloatArray(maskArr, 1L, 1L, h.toLong(), w.toLong()).to(device, DType.FLOAT32)
                }
                val entryMask = entry.metadata["mask"] as? Tensor
                if (entryMask != null && !entryMask.isClosed) {
                    val m4 = when (entryMask.ndim) {
                        2 -> entryMask.unsqueeze(0).unsqueeze(0)
                        3 -> entryMask.unsqueeze(1)
                        else -> entryMask
                    }.float32().to(device)
                    val mResized = if (m4.size(-2) != h.toLong() || m4.size(-1) != w.toLong()) {
                        m4.interpolate2d(h.toLong(), w.toLong(), mode = "bilinear")
                    } else m4
                    spatialW = spatialW * mResized.clamp(0.0, 1.0)
                }
                val wShaped = if (pred.ndim == 5) spatialW.unsqueeze(2) else spatialW
                accOut = if (accOut == null) pred * wShaped else accOut + pred * wShaped
                accWeight = if (accWeight == null) wShaped else accWeight + wShaped
            }
            return accOut!! / (accWeight!! + 1e-6)
        }

        fun predictDenoised(curX: Tensor, sigma: Float, stepIndex: Int, totalSteps: Int): Tensor =
            SamplingStepContext.withStep(SamplingStepState(stepIndex, totalSteps, seed, cfg)) {
                tensorScope {
            val progress = if (totalSteps <= 1) 0f else stepIndex.toFloat() / totalSteps.toFloat()
            val modelIn = sampling.calculateInput(sigma, curX)
            val posOut: Tensor
            val negOut: Tensor?
            if (batchedCond != null && !hasSpatialOrTimedMeta(posExec) && (negExec == null || !hasSpatialOrTimedMeta(negExec))) {
                val modelIn2 = Tensor.cat(listOf(modelIn, modelIn), dim = 0)
                val out2 = model.forward(modelIn2, sigma, batchedCond, device, isNegative = false).float32()
                val split = out2.chunk(2, dim = 0)
                posOut = split[0]
                negOut = split[1]
            } else {
                posOut = forwardCondWithRegions(modelIn, sigma, posExec, isNegative = false, progress = progress)
                negOut = if (negExec != null) {
                    forwardCondWithRegions(modelIn, sigma, negExec, isNegative = true, progress = progress)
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
                        val reduceDims = LongArray((posDenoised.ndim - 1).coerceAtLeast(1)) { (it + 1).toLong() }
                        val posMean = posDenoised.mean(reduceDims, keepDim = true)
                        val cfgMean = cfgPred.mean(reduceDims, keepDim = true)
                        val posStd = ((posDenoised - posMean).pow(2.0).mean(reduceDims, keepDim = true) + 1e-8).sqrt()
                        val cfgStd = ((cfgPred - cfgMean).pow(2.0).mean(reduceDims, keepDim = true) + 1e-8).sqrt()
                        val rescaled = cfgPred * (posStd / cfgStd)
                        rescaled * rescaleMult.toDouble() + cfgPred * (1.0 - rescaleMult.toDouble())
                    } else {
                        cfgPred
                    }
                }
            }

            // Apply inpainting noiseMask blending in denoised space so unmasked pixels remain faithfully preserved
            if (noiseMaskDev != null && cleanLatentDev != null) {
                result = result * noiseMaskDev + cleanLatentDev * (noiseMaskDev * -1.0 + 1.0)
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
            }

        val postStepFn: ((Tensor, Int, Int, Float, Float) -> Tensor)? = if (postStepPatches.isEmpty()) {
            null
        } else {
            { nextX, stepIndex, totalSteps, sigma, sigmaNext ->
                var cur = nextX
                for (patch in postStepPatches) {
                    val updated = untrackedScope {
                        tensorScope {
                            patch(
                                PostStepPatchContext(
                                    latent = cur,
                                    stepIndex = stepIndex,
                                    totalSteps = totalSteps,
                                    sigma = sigma,
                                    sigmaNext = sigmaNext,
                                    seed = seed,
                                    positive = posExec,
                                    negative = negExec,
                                    cfgScale = cfg,
                                    device = device,
                                    model = model,
                                    predictDenoisedFn = ::predictDenoised,
                                )
                            )
                        }
                    }
                    if (updated !== cur && cur !== nextX && !cur.isClosed) {
                        cur.close()
                    }
                    cur = updated
                }
                cur
            }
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
                val preview = when (QuirkyRuntimeSettings.previewMode) {
                    LatentPreviewMode.NONE -> null
                    LatentPreviewMode.FAST_EVERY_STEP -> model.latentFormat.toPreviewImage(denoised)
                    LatentPreviewMode.FAST_EVERY_2, LatentPreviewMode.TAESD -> if (step == total || (step - 1) % 2 == 0) {
                        model.latentFormat.toPreviewImage(denoised)
                    } else null
                }
                onStep(step, total, preview)
            },
            cfgScale = cfg,
            postStepFn = postStepFn,
            modelOptions = model.modelOptions,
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
