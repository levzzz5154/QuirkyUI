package ai.quirkyui.plugins.adaptive

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Exact Kotlin port of `ComfyUI-Sampler-Adaptive` (`AdaptiveSamplerCustom`):
 * Dynamically adjusts step sizes during sampling based on cosine or MSE velocity-change error,
 * wrapping any ComfyUI `SAMPLER`, and outputs `(output, denoised, sigmas)`.
 */
class AdaptiveSamplerPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-Sampler-Adaptive"

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("AdaptiveSamplerCustom") {
            displayName = "Adaptive Sampler Custom"
            category = "sampling/custom_sampling"
            input("noise", "NOISE")
            input("guider", "GUIDER")
            input("sampler", "SAMPLER")
            input("latent_image", "LATENT")
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            comboInput("error_type", listOf("cosine", "mse"), default = "cosine")
            floatInput("base_step_size", default = 0.01, min = 0.0001, max = 1.0, step = 0.0001)
            floatInput("min_step_size", default = 0.005, min = 0.0001, max = 1.0, step = 0.0001)
            floatInput("max_step_size", default = 0.2, min = 0.001, max = 1.0, step = 0.001)
            intInput("max_steps", default = 100, min = 1, max = 10000)
            floatInput("smoothing_coef", default = 0.0, min = 0.0, max = 1.0, step = 0.01)
            floatInput("error_bias", default = 0.1, min = 0.0, max = 1.0, step = 0.01)
            output("output", "LATENT")
            output("denoised", "LATENT")
            output("sigmas", "SIGMAS")
            execute { inp ->
                val noise = inp.require<NoiseSpec>("noise")
                val guider = inp.require<GuiderSpec>("guider")
                val wrappedSampler = inp.require<SamplerSpec>("sampler")
                val latent = inp.require<Latent>("latent_image")
                val denoise = inp.float("denoise", 1.0f)
                val errorType = inp.string("error_type", "cosine")
                val baseStep = inp.double("base_step_size", 0.01)
                val minStep = inp.double("min_step_size", 0.005)
                val maxStep = inp.double("max_step_size", 0.2)
                val maxSteps = inp.int("max_steps", 100)
                val smoothing = inp.double("smoothing_coef", 0.0)
                val errorBias = inp.double("error_bias", 0.1)

                val ms = guider.model.modelSampling
                val sigmaMin = ms.sigmaMin.toDouble()
                val sigmaMax = ms.sigmaMax.toDouble()
                val startSigma = (sigmaMin + (sigmaMax - sigmaMin) * denoise).toFloat()
                val dummySigmas = floatArrayOf(startSigma, 0.0f)
                val recordedSchedule = ArrayList<Float>()

                val adaptiveImpl = SamplerImpl { ctx ->
                    var currentSigma = startSigma.toDouble()
                    var stepSize = minStep
                    var totalSteps = 0
                    var vPrev: Tensor? = null
                    var x = ctx.x.clone()
                    recordedSchedule.clear()
                    recordedSchedule.add(currentSigma.toFloat())
                    val innerImpl = wrappedSampler.resolve()

                    try {
                        while (currentSigma > sigmaMin && totalSteps < maxSteps) {
                            ctx.checkCancelled()
                            val sigmaTarget = max(currentSigma - stepSize, sigmaMin)
                            val stepSigmas = floatArrayOf(currentSigma.toFloat(), sigmaTarget.toFloat())
                            var capturedDenoised: Tensor? = null
                            val xPrev = x.clone()

                            val stepCtx = ctx.copyWith(
                                x = x,
                                sigmas = stepSigmas,
                                emitStepFn = { _, _, den ->
                                    untrackedScope {
                                        capturedDenoised?.close()
                                        capturedDenoised = den.clone()
                                    }
                                },
                            )
                            val nextX = innerImpl.sample(stepCtx)
                            val denoised = capturedDenoised
                            ctx.emitStep(totalSteps + 1, maxSteps, denoised ?: nextX)

                            val vCurrent = untrackedScope {
                                if (denoised != null) denoised - nextX else nextX - xPrev
                            }
                            xPrev.close()
                            denoised?.close()

                            if (vPrev != null) {
                                val errVal = tensorScope {
                                    if (errorType == "cosine") {
                                        val b = vPrev!!.size(0)
                                        val aFlat = vPrev!!.float32().reshape(b, -1L)
                                        val bFlat = vCurrent.float32().reshape(b, -1L)
                                        val aNorm = aFlat.l2Normalize(dim = 1, eps = 1e-8)
                                        val bNorm = bFlat.l2Normalize(dim = 1, eps = 1e-8)
                                        val cosSim = (aNorm * bNorm).sum(longArrayOf(1)).abs().mean().itemDouble()
                                        max(1.0 - cosSim, 1e-10)
                                    } else {
                                        val mse = (vPrev!!.float32() - vCurrent.float32()).pow(2.0).mean().itemDouble()
                                        max(mse, 1e-10)
                                    }
                                }
                                val errorRate = errVal / stepSize.coerceAtLeast(1e-8)
                                val newStep = baseStep / (errorRate + errorBias)
                                stepSize = max(minStep, min(maxStep, stepSize * smoothing + newStep * (1.0 - smoothing)))
                            }

                            vPrev?.close()
                            vPrev = vCurrent
                            x.close()
                            x = nextX
                            currentSigma = sigmaTarget
                            recordedSchedule.add(sigmaTarget.toFloat())
                            totalSteps++
                        }
                        val out = x
                        x = Tensor.zeros(1)
                        out
                    } finally {
                        vPrev?.close()
                        if (!x.isClosed) x.close()
                    }
                }

                val (outLat, denLat) = KSamplerEngine.sampleWithSamplerDetailed(
                    model = guider.model,
                    latentInput = latent,
                    positive = guider.positive,
                    negative = guider.negative,
                    sigmas = dummySigmas,
                    seed = noise.seed,
                    cfg = guider.cfg,
                    sampler = SamplerSpec("adaptive(${wrappedSampler.samplerName})", adaptiveImpl),
                    denoise = denoise,
                    addNoise = noise.enabled,
                    checkCancelled = { checkCancelled() },
                    onStep = { step, total, prev -> reportProgress(step, total, prev) },
                )
                NodeResult(listOf(outLat, denLat, SigmasSpec(recordedSchedule.toFloatArray(), denoise)))
            }
        },
    )
}
