package ai.quirkyui.plugins.blurguidance

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlin.math.exp

/**
 * Exact Kotlin port of `ComfyUI-Blur-Guidance`:
 * - `BlurGuidance`: training-free post-CFG low-frequency guidance using Gaussian or Butterworth FFT low-pass
 * - `LatentBlur`: Gaussian or Butterworth FFT low-pass filter on latent tensors
 */
class BlurGuidancePlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-Blur-Guidance"

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("BlurGuidance") {
            displayName = "Blur Guidance"
            category = "sampling/guidance"
            input("model", "MODEL")
            input("latent", "LATENT")
            comboInput("filter_mode", listOf("gaussian", "fft"), default = "gaussian")
            floatInput("blur_sigma", default = 3.0, min = 0.1, max = 100.0, step = 0.1)
            intInput("kernel_size", default = 9, min = 3, max = 99, step = 2)
            floatInput("fft_cutoff", default = 0.1, min = 0.001, max = 1.0, step = 0.001)
            floatInput("strength", default = 1.0, min = -10.0, max = 10.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val latent = inp.require<Latent>("latent")
                val mode = inp.string("filter_mode", "gaussian")
                val blurSigma = inp.double("blur_sigma", 3.0)
                val kernelSize = inp.int("kernel_size", 9)
                val fftCutoff = inp.double("fft_cutoff", 0.1)
                val strength = inp.double("strength", 1.0)

                val blurredRefCpu = untrackedScope {
                    tensorScope {
                        val refIn = model.latentFormat.processIn(latent.samples.float32())
                        applyFilter(refIn, mode, kernelSize, blurSigma, fftCutoff).cpu().detachFromScope()
                    }
                }

                val patched = model.withPostCfgPatch { ctx ->
                    tensorScope {
                        val blurredDen = applyFilter(ctx.denoised, mode, kernelSize, blurSigma, fftCutoff)
                        val refDev = blurredRefCpu.to(device = ctx.denoised.device, dtype = ctx.denoised.dtype)
                        val diff = refDev - blurredDen
                        ctx.denoised + diff * strength
                    }
                }
                NodeResult(listOf(patched))
            }
        },

        quirkyNode("LatentBlur") {
            displayName = "Latent Blur"
            category = "latent/transform"
            input("latent", "LATENT")
            comboInput("filter_mode", listOf("gaussian", "fft"), default = "gaussian")
            floatInput("blur_sigma", default = 3.0, min = 0.1, max = 100.0, step = 0.1)
            intInput("kernel_size", default = 9, min = 3, max = 99, step = 2)
            floatInput("fft_cutoff", default = 0.1, min = 0.001, max = 1.0, step = 0.001)
            output("LATENT", "LATENT")
            execute { inp ->
                val latent = inp.require<Latent>("latent")
                val mode = inp.string("filter_mode", "gaussian")
                val blurSigma = inp.double("blur_sigma", 3.0)
                val kernelSize = inp.int("kernel_size", 9)
                val fftCutoff = inp.double("fft_cutoff", 0.1)
                val out = untrackedScope {
                    tensorScope {
                        applyFilter(latent.samples, mode, kernelSize, blurSigma, fftCutoff).detachFromScope()
                    }
                }
                NodeResult(listOf(latent.copy(samples = out)))
            }
        },
    )

    companion object {
        fun applyFilter(t: Tensor, mode: String, kernelSize: Int, sigma: Double, fftCutoff: Double): Tensor =
            if (mode == "fft") fftLowPass(t, fftCutoff) else gaussianBlur2d(t, kernelSize, sigma)

        fun fftLowPass(img: Tensor, cutoff: Double): Tensor {
            if (img.ndim == 5) {
                val (b, c, t, h, w) = img.shape.let { listOf(it[0], it[1], it[2], it[3], it[4]) }
                val flat = img.permute(0, 2, 1, 3, 4).contiguous().reshape(b * t, c, h, w)
                val out = flat.fftLowPass2d(cutoff)
                return out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
            }
            return img.fftLowPass2d(cutoff)
        }

        fun gaussianBlur2d(img: Tensor, kernelSizeIn: Int, sigma: Double): Tensor {
            val k = if (kernelSizeIn % 2 == 0) kernelSizeIn + 1 else kernelSizeIn
            if (img.ndim == 5) {
                val (b, c, t, h, w) = img.shape.let { listOf(it[0], it[1], it[2], it[3], it[4]) }
                val flat = img.permute(0, 2, 1, 3, 4).contiguous().reshape(b * t, c, h, w)
                val out = gaussianBlur2d(flat, k, sigma)
                return out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
            }
            val half = (k - 1) * 0.5
            val k1d = FloatArray(k) { i ->
                val x = (i - half) / sigma
                exp(-0.5 * x * x).toFloat()
            }
            val sum = k1d.sum()
            val k2d = FloatArray(k * k)
            for (y in 0 until k) for (x in 0 until k) k2d[y * k + x] = (k1d[y] / sum) * (k1d[x] / sum)
            val c = img.size(1)
            val kernel = Tensor.fromFloatArray(k2d, 1L, 1L, k.toLong(), k.toLong())
                .to(device = img.device, dtype = img.dtype)
                .repeat(c, 1L, 1L, 1L)
            val pad = (k / 2).toLong()
            val padded = img.pad(longArrayOf(pad, pad, pad, pad), mode = "reflect")
            return padded.conv2d(kernel, groups = c.toInt())
        }
    }
}
