package ai.quirkyui.plugins.detaildaemon

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.*

/**
 * Exact Kotlin port of `comfyui-detail-daemon`:
 * - `DetailDaemonSamplerNode`
 * - `LyingSigmaSampler`
 * - `MultiplySigmas`
 * - `DetailDaemonGraphSigmasNode`
 */
class DetailDaemonPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-Detail-Daemon"

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("DetailDaemonSamplerNode") {
            displayName = "Detail Daemon Sampler"
            category = "sampling/custom_sampling/samplers"
            description = "Adjusts the sigma passed to the model per step using a smooth detail schedule."
            input("sampler", "SAMPLER")
            floatInput("detail_amount", default = 0.1, min = -5.0, max = 5.0, step = 0.01)
            floatInput("start", default = 0.2, min = 0.0, max = 1.0, step = 0.01)
            floatInput("end", default = 0.8, min = 0.0, max = 1.0, step = 0.01)
            floatInput("bias", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            floatInput("exponent", default = 1.0, min = 0.0, max = 10.0, step = 0.05)
            floatInput("start_offset", default = 0.0, min = -1.0, max = 1.0, step = 0.01)
            floatInput("end_offset", default = 0.0, min = -1.0, max = 1.0, step = 0.01)
            floatInput("fade", default = 0.0, min = 0.0, max = 1.0, step = 0.05)
            boolInput("smooth", default = true)
            floatInput("cfg_scale_override", default = 0.0, min = 0.0, max = 100.0, step = 0.5, round = 0.01)
            output("SAMPLER", "SAMPLER")
            execute { inp ->
                val baseSampler = inp.require<SamplerSpec>("sampler")
                val amount = inp.double("detail_amount", 0.1)
                val start = inp.double("start", 0.2)
                val end = inp.double("end", 0.8)
                val bias = inp.double("bias", 0.5)
                val exponent = inp.double("exponent", 1.0)
                val startOff = inp.double("start_offset", 0.0)
                val endOff = inp.double("end_offset", 0.0)
                val fade = inp.double("fade", 0.0)
                val smooth = inp.bool("smooth", true)
                val cfgOverride = inp.double("cfg_scale_override", 0.0)

                val wrapped = SamplerSpec(
                    samplerName = "detail_daemon(${baseSampler.samplerName})",
                    customSampler = SamplerImpl { ctx ->
                        val steps = (ctx.sigmas.size - 1).coerceAtLeast(1)
                        val schedule = makeDetailDaemonSchedule(steps, start, end, bias, amount, exponent, startOff, endOff, fade, smooth)
                        val cfgScale = if (cfgOverride > 0.0) cfgOverride else ctx.cfgScale.toDouble()
                        val sigmaMax = ctx.sigmas.firstOrNull()?.toDouble() ?: 1.0
                        val sigmaMin = (ctx.sigmas.lastOrNull()?.toDouble() ?: 0.0) + 1e-5
                        val wrappedCtx = ctx.withModelSigmaTransform { sigma, _, _ ->
                            val sf = sigma.toDouble()
                            if (sf !in sigmaMin..sigmaMax) {
                                sigma
                            } else {
                                val adj = getDdSchedule(sf, ctx.sigmas, schedule) * 0.1
                                (sf * max(1e-6, 1.0 - adj * cfgScale)).toFloat()
                            }
                        }
                        baseSampler.resolve().sample(wrappedCtx)
                    },
                )
                NodeResult(listOf(wrapped))
            }
        },

        quirkyNode("LyingSigmaSampler") {
            displayName = "Lying Sigma Sampler"
            category = "sampling/custom_sampling/samplers"
            input("sampler", "SAMPLER")
            floatInput("dishonesty_factor", default = -0.05, min = -0.999, max = 0.999, step = 0.01)
            floatInput("start_percent", default = 0.1, min = 0.0, max = 1.0, step = 0.01)
            floatInput("end_percent", default = 0.9, min = 0.0, max = 1.0, step = 0.01)
            output("SAMPLER", "SAMPLER")
            execute { inp ->
                val baseSampler = inp.require<SamplerSpec>("sampler")
                val factor = inp.double("dishonesty_factor", -0.05)
                val startPct = inp.float("start_percent", 0.1f)
                val endPct = inp.float("end_percent", 0.9f)

                val wrapped = SamplerSpec(
                    samplerName = "lying_sigma(${baseSampler.samplerName})",
                    customSampler = SamplerImpl { ctx ->
                        val ms = ctx.model.modelSampling
                        val startSigma = ms.percentToSigma(startPct)
                        val endSigma = ms.percentToSigma(endPct)
                        val wrappedCtx = ctx.withModelSigmaTransform { sigma, _, _ ->
                            if (sigma in endSigma..startSigma) {
                                (sigma * (1.0 + factor)).coerceAtLeast(1e-6).toFloat()
                            } else sigma
                        }
                        baseSampler.resolve().sample(wrappedCtx)
                    },
                )
                NodeResult(listOf(wrapped))
            }
        },

        quirkyNode("MultiplySigmas") {
            displayName = "Multiply Sigmas (stateless)"
            category = "sampling/custom_sampling/sigmas"
            input("sigmas", "SIGMAS")
            floatInput("factor", default = 1.0, min = 0.0, max = 100.0, step = 0.001)
            floatInput("start", default = 0.0, min = 0.0, max = 1.0, step = 0.001)
            floatInput("end", default = 1.0, min = 0.0, max = 1.0, step = 0.001)
            output("SIGMAS", "SIGMAS")
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val factor = inp.double("factor", 1.0)
                val start = inp.double("start", 0.0)
                val end = inp.double("end", 1.0)
                val out = s.sigmas.copyOf()
                val startIdx = (start * out.size).toInt().coerceIn(0, out.size)
                val endIdx = (end * out.size).toInt().coerceIn(startIdx, out.size)
                for (i in startIdx until endIdx) {
                    out[i] = (out[i] * factor).toFloat()
                }
                NodeResult(listOf(SigmasSpec(out, s.denoise)))
            }
        },

        quirkyNode("DetailDaemonGraphSigmasNode") {
            displayName = "Detail Daemon Graph Sigmas"
            category = "sampling/custom_sampling/sigmas"
            isOutputNode = true
            input("sigmas", "SIGMAS")
            floatInput("detail_amount", default = 0.1, min = -5.0, max = 5.0, step = 0.01)
            floatInput("start", default = 0.2, min = 0.0, max = 1.0, step = 0.01)
            floatInput("end", default = 0.8, min = 0.0, max = 1.0, step = 0.01)
            floatInput("bias", default = 0.5, min = 0.0, max = 1.0, step = 0.01)
            floatInput("exponent", default = 1.0, min = 0.0, max = 10.0, step = 0.05)
            floatInput("start_offset", default = 0.0, min = -1.0, max = 1.0, step = 0.01)
            floatInput("end_offset", default = 0.0, min = -1.0, max = 1.0, step = 0.01)
            floatInput("fade", default = 0.0, min = 0.0, max = 1.0, step = 0.05)
            boolInput("smooth", default = true)
            floatInput("cfg_scale", default = 1.0, min = 0.0, max = 100.0, step = 0.5, round = 0.01)
            execute { inp ->
                val s = inp.require<SigmasSpec>("sigmas")
                val steps = (s.sigmas.size - 1).coerceAtLeast(1)
                val schedule = makeDetailDaemonSchedule(
                    steps = steps,
                    start = inp.double("start", 0.2),
                    end = inp.double("end", 0.8),
                    bias = inp.double("bias", 0.5),
                    amount = inp.double("detail_amount", 0.1),
                    exponent = inp.double("exponent", 1.0),
                    startOffset = inp.double("start_offset", 0.0),
                    endOffset = inp.double("end_offset", 0.0),
                    fade = inp.double("fade", 0.0),
                    smooth = inp.bool("smooth", true),
                )
                val img = plotScheduleImage(schedule)
                val filename = "detail_daemon_${System.currentTimeMillis()}.png"
                val outFile = File(FolderPaths.tempDir, filename)
                ImageIO.write(img, "png", outFile)
                val ui = buildJsonObject {
                    put("images", buildJsonArray {
                        add(buildJsonObject {
                            put("filename", filename)
                            put("subfolder", "")
                            put("type", "temp")
                        })
                    })
                }
                NodeResult(emptyList(), ui = ui)
            }
        },
    )

    companion object {
        fun makeDetailDaemonSchedule(
            steps: Int,
            start: Double,
            end: Double,
            bias: Double,
            amount: Double,
            exponent: Double,
            startOffset: Double,
            endOffset: Double,
            fade: Double,
            smooth: Boolean,
        ): DoubleArray {
            if (steps <= 0) return DoubleArray(0)
            val s = min(start, end)
            val mid = s + bias * (end - s)
            val mult = DoubleArray(steps)
            val startIdx = (s * (steps - 1)).roundToInt().coerceIn(0, steps - 1)
            val midIdx = (mid * (steps - 1)).roundToInt().coerceIn(startIdx, steps - 1)
            val endIdx = (end * (steps - 1)).roundToInt().coerceIn(midIdx, steps - 1)

            val nStart = midIdx - startIdx + 1
            for (i in 0 until nStart) {
                var v = if (nStart <= 1) 0.0 else i.toDouble() / (nStart - 1)
                if (smooth) v = 0.5 * (1.0 - cos(v * PI))
                v = v.pow(exponent)
                mult[startIdx + i] = v * (amount - startOffset) + startOffset
            }

            val nEnd = endIdx - midIdx + 1
            for (i in 0 until nEnd) {
                var v = if (nEnd <= 1) 1.0 else 1.0 - i.toDouble() / (nEnd - 1)
                if (smooth) v = 0.5 * (1.0 - cos(v * PI))
                v = v.pow(exponent)
                mult[midIdx + i] = v * (amount - endOffset) + endOffset
            }

            for (i in 0 until startIdx) mult[i] = startOffset
            for (i in (endIdx + 1) until steps) mult[i] = endOffset
            val fadeScale = 1.0 - fade
            for (i in mult.indices) mult[i] *= fadeScale
            return mult
        }

        fun getDdSchedule(sigma: Double, sigmas: FloatArray, schedule: DoubleArray): Double {
            if (schedule.size < 2 || sigmas.size < 2 || sigma <= 0.0 || sigma < sigmas.last() || sigma > sigmas.first()) {
                return 0.0
            }
            var bestIdx = 0
            var bestDelta = Double.MAX_VALUE
            for (i in 0 until min(sigmas.size - 1, schedule.size)) {
                val d = abs(sigmas[i].toDouble() - sigma)
                if (d < bestDelta) {
                    bestDelta = d
                    bestIdx = i
                }
            }
            if ((bestIdx == 0 && sigma >= sigmas[0]) || (bestIdx == schedule.lastIndex && sigma <= sigmas[sigmas.size - 2]) || bestDelta == 0.0) {
                return schedule[bestIdx]
            }
            val (idxLow, idxHigh) = if (sigma > sigmas[bestIdx]) bestIdx to (bestIdx - 1) else (bestIdx + 1) to bestIdx
            val nLow = sigmas[idxLow.coerceIn(0, sigmas.lastIndex)].toDouble()
            val nHigh = sigmas[idxHigh.coerceIn(0, sigmas.lastIndex)].toDouble()
            if (abs(nHigh - nLow) < 1e-12) return schedule[idxLow.coerceIn(0, schedule.lastIndex)]
            val ratio = ((sigma - nLow) / (nHigh - nLow)).coerceIn(0.0, 1.0)
            val a = schedule[idxLow.coerceIn(0, schedule.lastIndex)]
            val b = schedule[idxHigh.coerceIn(0, schedule.lastIndex)]
            return a + (b - a) * ratio
        }

        private fun plotScheduleImage(schedule: DoubleArray): BufferedImage {
            val w = 600; val h = 400
            val img = BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
            val g = img.createGraphics()
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
            g.color = Color(24, 26, 32)
            g.fillRect(0, 0, w, h)
            val padL = 55; val padR = 25; val padT = 38; val padB = 42
            val pw = w - padL - padR; val ph = h - padT - padB

            // Grid
            g.color = Color(48, 52, 64)
            for (k in 0..4) {
                val y = padT + (ph * k) / 4
                g.drawLine(padL, y, padL + pw, y)
            }
            // Zero line
            val zeroY = padT + ph / 2
            g.color = Color(90, 96, 112)
            g.drawLine(padL, zeroY, padL + pw, zeroY)

            // Curve
            val maxAbs = max(1.0, schedule.maxOfOrNull { abs(it) } ?: 1.0)
            g.color = Color(96, 185, 255)
            g.stroke = BasicStroke(2.5f)
            for (i in 0 until schedule.size - 1) {
                val x1 = padL + (pw * i) / max(1, schedule.size - 1)
                val x2 = padL + (pw * (i + 1)) / max(1, schedule.size - 1)
                val y1 = zeroY - ((schedule[i] / maxAbs) * (ph * 0.45)).roundToInt()
                val y2 = zeroY - ((schedule[i + 1] / maxAbs) * (ph * 0.45)).roundToInt()
                g.drawLine(x1, y1, x2, y2)
            }

            g.color = Color(220, 224, 232)
            g.font = Font("SansSerif", Font.BOLD, 14)
            g.drawString("Detail Daemon Adjustment Schedule (${schedule.size} steps)", padL, 24)
            g.dispose()
            return img
        }
    }
}
