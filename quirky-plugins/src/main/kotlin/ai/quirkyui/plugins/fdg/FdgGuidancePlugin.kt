package ai.quirkyui.plugins.fdg

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.pow

/**
 * Exact Kotlin port of `ComfyUI_FDGuidance`:
 * - `FrequencyDecoupledGuidance` (FDG Laplacian pyramid CFG)
 * - `FDG_APG_Patcher` (Frequency-Decoupled Guidance + True APG with momentum & norm clipping)
 * - `FrequencyDecoupledGuidanceAnimation` (5D video-compatible FDG)
 * - `FDG_APG_PatcherAnimation` (5D video-compatible FDG + True APG)
 */
class FdgGuidancePlugin : QuirkyPlugin {
    override val name: String = "ComfyUI_FDGuidance"

    override fun createNodes(): List<NodeDefinition> = listOf(
        fdgNode("FrequencyDecoupledGuidance", "FrequencyDecoupledGuidance", isAnimation = false),
        fdgNode("FrequencyDecoupledGuidanceAnimation", "FrequencyDecoupledGuidance (Animation)", isAnimation = true),
        fdgApgNode("FDG_APG_Patcher", "FrequencyDecoupledGuidance & True APG", isAnimation = false),
        fdgApgNode("FDG_APG_PatcherAnimation", "FrequencyDecoupledGuidance & True APG (Animation)", isAnimation = true),
    )

    private fun fdgNode(classType: String, title: String, isAnimation: Boolean): NodeDefinition = quirkyNode(classType) {
        displayName = title
        category = "Guidance/Patchers"
        input("model", "MODEL")
        boolInput("enabled", default = true)
        intInput("levels", default = 4, min = 1, max = 8)
        floatInput("freq_guidance_high", default = 8.0, min = -20.0, max = 20.0, step = 0.1)
        floatInput("freq_guidance_low", default = 1.0, min = -20.0, max = 20.0, step = 0.1)
        boolInput("apply_apg_projection", default = false)
        floatInput("parallel_weight", default = 1.0, min = -4.0, max = 4.0, step = 0.05)
        comboInput("interpolation_mode", listOf("nearest", "bilinear", "bicubic", "area", "nearest-exact"), default = "bilinear")
        output("MODEL", "MODEL")
        execute { inp ->
            val model = inp.require<DiffusionModel>("model")
            val enabled = inp.bool("enabled", true)
            val levels = inp.int("levels", 4)
            if (!enabled || levels < 1) return@execute NodeResult(listOf(model))

            val high = inp.double("freq_guidance_high", 8.0)
            val low = inp.double("freq_guidance_low", 1.0)
            val applyApg = inp.bool("apply_apg_projection", false)
            val parWeight = inp.double("parallel_weight", 1.0)
            val interp = inp.string("interpolation_mode", "bilinear")
            val scales = linspace(high, low, levels)

            val patched = model.withCfgPatch { ctx ->
                tensorScope {
                    val c4 = flattenIf5d(ctx.condDenoised, isAnimation)
                    val u4 = flattenIf5d(ctx.uncondDenoised, isAnimation)
                    val pyrC = buildLaplacianPyramid(c4.first, levels, interp)
                    val pyrU = buildLaplacianPyramid(u4.first, levels, interp)
                    val guidedPyr = List(levels) { i ->
                        var diff = pyrC[i] - pyrU[i]
                        if (applyApg) {
                            val (par, orth) = project(diff, pyrC[i])
                            diff = par * parWeight + orth
                        }
                        pyrU[i] + diff * scales[i]
                    }
                    val guided4 = reconstructFromPyramid(guidedPyr, interp)
                    unflattenIf5d(guided4, c4.second).to(dtype = ctx.condDenoised.dtype)
                }
            }
            NodeResult(listOf(patched))
        }
    }

    private fun fdgApgNode(classType: String, title: String, isAnimation: Boolean): NodeDefinition = quirkyNode(classType) {
        displayName = title
        category = "Guidance/Patchers"
        input("model", "MODEL")
        boolInput("enabled", default = true)
        intInput("levels", default = 4, min = 1, max = 8)
        floatInput("freq_guidance_high", default = 8.0, min = -20.0, max = 20.0, step = 0.1)
        floatInput("freq_guidance_low", default = 1.0, min = -20.0, max = 20.0, step = 0.1)
        floatInput("momentum", default = 0.5, min = -1.0, max = 1.0, step = 0.01)
        floatInput("eta", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
        floatInput("norm_threshold", default = 15.0, min = 0.0, max = 50.0, step = 0.1)
        floatInput("adaptive_momentum", default = 0.18, min = 0.0, max = 1.0, step = 0.01)
        comboInput("interpolation_mode", listOf("nearest", "bilinear", "bicubic", "area", "nearest-exact"), default = "bilinear")
        output("MODEL", "MODEL")
        execute { inp ->
            val model = inp.require<DiffusionModel>("model")
            val enabled = inp.bool("enabled", true)
            val levels = inp.int("levels", 4)
            if (!enabled || levels < 1) return@execute NodeResult(listOf(model))

            val scales = linspace(inp.double("freq_guidance_high", 8.0), inp.double("freq_guidance_low", 1.0), levels)
            val momentum = inp.double("momentum", 0.5)
            val eta = inp.double("eta", 1.0)
            val normThresh = inp.double("norm_threshold", 15.0)
            val adaptMom = inp.double("adaptive_momentum", 0.18)
            val interp = inp.string("interpolation_mode", "bilinear")

            val runningAvgs = arrayOfNulls<Tensor>(levels)
            var lastStep = Double.MAX_VALUE

            val patched = model.withCfgPatch { ctx ->
                val step = ctx.model.modelSampling.timestep(ctx.sigma).toDouble()
                if (lastStep < step) {
                    for (i in runningAvgs.indices) {
                        runningAvgs[i]?.let { if (!it.isClosed) it.close() }
                        runningAvgs[i] = null
                    }
                }
                lastStep = step

                tensorScope {
                    val c4 = flattenIf5d(ctx.condDenoised, isAnimation)
                    val u4 = flattenIf5d(ctx.uncondDenoised, isAnimation)
                    val pyrC = buildLaplacianPyramid(c4.first, levels, interp)
                    val pyrU = buildLaplacianPyramid(u4.first, levels, interp)

                    val guidedPyr = List(levels) { i ->
                        val diff = pyrC[i] - pyrU[i]
                        var curMom = momentum
                        if (adaptMom > 0.0) {
                            var sc = momentum - momentum * adaptMom.pow(4.0) * (1000.0 - step)
                            if (momentum < 0.0 && sc > 0.0) sc = 0.0
                            else if (momentum > 0.0 && sc < 0.0) sc = 0.0
                            curMom = sc
                        }
                        val prev = runningAvgs[i]
                        var refined = if (prev != null && !prev.isClosed && prev.shape.contentEquals(diff.shape)) {
                            diff + prev.to(device = diff.device, dtype = diff.dtype) * curMom
                        } else {
                            diff
                        }
                        runningAvgs[i]?.let { if (!it.isClosed) it.close() }
                        runningAvgs[i] = untrackedScope { refined.cpu() }

                        if (normThresh > 0.0) {
                            val norm = (refined.float32().pow(2.0).sum(longArrayOf(1, 2, 3), keepDim = true) + 1e-12).sqrt()
                            val scaleFactor = (normThresh / norm.itemDouble().coerceAtLeast(1e-8)).coerceAtMost(1.0)
                            refined = refined * scaleFactor
                        }
                        val (par, orth) = project(refined, pyrC[i])
                        val combinedDiff = orth + par * eta
                        pyrU[i] + combinedDiff * scales[i]
                    }

                    val guided4 = reconstructFromPyramid(guidedPyr, interp)
                    unflattenIf5d(guided4, c4.second).to(dtype = ctx.condDenoised.dtype)
                }
            }
            NodeResult(listOf(patched))
        }
    }

    companion object {
        private fun linspace(start: Double, end: Double, count: Int): DoubleArray =
            if (count <= 1) doubleArrayOf(start)
            else DoubleArray(count) { i -> start + (end - start) * (i.toDouble() / (count - 1)) }

        private fun flattenIf5d(t: Tensor, allow5d: Boolean): Pair<Tensor, LongArray?> {
            if (!allow5d && t.ndim != 5) return t to null
            if (t.ndim != 5) return t to null
            val shape = t.shape
            val b = shape[0]; val c = shape[1]; val f = shape[2]; val h = shape[3]; val w = shape[4]
            val flat = t.permute(0, 2, 1, 3, 4).contiguous().reshape(b * f, c, h, w)
            return flat to shape
        }

        private fun unflattenIf5d(t: Tensor, origShape: LongArray?): Tensor {
            if (origShape == null) return t
            val b = origShape[0]; val c = origShape[1]; val f = origShape[2]; val h = origShape[3]; val w = origShape[4]
            return t.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        }

        private fun project(a: Tensor, b: Tensor): Pair<Tensor, Tensor> {
            val a32 = a.float32()
            val b32 = b.float32()
            val bFlat = b32.reshape(b32.size(0), -1L)
            val bNorm = bFlat.l2Normalize(dim = -1, eps = 1e-12).reshape(*b32.shape)
            val dot = (a32 * bNorm).sum(longArrayOf(1, 2, 3), keepDim = true)
            val par = dot * bNorm
            val orth = a32 - par
            return par.to(dtype = a.dtype) to orth.to(dtype = a.dtype)
        }

        private fun gaussianBlur5x5(x: Tensor): Tensor {
            val c = x.size(1)
            val k1d = FloatArray(5) { i ->
                val d = i - 2.0
                exp(-(d * d) / 2.0).toFloat()
            }
            val s = k1d.sum()
            val k2d = FloatArray(25)
            for (y in 0 until 5) for (xx in 0 until 5) k2d[y * 5 + xx] = (k1d[y] / s) * (k1d[xx] / s)
            val kern = Tensor.fromFloatArray(k2d, 1L, 1L, 5L, 5L).to(device = x.device, dtype = x.dtype).repeat(c, 1L, 1L, 1L)
            return x.conv2d(kern, padding = 2 to 2, groups = c.toInt())
        }

        private fun pyrDown(x: Tensor, mode: String): Tensor {
            val b = gaussianBlur5x5(x)
            val nh = max(1L, b.size(2) / 2)
            val nw = max(1L, b.size(3) / 2)
            return b.interpolate2d(nh, nw, mode = mode)
        }

        private fun pyrUp(x: Tensor, outH: Long, outW: Long, mode: String): Tensor {
            val up = x.interpolate2d(outH, outW, mode = mode)
            return gaussianBlur5x5(up)
        }

        private fun buildLaplacianPyramid(x: Tensor, levels: Int, mode: String): List<Tensor> {
            val pyr = ArrayList<Tensor>(levels)
            var cur = x
            for (i in 0 until levels - 1) {
                val down = pyrDown(cur, mode)
                val up = pyrUp(down, cur.size(2), cur.size(3), mode)
                pyr.add(cur - up)
                cur = down
            }
            pyr.add(cur)
            return pyr
        }

        private fun reconstructFromPyramid(pyr: List<Tensor>, mode: String): Tensor {
            var cur = pyr.last()
            for (i in pyr.size - 2 downTo 0) {
                val up = pyrUp(cur, pyr[i].size(2), pyr[i].size(3), mode)
                cur = up + pyr[i]
            }
            return cur
        }
    }
}
