package ai.quirkyui.models.samplers

import ai.quirkyui.core.FolderPaths
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.sdxl.SdxlLoader
import ai.quirkyui.models.sdxl.SdxlUnet
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.pow

/**
 * ComfyUI-compatible LoRA Hook & Keyframe scheduling types (`HOOKS` / `HOOK_KEYFRAMES`).
 */
data class HookKeyframe(
    val strengthMult: Float = 1.0f,
    val startPercent: Float = 0.0f,
)

data class HookKeyframeGroup(
    val keyframes: List<HookKeyframe> = emptyList(),
) {
    /** Evaluates the active strength multiplier at normalized sampling progress `percent` in `[0.0, 1.0]`. */
    fun strengthAtPercent(percent: Float): Float {
        if (keyframes.isEmpty()) return 1.0f
        val sorted = keyframes.sortedBy { it.startPercent }
        var active: HookKeyframe? = null
        for (kf in sorted) {
            if (kf.startPercent <= percent + 1e-6f) {
                active = kf
            } else {
                break
            }
        }
        return active?.strengthMult ?: 0.0f
    }

    fun plus(kf: HookKeyframe): HookKeyframeGroup = HookKeyframeGroup(keyframes + kf)

    companion object {
        val ALWAYS_ON = HookKeyframeGroup(listOf(HookKeyframe(1.0f, 0.0f)))

        fun interpolated(
            strengthStart: Float,
            strengthEnd: Float,
            startPercent: Float,
            endPercent: Float,
            interpolation: String = "linear",
            keyframesCount: Int = 5,
        ): HookKeyframeGroup {
            val count = keyframesCount.coerceAtLeast(2)
            val list = ArrayList<HookKeyframe>(count)
            for (i in 0 until count) {
                val u = i.toFloat() / (count - 1).toFloat()
                val eased = when (interpolation.lowercase()) {
                    "ease_in" -> u.toDouble().pow(2.0).toFloat()
                    "ease_out" -> (1.0 - (1.0 - u).toDouble().pow(2.0)).toFloat()
                    "ease_in_out" -> (0.5 * (1.0 - cos(PI * u))).toFloat()
                    else -> u // linear
                }
                val pct = startPercent + (endPercent - startPercent) * u
                val str = strengthStart + (strengthEnd - strengthStart) * eased
                list.add(HookKeyframe(strengthMult = str, startPercent = pct.coerceIn(0f, 1f)))
            }
            return HookKeyframeGroup(list)
        }
    }
}

data class LoraHookSpec(
    val loraName: String,
    val strengthModel: Float = 1.0f,
    val strengthClip: Float = 1.0f,
    val keyframes: HookKeyframeGroup = HookKeyframeGroup.ALWAYS_ON,
)

data class HookGroup(
    val hooks: List<LoraHookSpec> = emptyList(),
) {
    fun withKeyframes(kf: HookKeyframeGroup): HookGroup =
        HookGroup(hooks.map { it.copy(keyframes = kf) })

    fun combine(other: HookGroup?): HookGroup =
        if (other == null) this else HookGroup(hooks + other.hooks)

    /**
     * Applies this [HookGroup] to a [DiffusionModel] with timestep-aware interpolation:
     * pre-applies each LoRA at its base strength on a cloned model view and blends the
     * hooked model output with the base model output according to the active keyframe
     * multiplier at each denoising step's sigma progress!
     */
    fun applyToModel(baseModel: DiffusionModel): DiffusionModel {
        val activeHooks = hooks.filter { it.strengthModel != 0f && it.loraName.isNotBlank() && it.loraName != "none" }
        if (activeHooks.isEmpty()) return baseModel

        val hookPairs: List<Pair<DiffusionModel, HookKeyframeGroup>> = activeHooks.mapNotNull { spec ->
            val loraFile = FolderPaths.resolveFile("loras", spec.loraName) ?: return@mapNotNull null
            val patched: DiffusionModel? = when (baseModel.unwrapBaseModel()) {
                is SdxlUnet -> SdxlLoader.applyLora(baseModel, null, loraFile, spec.strengthModel, 0f).first
                else -> MossLoader.applyLoraAuto(baseModel, null, loraFile, spec.strengthModel, 0f).first
            }
            patched?.let { it to spec.keyframes }
        }
        if (hookPairs.isEmpty()) return baseModel

        return baseModel.withForwardWrapper { x, sigma, cond, device, isNegative, baseForward ->
            val progress = sigmaToProgress(baseModel.modelSampling, sigma)
            val weights = hookPairs.map { (_, kf) -> kf.strengthAtPercent(progress) }
            val totalWeight = weights.sum()
            if (totalWeight <= 1e-6f) {
                baseForward(x, sigma, cond, device, isNegative)
            } else if (hookPairs.size == 1 && kotlin.math.abs(weights[0] - 1.0f) <= 1e-4f) {
                hookPairs[0].first.forward(x, sigma, cond, device, isNegative)
            } else {
                // Blend base + weighted delta from each active hooked LoRA model
                val baseOut = baseForward(x, sigma, cond, device, isNegative)
                var acc = baseOut
                for (idx in hookPairs.indices) {
                    val w = weights[idx]
                    if (kotlin.math.abs(w) <= 1e-6f) continue
                    val hookOut = hookPairs[idx].first.forward(x, sigma, cond, device, isNegative)
                    val delta = hookOut - baseOut
                    val scaled = delta * w.toDouble()
                    val next = acc + scaled
                    hookOut.close(); delta.close(); scaled.close()
                    if (acc !== baseOut) acc.close()
                    acc = next
                }
                if (acc !== baseOut) baseOut.close()
                acc
            }
        }
    }

    companion object {
        fun sigmaToProgress(sampling: ModelSampling, sigma: Float): Float {
            val sMax = sampling.sigmaMax.coerceAtLeast(1e-6f)
            val sMin = sampling.sigmaMin
            return if (sMax > sMin) {
                ((sMax - sigma) / (sMax - sMin)).coerceIn(0f, 1f)
            } else 0f
        }
    }
}
