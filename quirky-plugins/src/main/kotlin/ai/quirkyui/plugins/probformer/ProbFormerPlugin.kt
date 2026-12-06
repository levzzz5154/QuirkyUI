package ai.quirkyui.plugins.probformer

import ai.quirkyui.core.*
import ai.quirkyui.models.probformer.ProbFormerEngine
import ai.quirkyui.models.samplers.DiffusionModel
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.Device

/**
 * Native Kotlin + LibTorch implementation of **ProbFormer: Probabilistic Transformers for Generative Models**
 * (Hyunsoo Lee et al., arXiv:2612.05810, https://hleephilip.github.io/ProbFormer/).
 *
 * Provides three composable ComfyUI / QuirkyUI nodes:
 * - `ProbFormerImageRefine`: training-free uncertainty-guided image refinement (Eq. 8-13)
 * - `ProbFormerImageDiversify`: training-free intermediate probabilistic token diversification (Eq. 14)
 * - `ProbFormerUncertaintyMap`: spatial uncertainty heatmap & refinement mask visualizer (Fig. 3 & Appendix C.1)
 */
class ProbFormerPlugin : QuirkyPlugin {
    override val name: String = "ProbFormer"

    override fun createNodes(): List<NodeDefinition> = listOf(
        refineNode(),
        diversifyNode(),
        uncertaintyMapNode(),
    )

    private fun refineNode(): NodeDefinition = quirkyNode("ProbFormerImageRefine") {
        displayName = "ProbFormer Image Refine"
        category = "sampling/probformer"
        description = "Training-free ProbFormer uncertainty-guided refinement (arXiv:2612.05810): estimates token " +
            "uncertainty at an intermediate Transformer block, analytically propagates moments & CFG covariance " +
            "to the output, selects the highest-uncertainty regions, and applies a masked clean-component update."
        input("model", "MODEL")
        boolInput("enabled", default = true)
        floatInput("boundary_fraction", default = 0.25, min = 0.0, max = 0.95, step = 0.05)
        floatInput("mask_fraction", default = 0.4, min = 0.05, max = 1.0, step = 0.05)
        floatInput("refine_step_fraction", default = 0.1, min = 0.0, max = 1.0, step = 0.02)
        intInput("num_candidates", default = 4, min = 2, max = 16)
        floatInput("strength", default = 1.0, min = 0.0, max = 2.0, step = 0.05)
        comboInput("resolution", listOf("patch", "latent"), default = "patch")
        intInput("query_chunk", default = 64, min = 8, max = 512, step = 8)
        output("MODEL", "MODEL")
        execute { inp ->
            val model = inp.require<DiffusionModel>("model")
            val enabled = inp.bool("enabled", true)
            val strength = inp.double("strength", 1.0)
            if (!enabled || strength <= 0.0) {
                return@execute NodeResult(listOf(model))
            }
            val patch = ProbFormerEngine.createRefinePatch(
                boundaryFraction = inp.double("boundary_fraction", 0.25),
                maskFraction = inp.double("mask_fraction", 0.4),
                refineStepFraction = inp.double("refine_step_fraction", 0.1),
                numCandidates = inp.int("num_candidates", 4),
                strength = strength,
                resolution = inp.string("resolution", "patch"),
                queryChunk = inp.int("query_chunk", 64),
            )
            NodeResult(listOf(model.withPostStepPatch(patch)))
        }
    }

    private fun diversifyNode(): NodeDefinition = quirkyNode("ProbFormerImageDiversify") {
        displayName = "ProbFormer Image Diversify"
        category = "sampling/probformer"
        description = "Training-free ProbFormer token diversification (arXiv:2612.05810): initializes token variance " +
            "at an early block, propagates uncertainty analytically to a mid-depth block, and samples intermediate " +
            "image tokens from N(h, alpha^2 * Diag(u)) during early denoising steps."
        input("model", "MODEL")
        boolInput("enabled", default = true)
        floatInput("init_depth_fraction", default = 0.1, min = 0.0, max = 0.9, step = 0.05)
        floatInput("sample_depth_fraction", default = 0.5, min = 0.05, max = 0.95, step = 0.05)
        intInput("sample_block_override", default = -1, min = -1, max = 128)
        intInput("start_step", default = 1, min = 0, max = 100)
        intInput("end_step", default = 3, min = 0, max = 100)
        intInput("num_candidates", default = 4, min = 2, max = 16)
        floatInput("strength", default = 15.0, min = 0.0, max = 100.0, step = 0.5)
        intInput("token_seed", default = 0, min = 0, max = Int.MAX_VALUE.toLong())
        intInput("candidate_seed", default = 0, min = 0, max = Int.MAX_VALUE.toLong())
        boolInput("mix_sampler_seed", default = false)
        boolInput("apply_to_uncond", default = false)
        intInput("query_chunk", default = 64, min = 8, max = 512, step = 8)
        output("MODEL", "MODEL")
        execute { inp ->
            val model = inp.require<DiffusionModel>("model")
            val enabled = inp.bool("enabled", true)
            val strength = inp.float("strength", 15.0f)
            if (!enabled || strength <= 0f) {
                return@execute NodeResult(listOf(model))
            }
            val wrapper = ProbFormerEngine.createDiversifyWrapper(
                initDepthFraction = inp.double("init_depth_fraction", 0.1),
                sampleDepthFraction = inp.double("sample_depth_fraction", 0.5),
                sampleBlockOverride = inp.int("sample_block_override", -1),
                startStep = inp.int("start_step", 1),
                endStep = inp.int("end_step", 3),
                numCandidates = inp.int("num_candidates", 4),
                strength = strength,
                tokenSeed = inp.long("token_seed", 0L),
                candidateSeed = inp.long("candidate_seed", 0L),
                mixSamplerSeed = inp.bool("mix_sampler_seed", false),
                applyToUncond = inp.bool("apply_to_uncond", false),
                queryChunk = inp.int("query_chunk", 64),
                targetModel = model,
            )
            NodeResult(listOf(model.withForwardWrapper(wrapper)))
        }
    }

    private fun uncertaintyMapNode(): NodeDefinition = quirkyNode("ProbFormerUncertaintyMap") {
        displayName = "ProbFormer Uncertainty Map"
        category = "sampling/probformer"
        description = "Computes the ProbFormer spatial uncertainty heatmap (Appendix C.1 log-normalized inferno map) " +
            "and top-k binary refinement mask for a given model, latent, and conditioning."
        input("model", "MODEL")
        input("latent", "LATENT")
        input("positive", "CONDITIONING")
        input("negative", "CONDITIONING", required = false)
        intInput("seed", default = 0, min = 0, max = Int.MAX_VALUE.toLong())
        floatInput("step_percent", default = 0.1, min = 0.01, max = 0.99, step = 0.01)
        floatInput("cfg", default = 4.0, min = 1.0, max = 30.0, step = 0.5)
        floatInput("boundary_fraction", default = 0.25, min = 0.0, max = 0.95, step = 0.05)
        floatInput("mask_fraction", default = 0.4, min = 0.05, max = 1.0, step = 0.05)
        intInput("num_candidates", default = 4, min = 2, max = 16)
        comboInput("resolution", listOf("patch", "latent"), default = "patch")
        intInput("query_chunk", default = 64, min = 8, max = 512, step = 8)
        output("UNCERTAINTY_IMAGE", "IMAGE")
        output("REFINE_MASK", "MASK")
        output("SCORE_MASK", "MASK")
        execute { inp ->
            val model = inp.require<DiffusionModel>("model")
            val latent = inp.require<Latent>("latent")
            val positive = inp.require<Conditioning>("positive")
            val negative = inp.optional<Conditioning>("negative")
            val (heatmap, refineMask, scoreMask) = ProbFormerEngine.computeUncertaintyVisualization(
                model = model,
                latentSamples = latent.samples,
                positive = positive,
                negative = negative,
                stepPercent = inp.float("step_percent", 0.1f),
                cfgScale = inp.float("cfg", 4.0f),
                seed = inp.long("seed", 0L),
                boundaryFraction = inp.double("boundary_fraction", 0.25),
                maskFraction = inp.double("mask_fraction", 0.4),
                numCandidates = inp.int("num_candidates", 4),
                resolution = inp.string("resolution", "patch"),
                queryChunk = inp.int("query_chunk", 64),
                device = Device.default(),
            )
            NodeResult(listOf(ImageBatch(heatmap), refineMask, scoreMask))
        }
    }
}
