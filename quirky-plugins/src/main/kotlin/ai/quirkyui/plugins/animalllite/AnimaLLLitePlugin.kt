package ai.quirkyui.plugins.animalllite

import ai.quirkyui.core.*
import ai.quirkyui.models.samplers.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File

/**
 * Exact Kotlin port of kohya-ss's `ComfyUI-Anima-LLLite` (`AnimaLLLiteApply_sdscripts`):
 * - Shared `_Conditioning1` trunk (stride-16 conv + GroupNorm + ResBlocks + optional ASPP + 1×1 proj + LayerNorm)
 * - Per-layer v2 FiLM `LLLiteModuleDiT` injecting into Anima DiT `self_attn.{q,k,v}_proj`,
 *   `cross_attn.q_proj`, and `mlp.layer1` via [WeightStore.withLinearInputHook] inside [DiffusionModel.withForwardWrapper]
 * - Supports both 3-channel control images and 4-channel inpaint (`image + mask`)
 */
class AnimaLLLitePlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-Anima-LLLite"
    private val logger = LoggerFactory.getLogger(AnimaLLLitePlugin::class.java)

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("AnimaLLLiteApply_sdscripts") {
            displayName = "Apply Anima ControlNet-LLLite (sd-scripts)"
            category = "loaders"
            input("model", "MODEL")
            comboInput("lllite_name") { FolderPaths.listFiles("controlnet").ifEmpty { listOf("none") } }
            input("image", "IMAGE")
            floatInput("strength", default = 1.0, min = -10.0, max = 10.0, step = 0.01)
            floatInput("start_percent", default = 0.0, min = 0.0, max = 1.0, step = 0.001)
            floatInput("end_percent", default = 1.0, min = 0.0, max = 1.0, step = 0.001)
            boolInput("preserve_wrapper", default = true)
            input("mask", "MASK", required = false)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val name = inp.string("lllite_name")
                val strength = inp.double("strength", 1.0)
                if (name == "none" || strength == 0.0) return@execute NodeResult(listOf(model))

                val file = FolderPaths.resolveFile("controlnet", name)
                    ?: error("Anima LLLite weights '$name' not found in controlnet folders")
                val image = inp.require<ImageBatch>("image")
                val mask = inp.optional<Tensor>("mask")
                val startPct = inp.float("start_percent", 0.0f)
                val endPct = inp.float("end_percent", 1.0f)

                val lllite = loadWeights(file)
                val ms = model.modelSampling
                val startSigma = ms.percentToSigma(startPct)
                val endSigma = ms.percentToSigma(endPct)

                val patched = model.withForwardWrapper { x, sigma, cond, device, isNeg, next ->
                    if (sigma < endSigma || sigma > startSigma) {
                        next(x, sigma, cond, device, isNeg)
                    } else {
                        val latH = x.size(-2).toInt()
                        val latW = x.size(-1).toInt()
                        val condEmb = encodeConditioning(lllite, image, mask, latH, latW, device, x.dtype)
                        try {
                            WeightStore.withLinearInputHook({ layerPrefix, lx, dev ->
                                val modKey = mapLayerPrefixToLlliteKey(layerPrefix, lllite)
                                if (modKey != null) {
                                    applyLlliteModule(lllite, modKey, lx, condEmb, strength, dev)
                                } else lx
                            }) {
                                next(x, sigma, cond, device, isNeg)
                            }
                        } finally {
                            condEmb.close()
                        }
                    }
                }
                NodeResult(listOf(patched))
            }
        },
    )

    private data class LoadedLLLite(
        val store: WeightStore,
        val metadata: Map<String, String>,
        val condInChannels: Int,
        val maskedInput: Boolean,
        val modulePrefixes: Set<String>,
    )

    private fun loadWeights(file: File): LoadedLLLite {
        SafetensorsFile(file).use { st ->
            val store = WeightStore.loadFromSafetensors(st, file.name, floatTargetDtype = DType.BFLOAT16)
            val meta = st.metadata
            val inCh = st.entries["lllite_conditioning1.conv1.weight"]?.shape?.getOrNull(1)?.toInt() ?: 3
            val maskedInput = meta["lllite.masked_input"]?.equals("true", ignoreCase = true) == true
            val prefixes = store.keys
                .filter { it.endsWith(".down.weight") }
                .map { it.removeSuffix(".down.weight") }
                .toSet()
            logger.info("Loaded Anima LLLite '{}': inCh={}, {} module(s)", file.name, inCh, prefixes.size)
            return LoadedLLLite(store, meta, inCh, maskedInput, prefixes)
        }
    }

    private fun groupNormAuto(x: Tensor, store: WeightStore, prefix: String, device: Device): Tensor {
        val c = x.size(1).toInt()
        var g = 8
        while (g > 1 && c % g != 0) g /= 2
        return x.groupNorm(
            numGroups = g,
            weight = store.opt("$prefix.weight")?.to(device, x.dtype),
            bias = store.opt("$prefix.bias")?.to(device, x.dtype),
        )
    }

    private fun encodeConditioning(
        ll: LoadedLLLite,
        image: ImageBatch,
        mask: Tensor?,
        latH: Int,
        latW: Int,
        device: Device,
        dtype: DType,
    ): Tensor = untrackedScope {
        tensorScope {
            val paddedH = ((latH + 1) / 2) * 2
            val paddedW = ((latW + 1) / 2) * 2
            val targetH = (paddedH * 8).toLong()
            val targetW = (paddedW * 8).toLong()

            var rgb = image.tensor.slice(0, 0, 1).permute(0, 3, 1, 2).contiguous().float32()
            if (rgb.size(2) != targetH || rgb.size(3) != targetW) {
                rgb = rgb.interpolate2d(targetH, targetW, mode = "bicubic").clamp(0.0, 1.0)
            }
            rgb = (rgb * 2.0 - 1.0).to(device = device, dtype = dtype)

            val condIn = if (ll.condInChannels == 4 && mask != null) {
                var m = if (mask.ndim == 3) mask.slice(0, 0, 1).unsqueeze(1) else mask.slice(0, 0, 1)
                if (m.size(2) != targetH || m.size(3) != targetW) {
                    m = m.float32().interpolate2d(targetH, targetW, mode = "nearest")
                }
                val mBin = m.float32().to(device = device, dtype = dtype)
                val mPm1 = mBin * 2.0 - 1.0
                val rgbEff = if (ll.maskedInput) rgb * (Tensor.ones(*mBin.shape, dtype = dtype, device = device) - mBin) else rgb
                Tensor.cat(listOf(rgbEff, mPm1), dim = 1)
            } else rgb

            val s = ll.store
            val p = "lllite_conditioning1"
            var h = condIn.conv2d(s.weight("$p.conv1.weight", device, dtype), s.opt("$p.conv1.bias")?.to(device, dtype), stride = 4 to 4)
            h = groupNormAuto(h, s, "$p.norm1", device).silu()
            h = h.conv2d(s.weight("$p.conv2.weight", device, dtype), s.opt("$p.conv2.bias")?.to(device, dtype), padding = 1 to 1)
            h = groupNormAuto(h, s, "$p.norm2", device).silu()
            h = h.conv2d(s.weight("$p.conv3.weight", device, dtype), s.opt("$p.conv3.bias")?.to(device, dtype), stride = 4 to 4)
            h = groupNormAuto(h, s, "$p.norm3", device).silu()

            // ResBlocks
            var rb = 0
            while (s.contains("$p.resblocks.$rb.conv1.weight")) {
                val rp = "$p.resblocks.$rb"
                val r1 = groupNormAuto(h, s, "$rp.norm1", device).silu()
                    .conv2d(s.weight("$rp.conv1.weight", device, dtype), s.opt("$rp.conv1.bias")?.to(device, dtype), padding = 1 to 1)
                val r2 = groupNormAuto(r1, s, "$rp.norm2", device).silu()
                    .conv2d(s.weight("$rp.conv2.weight", device, dtype), s.opt("$rp.conv2.bias")?.to(device, dtype), padding = 1 to 1)
                h = h + r2
                rb++
            }

            // Optional ASPP
            if (s.contains("$p.aspp.proj.0.weight")) {
                val ap = "$p.aspp"
                val branches = mutableListOf<Tensor>()
                val dilations = intArrayOf(1, 2, 4, 8)
                var bi = 0
                while (s.contains("$ap.branches.$bi.0.weight")) {
                    val d = dilations.getOrElse(bi) { 1 }
                    val w = s.weight("$ap.branches.$bi.0.weight", device, dtype)
                    val b = s.opt("$ap.branches.$bi.0.bias")?.to(device, dtype)
                    val is1x1 = w.size(2) == 1L
                    val cOut = if (is1x1) h.conv2d(w, b) else h.conv2d(w, b, padding = d to d, dilation = d to d)
                    branches.add(groupNormAuto(cOut, s, "$ap.branches.$bi.1", device).silu())
                    bi++
                }
                val gPool = h.mean(longArrayOf(2, 3), keepDim = true)
                val gConv = gPool.conv2d(s.weight("$ap.global_conv.0.weight", device, dtype), s.opt("$ap.global_conv.0.bias")?.to(device, dtype))
                val gAct = groupNormAuto(gConv, s, "$ap.global_conv.1", device).silu()
                    .interpolate2d(h.size(2), h.size(3), mode = "bilinear")
                branches.add(gAct)
                val cat = Tensor.cat(branches, dim = 1)
                h = groupNormAuto(
                    cat.conv2d(s.weight("$ap.proj.0.weight", device, dtype), s.opt("$ap.proj.0.bias")?.to(device, dtype)),
                    s, "$ap.proj.1", device,
                ).silu()
            }

            h = h.conv2d(s.weight("$p.proj.weight", device, dtype), s.opt("$p.proj.bias")?.to(device, dtype))
            val b = h.size(0); val c = h.size(1); val hh = h.size(2); val ww = h.size(3)
            val seq = h.reshape(b, c, hh * ww).transpose(1, 2).contiguous()
            seq.layerNorm(
                longArrayOf(c),
                s.opt("$p.out_norm.weight")?.to(device, dtype),
                s.opt("$p.out_norm.bias")?.to(device, dtype),
            ).detachFromScope()
        }
    }

    private fun mapLayerPrefixToLlliteKey(layerPrefix: String, ll: LoadedLLLite): String? {
        val norm = layerPrefix.removePrefix("net.").replace('.', '_')
        if (norm in ll.modulePrefixes) return norm
        val prefixed = "lllite_anima_$norm"
        if (prefixed in ll.modulePrefixes) return prefixed
        return ll.modulePrefixes.firstOrNull { it.endsWith(norm) }
    }

    private fun applyLlliteModule(
        ll: LoadedLLLite,
        modKey: String,
        x: Tensor,
        condEmb: Tensor,
        strength: Double,
        device: Device,
    ): Tensor = tensorScope {
        val origShape = x.shape
        val is5d = x.ndim == 5
        val x3d = if (is5d) x.reshape(origShape[0], origShape[1] * origShape[2] * origShape[3], origShape[4]) else x
        if (x3d.size(1) != condEmb.size(1)) return@tensorScope x

        var cx = condEmb.to(device = device, dtype = x.dtype)
        if (x3d.size(0) != cx.size(0)) {
            if (x3d.size(0) % cx.size(0) != 0L) return@tensorScope x
            cx = cx.repeat(x3d.size(0) / cx.size(0), 1L, 1L)
        }

        val s = ll.store
        val depthEmb = s.opt("$modKey.depth_embed")?.to(device, x.dtype)
        val cxLocal = if (depthEmb != null) cx + depthEmb else cx

        val hDown = s.linear("$modKey.down", x3d, device, x.dtype).silu()
        val hMid = s.linear("$modKey.mid", Tensor.cat(listOf(hDown, cxLocal), dim = -1), device, x.dtype).silu()
        val film = s.linear("$modKey.cond_to_film", cxLocal, device, x.dtype).chunk(2, dim = -1)
        val hFilm = hMid * (film[0] + 1.0) + film[1]
        val delta = s.linear("$modKey.up", hFilm, device, x.dtype)
        val out3d = x3d + delta * strength
        if (is5d) out3d.reshape(*origShape) else out3d
    }
}
