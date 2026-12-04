package ai.quirkyui.models.samplers

import ai.quirkyui.core.FolderPaths
import ai.quirkyui.core.ImageBatch
import ai.quirkyui.core.ImageCodec
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.awt.image.BufferedImage
import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * Pure Kotlin + LibTorch implementation of ComfyUI's **TAESD** (Tiny AutoEncoder for Stable Diffusion)
 * neural live latent preview decoder (`taesd_decoder`, `taesdxl_decoder`, `taef1_decoder`, `taew2_1`).
 *
 * Auto-discovers `.safetensors` TAESD weights from `models/vae_approx/` (standard ComfyUI folder)
 * and gracefully returns `null` if unavailable so callers fall back to fast linear RGB projection.
 */
object TaesdPreviewDecoder {
    private val logger = LoggerFactory.getLogger(TaesdPreviewDecoder::class.java)

    private class LoadedTaesd(
        val file: File,
        val weights: WeightStore,
        val latentChannels: Int,
        val isSingleFileFormat: Boolean,
    )

    private val cache = ConcurrentHashMap<Int, LoadedTaesd>()
    private val missingChannels = ConcurrentHashMap.newKeySet<Int>()

    fun clearCache() {
        cache.values.forEach { runCatching { it.weights.close() } }
        cache.clear()
        missingChannels.clear()
    }

    private fun findTaesdFile(latentChannels: Int): File? {
        val candidates = FolderPaths.listFiles("vae_approx")
            .filter { it.endsWith(".safetensors", ignoreCase = true) }
        if (candidates.isEmpty()) return null

        val preferredPatterns = when (latentChannels) {
            4 -> listOf("taesdxl_decoder", "taesd_decoder", "taesdxl", "taesd")
            16 -> listOf("taef1_decoder", "taesd3_decoder", "taew2_1", "taef1", "taesd3")
            else -> listOf("tae")
        }
        for (pat in preferredPatterns) {
            val hit = candidates.firstOrNull { it.contains(pat, ignoreCase = true) }
            if (hit != null) return FolderPaths.resolveFile("vae_approx", hit)
        }
        return null
    }

    private fun getOrLoad(latentChannels: Int): LoadedTaesd? {
        cache[latentChannels]?.let { return it }
        if (latentChannels in missingChannels) return null

        val file = findTaesdFile(latentChannels)
        if (file == null || !file.isFile) {
            missingChannels.add(latentChannels)
            return null
        }

        return runCatching {
            SafetensorsFile(file).use { st ->
                val hasPrefix = st.keys.any { it.startsWith("decoder.") }
                val firstWeightKey = if (hasPrefix) "decoder.layers.1.weight" else "1.weight"
                val altFirstKey = if (hasPrefix) "decoder.layers.0.weight" else "0.weight"
                val wEntry = st.entries[firstWeightKey] ?: st.entries[altFirstKey]
                val inCh = wEntry?.shape?.getOrNull(1)?.toInt() ?: latentChannels
                if (inCh != latentChannels) {
                    missingChannels.add(latentChannels)
                    return@runCatching null
                }
                val ws = WeightStore.loadFromSafetensors(st, file.name, floatTargetDtype = DType.FLOAT32)
                val loaded = LoadedTaesd(file, ws, latentChannels, isSingleFileFormat = hasPrefix)
                cache[latentChannels] = loaded
                logger.info("Loaded TAESD neural preview decoder '{}' ({}ch)", file.name, latentChannels)
                loaded
            }
        }.onFailure {
            logger.warn("Failed to load TAESD decoder '{}': {}", file.name, it.message)
            missingChannels.add(latentChannels)
        }.getOrNull()
    }

    /**
     * Decodes `[B, C, H, W]` (or `[B, C, T, H, W]`) latent tensor using TAESD into a preview [BufferedImage],
     * or returns `null` if no matching TAESD weight file is installed in `models/vae_approx`.
     */
    fun decodePreview(latent: Tensor, latentChannels: Int): BufferedImage? {
        val taesd = getOrLoad(latentChannels) ?: return null
        return runCatching {
            tensorScope {
                val dev = latent.device
                val x4d = if (latent.ndim == 5) latent.select(2, 0) else latent
                var x = x4d.slice(0, 0, 1).to(device = dev, dtype = DType.FLOAT32)
                // Standard TAESD Clamp(3 * tanh(x / 3))
                x = (x / 3.0).tanh() * 3.0

                val prefix = if (taesd.isSingleFileFormat) "decoder.layers." else ""
                val keys = taesd.weights.keys

                // Discover sequential layer indices present in the safetensors file (handles both taesd & taesdxl layouts)
                val layerIndices = keys
                    .filter { it.startsWith(prefix) }
                    .mapNotNull { it.removePrefix(prefix).substringBefore('.').toIntOrNull() }
                    .distinct()
                    .sorted()

                for (idx in layerIndices) {
                    val base = "$prefix$idx"
                    when {
                        "$base.conv.0.weight" in keys -> {
                            // TAESD Residual Block: conv.0 (3x3) -> ReLU -> conv.2 (3x3) -> ReLU -> conv.4 (3x3) + skip -> ReLU
                            var h = x.conv2d(
                                taesd.weights.weight("$base.conv.0.weight", dev, DType.FLOAT32),
                                taesd.weights.opt("$base.conv.0.bias")?.to(dev, DType.FLOAT32),
                                padding = 1 to 1,
                            ).relu()
                            h = h.conv2d(
                                taesd.weights.weight("$base.conv.2.weight", dev, DType.FLOAT32),
                                taesd.weights.opt("$base.conv.2.bias")?.to(dev, DType.FLOAT32),
                                padding = 1 to 1,
                            ).relu()
                            h = h.conv2d(
                                taesd.weights.weight("$base.conv.4.weight", dev, DType.FLOAT32),
                                taesd.weights.opt("$base.conv.4.bias")?.to(dev, DType.FLOAT32),
                                padding = 1 to 1,
                            )
                            val skip = if ("$base.skip.weight" in keys) {
                                x.conv2d(
                                    taesd.weights.weight("$base.skip.weight", dev, DType.FLOAT32),
                                    taesd.weights.opt("$base.skip.bias")?.to(dev, DType.FLOAT32),
                                )
                            } else x
                            x = (h + skip).relu()
                        }
                        "$base.weight" in keys -> {
                            // Plain Conv2d; in TAESD decoder an Upsample(2x) precedes Conv2d layers that keep 64->64 after a block
                            val w = taesd.weights.weight("$base.weight", dev, DType.FLOAT32)
                            val b = taesd.weights.opt("$base.bias")?.to(dev, DType.FLOAT32)
                            val isUpsampleConv = w.size(0) == 64L && w.size(1) == 64L && b == null
                            if (isUpsampleConv) {
                                x = x.interpolate2d(x.size(2) * 2, x.size(3) * 2, mode = "nearest")
                            }
                            x = x.conv2d(w, b, padding = 1 to 1)
                            // ReLU after initial input conv (C -> 64)
                            if (w.size(1) == latentChannels.toLong() && w.size(0) == 64L) {
                                x = x.relu()
                            }
                        }
                    }
                }

                // Output [1, 3, H, W] in [0, 1] -> [1, H, W, 3] BufferedImage
                val rgb = x.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()
                ImageCodec.tensorToBufferedImages(ImageBatch(rgb)).firstOrNull()
            }
        }.onFailure {
            logger.debug("TAESD preview decode fallback: {}", it.message)
        }.getOrNull()
    }
}
