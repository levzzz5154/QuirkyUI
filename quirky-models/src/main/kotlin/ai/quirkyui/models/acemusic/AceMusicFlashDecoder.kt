package ai.quirkyui.models.acemusic

import ai.quirkyui.core.AudioData
import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import kotlin.math.max
import kotlin.math.min

/**
 * Pure Kotlin + QuirkyTorch port of ComfyUI's `AceMusicFlashDecoder`
 * (`comfy/ldm/ace/music_flash_decoder.py`).
 *
 * Decode-only stereo 48 kHz spectral vocoder using folded Snake activations
 * (`x + sin^2(alpha * x) * inverse_beta`), 7-stage ConvTranspose2d spectral upsampling,
 * and Hann-windowed inverse STFT (`n_fft=4096, hop=480`, 1920 samples per latent frame).
 */
class AceMusicFlashDecoder(
    val weights: WeightStore,
    val prefix: String = "vae.",
    override val name: String = "ACE Music v1 Flash Audio Decoder",
) : VaeModel {

    private val logger = LoggerFactory.getLogger(AceMusicFlashDecoder::class.java)

    override val spatialDownscaleRatio: Int = 1920
    override val latentChannels: Int = 128
    override val audioSampleRate: Int = 48000
    override val isAudioVae: Boolean = true
    override val weightStore: WeightStore get() = weights

    private data class SpectralSpec(
        val cin: Int,
        val cout: Int,
        val bins: Int,
        val strideH: Int,
        val strideW: Int,
    ) {
        val kernelH: Int get() = max(3, 2 * strideH)
        val kernelW: Int get() = max(3, 2 * strideW)
        val padH: Int get() = (kernelH - strideH) / 2
        val padW: Int get() = (kernelW - strideW) / 2
    }

    private val streamSpecs = listOf(
        SpectralSpec(1024, 1024, 8, 2, 2),
        SpectralSpec(1024, 512, 16, 2, 2),
        SpectralSpec(512, 512, 32, 1, 2),
        SpectralSpec(512, 512, 64, 1, 2),
        SpectralSpec(512, 256, 128, 1, 4),
        SpectralSpec(256, 256, 512, 1, 2),
        SpectralSpec(256, 128, 1024, 1, 2),
    )

    private fun foldedSnake(x: Tensor, keyPrefix: String, channelwise: Boolean, device: Device, dtype: DType): Tensor = tensorScope {
        val alphaRaw = weights.weight("$keyPrefix.alpha", device, dtype)
        val invBetaRaw = weights.weight("$keyPrefix.inverse_beta", device, dtype)
        val alpha = if (channelwise) alphaRaw.reshape(1L, -1L, 1L) else alphaRaw.reshape(1L, 1L, 1L, -1L)
        val invBeta = if (channelwise) invBetaRaw.reshape(1L, -1L, 1L) else invBetaRaw.reshape(1L, 1L, 1L, -1L)
        val y = (x * alpha).sin()
        (y * y) * invBeta + x
    }

    private fun bottleneck(z: Tensor, device: Device, dtype: DType): Tensor = tensorScope {
        val bp = "${prefix}bottleneck_block"
        val a1 = foldedSnake(z, "$bp.act", channelwise = true, device, dtype)
        val c1 = a1.conv1d(
            weights.weight("$bp.conv1.weight", device, dtype),
            weights.opt("$bp.conv1.bias")?.to(device, dtype),
        )
        val a2 = foldedSnake(c1, "$bp.act2", channelwise = true, device, dtype)
        val c2 = a2.conv1d(
            weights.weight("$bp.conv2.weight", device, dtype),
            weights.opt("$bp.conv2.bias")?.to(device, dtype),
        )
        val sc = z.conv1d(
            weights.weight("$bp.shortcut.weight", device, dtype),
            weights.opt("$bp.shortcut.bias")?.to(device, dtype),
        )
        c2 + sc
    }

    private fun spectralBlock(x: Tensor, blockPrefix: String, spec: SpectralSpec, device: Device, dtype: DType): Tensor = tensorScope {
        var shortcut = x.conv2d(
            weights.weight("$blockPrefix.projection.weight", device, dtype),
            weights.opt("$blockPrefix.projection.bias")?.to(device, dtype),
        )
        if (spec.strideH != 1 || spec.strideW != 1) {
            shortcut = shortcut.interpolate2d(
                outH = shortcut.size(2) * spec.strideH.toLong(),
                outW = shortcut.size(3) * spec.strideW.toLong(),
                mode = "nearest",
            )
        }
        val a1 = foldedSnake(x, "$blockPrefix.act", channelwise = false, device, dtype)
        val c1 = a1.conv2d(
            weights.weight("$blockPrefix.conv1.weight", device, dtype),
            weights.opt("$blockPrefix.conv1.bias")?.to(device, dtype),
            padding = 1 to 1,
        )
        val a2 = foldedSnake(c1, "$blockPrefix.act", channelwise = false, device, dtype)
        val up = a2.convTranspose2d(
            weights.weight("$blockPrefix.transposed_conv.weight", device, dtype),
            weights.opt("$blockPrefix.transposed_conv.bias")?.to(device, dtype),
            stride = spec.strideH to spec.strideW,
            padding = spec.padH to spec.padW,
        )
        up + shortcut
    }

    private fun decodeChunk(z: Tensor, device: Device, dtype: DType): Tensor = tensorScope {
        val b = z.size(0)
        val frames = z.size(2)
        val bn = bottleneck(z, device, dtype)
        val h = bn.reshape(b, 1024L, 8L, frames).transpose(2, 3).contiguous() // [B, 1024, frames, 8]
        val preSpec = SpectralSpec(1024, 2048, 8, 1, 1)
        val splitChannels = spectralBlock(h, "${prefix}pre_split_block", preSpec, device, dtype).chunk(2, dim = 1)

        val outConvW = weights.weight("${prefix}output_conv.weight", device, dtype)
        val outConvB = weights.opt("${prefix}output_conv.bias")?.to(device, dtype)

        val stereo = ArrayList<Tensor>(2)
        for (chInit in splitChannels) {
            var cur = chInit.contiguous()
            for ((idx, spec) in streamSpecs.withIndex()) {
                val next = spectralBlock(cur, "${prefix}decoder_stream.$idx", spec, device, dtype)
                if (cur !== chInit) release(cur)
                cur = next
            }
            val specOut = cur.conv2d(outConvW, outConvB, padding = 3 to 3).float32() // [B, 2, 4*frames, 2048]
            if (cur !== chInit) release(cur)
            val real = specOut.select(1, 0)
            val imag = specOut.select(1, 1)
            val fullLen = (frames * 1920L + 240L).toInt()
            val wav = Tensor.istftRealImag(
                real = real,
                imag = imag,
                nFft = 4096,
                hopLength = 480,
                length = fullLen,
                padLastFreqBin = true,
            ).slice(1, 0L, frames * 1920L)
            stereo.add(wav)
        }
        Tensor.stack(stereo, dim = 1) // [B, 2, frames * 1920]
    }

    override fun decodeAudio(latent: Tensor): AudioData {
        val device = Device.default()
        val dtype = if (device.isCuda) DType.FLOAT16 else DType.FLOAT32
        VramCoordinator.ensureOnDevice(weights, device, reserveBytes = 2_000_000_000L)

        val waveform = untrackedScope {
            tensorScope {
                val zAll = latent.to(device = device, dtype = dtype)
                val totalFrames = zAll.size(-1).toInt()
                val last = max(0, totalFrames - 128)
                val starts = buildList {
                    var s = 0
                    while (s < last) {
                        add(s)
                        s += 96
                    }
                    add(last)
                }
                logger.info("ACE Music Flash VAE decode: {} frames ({} chunks, dtype={})", totalFrames, starts.size, dtype)

                val pieces = ArrayList<Tensor>(starts.size)
                var position = 0
                for (start in starts) {
                    val end = min(start + 128, totalFrames)
                    val stable = if (start == last) end else end - 16
                    val chunkAudio = decodeChunk(zAll.slice(-1, start.toLong(), end.toLong()), device, dtype)
                    val trimmed = chunkAudio
                        .slice(-1, (position - start).toLong() * 1920L, (stable - start).toLong() * 1920L)
                        .float32()
                        .cpu()
                    pieces.add(trimmed)
                    release(chunkAudio)
                    position = stable
                }
                if (pieces.size == 1) pieces[0].contiguous() else Tensor.cat(pieces, dim = -1).contiguous()
            }
        }

        if (device.isCuda) {
            TorchRuntime.emptyCache()
        }
        return AudioData(waveform = waveform, sampleRate = audioSampleRate)
    }

    override fun decode(latent: Tensor): ImageBatch =
        throw UnsupportedOperationException("ACE Music Flash VAE is an audio decoder; use VAEDecodeAudio instead of VAEDecode")

    override fun encode(image: ImageBatch): Tensor =
        throw UnsupportedOperationException("ACE Music Flash provides a decode-only audio model")

    override fun encodeAudio(audio: AudioData): Tensor =
        throw UnsupportedOperationException("ACE Music Flash provides a decode-only audio model")

    override fun withWeightStore(newWeights: WeightStore, suffix: String): VaeModel =
        AceMusicFlashDecoder(newWeights, prefix, "$name$suffix")
}
