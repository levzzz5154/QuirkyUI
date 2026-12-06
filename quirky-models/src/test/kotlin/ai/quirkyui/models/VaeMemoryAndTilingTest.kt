package ai.quirkyui.models

import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.anima.AnimaLoader
import ai.quirkyui.models.anima.Wan21Vae
import ai.quirkyui.models.samplers.VaeModel
import ai.quirkyui.models.samplers.VaeTiling
import ai.quirkyui.torch.*
import java.io.File
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class VaeMemoryAndTilingTest {

    @Test
    fun `transposed non-contiguous SDPA uses fused kernel instead of 18 GiB math fallback`() {
        if (!TorchRuntime.cudaAvailable) return
        val device = Device.CUDA()
        // Exact latent sequence length from 2600x1733 image (325 * 216 = 70200, C = 384).
        // Previously without stride(-1) == 1 handling, this fell back to math SDPA and
        // tried to allocate 70200 * 70200 * 4 = 18.36 GiB.
        val l = 325L * 216L
        val c = 384L
        tensorScope {
            val qRaw = Tensor.randn(longArrayOf(1L, 1L, c, l), dtype = DType.BFLOAT16, device = device)
            val kRaw = Tensor.randn(longArrayOf(1L, 1L, c, l), dtype = DType.BFLOAT16, device = device)
            val vRaw = Tensor.randn(longArrayOf(1L, 1L, c, l), dtype = DType.BFLOAT16, device = device)

            val qTransposed = qRaw.transpose(2, 3)
            val kTransposed = kRaw.transpose(2, 3)
            val vTransposed = vRaw.transpose(2, 3)

            val outNonContig = Tensor.sdpa(qTransposed, kTransposed, vTransposed)
            assertEquals(listOf(1L, 1L, l, c), outNonContig.shape.toList())
            val sample = outNonContig.slice(2, 0, 16).float32().cpu().toFloatArray()
            assertTrue(sample.all { it.isFinite() }, "SDPA output should be finite")
        }
        TorchRuntime.emptyCache()
    }

    @Test
    fun `VaeTiling preserves 5D latent rank, aligns odd sizes, and triggers on OOM`() {
        var fullResCalls = 0
        var tileCalls = 0
        val fake5dVae = object : VaeModel {
            override val name: String = "Fake5dVae"
            override val spatialDownscaleRatio: Int = 8
            override val latentChannels: Int = 16

            override fun decode(latent: Tensor): ImageBatch = VaeTiling.decodeWithTiledOomFallback(this, latent) {
                val h = latent.size(-2).toInt()
                val w = latent.size(-1).toInt()
                if (h > 64 || w > 64) {
                    fullResCalls++
                    throw TorchException("CUDA out of memory. Tried to allocate 18.36 GiB.")
                }
                tileCalls++
                val data = FloatArray(h * 8 * w * 8 * 3) { 0.42f }
                val t = untrackedScope { Tensor.fromFloatArray(data, 1L, (h * 8).toLong(), (w * 8).toLong(), 3L) }
                ImageBatch(t)
            }

            override fun encode(image: ImageBatch): Tensor = VaeTiling.encodeWithTiledOomFallback(this, image) {
                if (image.height > 512 || image.width > 512) {
                    fullResCalls++
                    throw TorchException("CUDA out of memory. Tried to allocate 18.36 GiB.")
                }
                tileCalls++
                val lh = image.height / 8
                val lw = image.width / 8
                val data = FloatArray(16 * lh * lw) { 0.25f }
                untrackedScope { Tensor.fromFloatArray(data, 1L, 16L, 1L, lh.toLong(), lw.toLong()) }
            }
        }

        // Odd non-multiple-of-8 image size: 600 x 533 -> aligned 600 x 528 -> latent 75 x 66
        val imgData = FloatArray(600 * 533 * 3) { 0.5f }
        val img = ImageBatch(untrackedScope { Tensor.fromFloatArray(imgData, 1L, 600L, 533L, 3L) })
        val lat = fake5dVae.encode(img)
        try {
            assertEquals(1, fullResCalls, "Should try full-res encode once before falling back")
            assertTrue(tileCalls >= 2, "Should encode via tiles after OOM fallback (got $tileCalls)")
            assertEquals(listOf(1L, 16L, 1L, 75L, 66L), lat.shape.toList())
            val vals = lat.toFloatArray()
            assertTrue(vals.all { abs(it - 0.25f) < 1e-4f }, "Tiled encode blending should preserve constant values")

            // Decode should also trigger tiled fallback on OOM
            fullResCalls = 0
            tileCalls = 0
            val dec = fake5dVae.decode(lat)
            try {
                assertEquals(1, fullResCalls, "Should try full-res decode once before falling back")
                assertTrue(tileCalls >= 2, "Should decode via tiles after OOM fallback")
                assertEquals(listOf(1L, 600L, 528L, 3L), dec.tensor.shape.toList())
                val px = dec.tensor.toFloatArray()
                assertTrue(px.all { abs(it - 0.42f) < 1e-4f }, "Tiled decode blending should preserve constant values")
            } finally {
                dec.tensor.close()
            }
        } finally {
            lat.close()
            img.tensor.close()
        }
    }

    @Test
    fun `real Wan21Vae encodes and decodes 1MP and 2600x1733 images on CUDA without OOM`() {
        if (!TorchRuntime.cudaAvailable) return
        val vaeFile = File("/home/levzzz/ComfyUI/models/vae/texture_fix_vae_for_qwen_image_1_and_krea_2_bf16.safetensors")
        if (!vaeFile.isFile) return

        val vae = AnimaLoader.loadVaeAuto(vaeFile)
        try {
            // 1. 1254x836 (~1 MP, same aspect ratio as user's image) + round-trip check
            run {
                val h = 1254
                val w = 836
                val arr = FloatArray(h * w * 3) { idx ->
                    val p = idx / 3
                    val y = p / w
                    val x = p % w
                    when (idx % 3) {
                        0 -> y.toFloat() / h
                        1 -> x.toFloat() / w
                        else -> 0.5f
                    }
                }
                val img = ImageBatch(untrackedScope { Tensor.fromFloatArray(arr, 1L, h.toLong(), w.toLong(), 3L) })
                val t0 = System.nanoTime()
                val lat = vae.encode(img)
                val encMs = (System.nanoTime() - t0) / 1e6
                try {
                    assertEquals(listOf(1L, 16L, 1L, (h / 8).toLong(), (w / 8).toLong()), lat.shape.toList())
                    val latArr = lat.toFloatArray()
                    assertTrue(latArr.all { it.isFinite() }, "Encoded 1MP latent has non-finite values")

                    val t1 = System.nanoTime()
                    val rec = vae.decode(lat)
                    val decMs = (System.nanoTime() - t1) / 1e6
                    try {
                        val recH = rec.height
                        val recW = rec.width
                        assertEquals((h / 8) * 8, recH)
                        assertEquals((w / 8) * 8, recW)
                        val recArr = rec.tensor.toFloatArray()
                        assertTrue(recArr.all { it.isFinite() }, "Decoded 1MP image has non-finite values")
                        var sumErr = 0.0
                        var count = 0
                        for (y in 0 until recH) {
                            for (x in 0 until recW) {
                                for (c in 0 until 3) {
                                    sumErr += abs(recArr[(y * recW + x) * 3 + c] - arr[(y * w + x) * 3 + c])
                                    count++
                                }
                            }
                        }
                        val mae = sumErr / count
                        println("Wan21Vae 1MP (${w}x${h}): encode=%.1fms, decode=%.1fms, roundTripMAE=%.4f".format(encMs, decMs, mae))
                        assertTrue(mae < 0.08, "Round-trip MAE too high: $mae")
                    } finally {
                        rec.tensor.close()
                    }
                } finally {
                    lat.close()
                    img.tensor.close()
                }
            }

            // 2. Full 2600x1733 (4.5 MP — exact unscaled dimensions from user's OOM screenshot!)
            run {
                val h = 2600
                val w = 1733
                val arr = FloatArray(h * w * 3) { idx ->
                    val p = idx / 3
                    val y = p / w
                    val x = p % w
                    when (idx % 3) {
                        0 -> y.toFloat() / h
                        1 -> x.toFloat() / w
                        else -> 0.35f
                    }
                }
                val img = ImageBatch(untrackedScope { Tensor.fromFloatArray(arr, 1L, h.toLong(), w.toLong(), 3L) })
                val t0 = System.nanoTime()
                val lat = vae.encode(img)
                val encMs = (System.nanoTime() - t0) / 1e6
                try {
                    assertEquals(listOf(1L, 16L, 1L, 325L, 216L), lat.shape.toList())
                    val latArr = lat.toFloatArray()
                    assertTrue(latArr.all { it.isFinite() }, "Encoded 2600x1733 latent has non-finite values")

                    val t1 = System.nanoTime()
                    val rec = vae.decode(lat)
                    val decMs = (System.nanoTime() - t1) / 1e6
                    try {
                        assertEquals(2600, rec.height)
                        assertEquals(1728, rec.width)
                        val recArr = rec.tensor.toFloatArray()
                        assertTrue(recArr.all { it.isFinite() }, "Decoded 2600x1733 image has non-finite values")
                        println("Wan21Vae 4.5MP (${w}x${h}): encode=%.1fms, decode=%.1fms".format(encMs, decMs))
                    } finally {
                        rec.tensor.close()
                    }
                } finally {
                    lat.close()
                    img.tensor.close()
                }
            }
        } finally {
            vae.releaseWeights()
            TorchRuntime.emptyCache()
        }
    }
}
