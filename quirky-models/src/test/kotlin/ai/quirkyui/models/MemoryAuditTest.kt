package ai.quirkyui.models

import ai.quirkyui.core.Latent
import ai.quirkyui.models.moss.Flux2Vae
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.samplers.KSamplerEngine
import ai.quirkyui.torch.*
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File

class MemoryAuditTest {

    private data class ProcMem(
        val vmSizeMb: Long,
        val vmRssMb: Long,
        val rssAnonMb: Long,
        val rssFileMb: Long,
        val vmSwapMb: Long,
    ) {
        val totalAnonMb: Long get() = rssAnonMb + vmSwapMb
    }

    private fun readProcMem(): ProcMem {
        val map = HashMap<String, Long>()
        File("/proc/self/status").forEachLine { line ->
            val idx = line.indexOf(':')
            if (idx > 0) {
                val k = line.substring(0, idx).trim()
                val kb = line.substring(idx + 1).trim().removeSuffix("kB").trim().toLongOrNull()
                if (kb != null) map[k] = kb / 1024L
            }
        }
        return ProcMem(
            vmSizeMb = map["VmSize"] ?: 0L,
            vmRssMb = map["VmRSS"] ?: 0L,
            rssAnonMb = map["RssAnon"] ?: 0L,
            rssFileMb = map["RssFile"] ?: 0L,
            vmSwapMb = map["VmSwap"] ?: 0L,
        )
    }

    private fun logMem(label: String): Pair<ProcMem, CudaMemoryInfo> {
        val pm = readProcMem()
        val cuda = if (TorchRuntime.cudaAvailable) TorchRuntime.cudaMemoryInfo(0) else CudaMemoryInfo(0, 0, 0, 0)
        val rt = Runtime.getRuntime()
        val jvmUsedMb = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)
        val jvmTotalMb = rt.totalMemory() / (1024 * 1024)
        println(
            "[MEM] %-36s -> Anon+Swap=%dMB (Anon=%dMB Swap=%dMB) File=%dMB | JVM=%d/%dMB | VRAM free=%dMB effFree=%dMB alloc=%dMB resv=%dMB"
                .format(
                    label, pm.totalAnonMb, pm.rssAnonMb, pm.vmSwapMb, pm.rssFileMb,
                    jvmUsedMb, jvmTotalMb,
                    cuda.freeBytes / 1048576, cuda.effectiveFreeBytes / 1048576,
                    cuda.torchAllocatedBytes / 1048576, cuda.torchReservedBytes / 1048576,
                )
        )
        return pm to cuda
    }

    @Test
    fun `MOSS-Image + Qwen35 + Flux2Vae multi-cycle RAM and VRAM stays bounded`() {
        val comfyModels = File(System.getProperty("user.home"), "ComfyUI/models")
        val mossFile = File(comfyModels, "diffusion_models/moss_image_sft_int8_convrot.safetensors")
        val qwen35File = File(comfyModels, "text_encoders/qwen3.5_9b_int8_convrot.safetensors")
        val flux2VaeFile = File(comfyModels, "vae/flux2-vae.safetensors")
        if (!mossFile.isFile || !qwen35File.isFile || !flux2VaeFile.isFile || !TorchRuntime.cudaAvailable) return

        AimdoManager.init(0)
        logMem("0. startup")

        val te = MossLoader.loadQwen35TextEncoder(qwen35File)
        val moss = MossLoader.loadMossImage(mossFile)
        val vae = MossLoader.loadVaeAuto(flux2VaeFile)
        logMem("1. loaded all 3 models (mmap)")

        val latentIn = Latent(Tensor.zeros(1, 128, 64, 64, dtype = DType.FLOAT32, device = Device.CPU))
        val anonByIter = mutableListOf<Long>()
        val allocByIter = mutableListOf<Long>()

        for (iter in 1..3) {
            val pos = te.encode("A cinematic photograph iteration $iter of a cozy rain-soaked Tokyo alleyway at night")
            val neg = te.encode("")
            logMem("iter $iter: after Qwen3.5 encode")

            val sampled = KSamplerEngine.sample(
                model = moss,
                latentInput = latentIn,
                positive = pos,
                negative = neg,
                seed = 777777L + iter,
                steps = 2,
                cfg = 4.0f,
                samplerName = "euler",
                scheduler = "simple",
            )
            val (_, mossCuda) = logMem("iter $iter: after MOSS KSampler")

            val images = vae.decode(sampled.samples)
            val (vaeMem, vaeCuda) = logMem("iter $iter: after Flux2 VAE decode")
            assertTrue(images.width == 1024 && images.height == 1024, "Expected 1024x1024 decoded output")

            anonByIter.add(vaeMem.totalAnonMb)
            allocByIter.add(mossCuda.torchAllocatedBytes / 1048576)

            // Verify VRAM allocator cache was flushed after VAE decode
            assertTrue(
                vaeCuda.freeBytes > 2_000_000_000L,
                "Expected >2 GB physical free VRAM after Flux2 VAE decode flush, got ${vaeCuda.freeBytes / 1048576} MB"
            )

            images.tensor.close()
            sampled.samples.close()
            pos.forEach { it.cond.close() }
            neg.forEach { it.cond.close() }
        }

        // Anonymous RAM+Swap must NOT explode with 5 GB / 7.6 GB offloads!
        assertTrue(
            anonByIter.last() < 3_500L,
            "Anonymous RAM+Swap should stay well under 3.5 GB with zero-copy mmap offload, got ${anonByIter.last()} MB ($anonByIter)"
        )
        // Must NOT grow unboundedly across iterations (allow minor JVM GC headroom < 250 MB)
        val anonGrowth = anonByIter.last() - anonByIter.first()
        assertTrue(
            anonGrowth < 250L,
            "Anonymous RAM+Swap grew by $anonGrowth MB across 3 cycles ($anonByIter)"
        )
        // Must NOT leak GPU VRAM across iterations!
        val vramGrowth = allocByIter.last() - allocByIter.first()
        assertTrue(
            vramGrowth <= 2L,
            "GPU VRAM allocated grew by $vramGrowth MB across 3 cycles ($allocByIter)"
        )

        VramCoordinator.offloadAll()
        te.releaseWeights()
        moss.releaseWeights()
        vae.releaseWeights()
        latentIn.samples.close()
        TorchRuntime.emptyCache()
        TorchRuntime.trimCpuMemory()
        val (endMem, endCuda) = logMem("after close all")
        assertTrue(endCuda.torchAllocatedBytes < 32L * 1024 * 1024, "Expected <32 MB GPU alloc after close all, got ${endCuda.torchAllocatedBytes / 1048576} MB")
        assertTrue(endMem.totalAnonMb < 3_000L, "Expected <3 GB Anon+Swap after close all, got ${endMem.totalAnonMb} MB")
    }
}
