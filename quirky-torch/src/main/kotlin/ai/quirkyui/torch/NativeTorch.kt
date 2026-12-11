package ai.quirkyui.torch

import org.slf4j.LoggerFactory
import java.io.File

object NativeLibraryLoader {
    private val logger = LoggerFactory.getLogger(NativeLibraryLoader::class.java)

    private val isWindows: Boolean = System.getProperty("os.name").orEmpty().lowercase().contains("win")
    private val torchMarker: String = if (isWindows) "torch.dll" else "libtorch.so"
    private val aimdoMarker: String = if (isWindows) "aimdo.dll" else "aimdo.so"
    private val nativeLibName: String = if (isWindows) "quirky_native.dll" else "libquirky_native.so"

    @Volatile
    private var loaded = false

    @Synchronized
    fun ensureLoaded() {
        if (loaded) return

        val torchLibDir = findTorchLibDir()
        if (torchLibDir != null) {
            // Preload CUDA/LibTorch shared libraries in dependency order if present
            val preloadList = if (isWindows) {
                listOf(
                    "libiomp5md.dll",
                    "uv.dll",
                    "asmjit.dll",
                    "fbgemm.dll",
                    "c10.dll",
                    "c10_cuda.dll",
                    "torch_cpu.dll",
                    "torch_cuda.dll",
                    "torch.dll",
                )
            } else {
                listOf(
                    "libtorch_global_deps.so",
                    "libc10.so",
                    "libc10_cuda.so",
                    "libtorch_cpu.so",
                    "libtorch_cuda.so",
                    "libtorch.so",
                )
            }
            preloadList.forEach { name ->
                val f = File(torchLibDir, name)
                if (f.isFile) {
                    try {
                        System.load(f.absolutePath)
                    } catch (e: UnsatisfiedLinkError) {
                        logger.debug("Preload note for {}: {}", name, e.message)
                    }
                }
            }
        }

        val nativeLib = findNativeLib()
        try {
            if (nativeLib != null) {
                logger.info("Loading QuirkyUI native bridge: {}", nativeLib.absolutePath)
                System.load(nativeLib.absolutePath)
            } else {
                System.loadLibrary("quirky_native")
            }
        } catch (e: UnsatisfiedLinkError) {
            val setupHint = if (isWindows) "`bin\\setup-runtime.ps1`" else "`./bin/setup-runtime.sh`"
            val hint = if (torchLibDir == null) {
                "LibTorch ($torchMarker) was not found. Run $setupHint to install the matching LibTorch runtime, " +
                    "or set QUIRKY_TORCH_DIR=/path/to/libtorch, or launch with `--connect http://127.0.0.1:8188` to use a remote ComfyUI server."
            } else {
                "Failed to load $nativeLibName against LibTorch at ${torchLibDir.absolutePath}. " +
                    "If your LibTorch/PyTorch version differs from the prebuilt binary, run $setupHint."
            }
            throw UnsatisfiedLinkError("${e.message}\n$hint").apply { initCause(e) }
        }
        loaded = true
    }

    fun findTorchLibDir(): File? {
        val rootDir = System.getProperty("quirky.root.dir") ?: System.getenv("QUIRKY_ROOT_DIR")
        val explicit = listOfNotNull(
            System.getProperty("quirky.torch.lib"),
            System.getenv("QUIRKY_TORCH_LIB"),
            rootDir?.let { "$it/runtime/libtorch/lib" },
            "runtime/libtorch/lib",
            System.getenv("QUIRKY_TORCH_DIR")?.let { "$it/lib" },
            System.getenv("LIBTORCH_HOME")?.let { "$it/lib" },
            System.getenv("LIBTORCH")?.let { "$it/lib" },
        ).map(::File)
        explicit.firstOrNull { it.isDirectory && File(it, torchMarker).isFile }?.let { return it }

        val home = System.getProperty("user.home").orEmpty()
        findInPythonEnvs(home, "torch/lib", torchMarker)?.let { return it }

        return listOf(
            File(home, "libtorch/lib"),
            File("/opt/libtorch/lib"),
            File("/usr/local/libtorch/lib"),
            File("/usr/local/lib"),
        ).firstOrNull { it.isDirectory && File(it, torchMarker).isFile }
    }

    fun findAimdoLib(): File? {
        val rootDir = System.getProperty("quirky.root.dir") ?: System.getenv("QUIRKY_ROOT_DIR")
        val explicit = listOfNotNull(
            System.getProperty("quirky.aimdo.dir"),
            System.getenv("QUIRKY_AIMDO_DIR"),
            rootDir?.let { "$it/runtime/comfy_aimdo" },
            "runtime/comfy_aimdo",
        ).map(::File)
        for (dir in explicit) {
            val so = File(dir, aimdoMarker)
            if (so.isFile) return so
        }
        val home = System.getProperty("user.home").orEmpty()
        findInPythonEnvs(home, "comfy_aimdo", aimdoMarker)?.let { dir ->
            return File(dir, aimdoMarker)
        }
        return null
    }

    private fun findInPythonEnvs(home: String, subPath: String, markerFile: String): File? {
        val envRoots = buildList {
            System.getenv("CONDA_PREFIX")?.takeIf { it.isNotBlank() }?.let { add(File(it)) }
            for (base in listOf("miniconda3", "miniforge3", "mambaforge", "anaconda3")) {
                val envs = File(home, "$base/envs")
                if (envs.isDirectory) {
                    envs.listFiles()
                        ?.filter { it.isDirectory }
                        ?.sortedBy { if (it.name.contains("comfy", true)) 0 else 1 }
                        ?.let { addAll(it) }
                }
            }
            add(File(home, "ComfyUI/venv"))
            add(File(home, ".venv"))
        }
        for (root in envRoots) {
            val lib = File(root, "lib")
            if (!lib.isDirectory) continue
            val pyDirs = lib.listFiles()?.filter { it.isDirectory && it.name.startsWith("python3.") } ?: continue
            for (py in pyDirs) {
                val cand = File(py, "site-packages/$subPath")
                if (File(cand, markerFile).isFile) return cand
            }
        }
        return null
    }

    private fun findNativeLib(): File? {
        val candidates = listOfNotNull(
            System.getProperty("quirky.native.dir")?.let { File(it, nativeLibName) },
            System.getenv("QUIRKY_NATIVE_DIR")?.let { File(it, nativeLibName) },
            File("native/$nativeLibName"),
            File("native/build/$nativeLibName"),
            File("../native/build/$nativeLibName"),
        )
        return candidates.firstOrNull { it.isFile }
    }
}

object NativeTorch {
    init {
        NativeLibraryLoader.ensureLoaded()
    }

    @JvmStatic external fun cudaIsAvailable(): Boolean
    @JvmStatic external fun cudaDeviceCount(): Int
    @JvmStatic external fun cudaDeviceName(deviceIdx: Int): String
    @JvmStatic external fun cudaMemoryInfo(deviceIdx: Int): LongArray
    @JvmStatic external fun cudaEmptyCache()
    @JvmStatic external fun cudaSynchronize(deviceIdx: Int)
    @JvmStatic external fun setNumThreads(threads: Int)
    @JvmStatic external fun trimCpuMemory()

    @JvmStatic external fun deleteTensor(handle: Long)

    @JvmStatic external fun zeros(shape: LongArray, dtype: Int, devType: Int, devIdx: Int): Long
    @JvmStatic external fun ones(shape: LongArray, dtype: Int, devType: Int, devIdx: Int): Long
    @JvmStatic external fun full(shape: LongArray, fillVal: Double, dtype: Int, devType: Int, devIdx: Int): Long
    @JvmStatic external fun arange(start: Double, end: Double, step: Double, dtype: Int, devType: Int, devIdx: Int): Long
    @JvmStatic external fun linspace(start: Double, end: Double, steps: Long, dtype: Int, devType: Int, devIdx: Int): Long
    @JvmStatic external fun randn(shape: LongArray, seed: Long, hasSeed: Boolean, dtype: Int, devType: Int, devIdx: Int): Long
    @JvmStatic external fun fromFloatArray(data: FloatArray, shape: LongArray): Long
    @JvmStatic external fun fromIntArray(data: IntArray, shape: LongArray): Long
    @JvmStatic external fun fromLongArray(data: LongArray, shape: LongArray): Long

    @JvmStatic external fun mmapOpen(path: String): Long
    @JvmStatic external fun mmapRetain(mmapHandle: Long): Long
    @JvmStatic external fun mmapClose(mmapHandle: Long)
    @JvmStatic external fun tensorFromMmapSlice(
        mmapHandle: Long,
        byteOffset: Long,
        byteLength: Long,
        shape: LongArray,
        dtype: Int,
        targetDtype: Int,
        targetDevType: Int,
        targetDevIdx: Int,
        copyZeroCopyCpu: Boolean,
    ): Long

    @JvmStatic external fun shape(handle: Long): LongArray
    @JvmStatic external fun dtype(handle: Long): Int
    @JvmStatic external fun deviceType(handle: Long): Int
    @JvmStatic external fun deviceIndex(handle: Long): Int
    @JvmStatic external fun numel(handle: Long): Long
    @JvmStatic external fun nbytes(handle: Long): Long
    @JvmStatic external fun toFloatArray(handle: Long): FloatArray
    @JvmStatic external fun toByteArray(handle: Long): ByteArray
    @JvmStatic external fun toLongArray(handle: Long): LongArray
    @JvmStatic external fun itemDouble(handle: Long): Double
    @JvmStatic external fun itemLong(handle: Long): Long

    @JvmStatic external fun to(handle: Long, dtype: Int, devType: Int, devIdx: Int): Long
    @JvmStatic external fun clone(handle: Long): Long
    @JvmStatic external fun contiguous(handle: Long): Long

    @JvmStatic external fun reshape(handle: Long, shape: LongArray): Long
    @JvmStatic external fun permute(handle: Long, dims: LongArray): Long
    @JvmStatic external fun transpose(handle: Long, dim0: Long, dim1: Long): Long
    @JvmStatic external fun unsqueeze(handle: Long, dim: Long): Long
    @JvmStatic external fun squeeze(handle: Long, dim: Long): Long
    @JvmStatic external fun expand(handle: Long, shape: LongArray): Long
    @JvmStatic external fun repeat(handle: Long, repeats: LongArray): Long
    @JvmStatic external fun repeatInterleave(handle: Long, repeats: Long, dim: Long): Long
    @JvmStatic external fun slice(handle: Long, dim: Long, start: Long, end: Long, step: Long): Long
    @JvmStatic external fun select(handle: Long, dim: Long, index: Long): Long
    @JvmStatic external fun indexSelect(handle: Long, dim: Long, indexHandle: Long): Long
    @JvmStatic external fun cat(handles: LongArray, dim: Long): Long
    @JvmStatic external fun stack(handles: LongArray, dim: Long): Long
    @JvmStatic external fun chunk(handle: Long, chunks: Long, dim: Long): LongArray
    @JvmStatic external fun pad(handle: Long, pads: LongArray, mode: String, value: Double): Long

    @JvmStatic external fun add(a: Long, b: Long, alpha: Double): Long
    @JvmStatic external fun sub(a: Long, b: Long, alpha: Double): Long
    @JvmStatic external fun mul(a: Long, b: Long): Long
    @JvmStatic external fun div(a: Long, b: Long): Long
    @JvmStatic external fun addcmul(self: Long, t1: Long, t2: Long, value: Double): Long
    @JvmStatic external fun addcmulInplace(self: Long, t1: Long, t2: Long, value: Double)
    @JvmStatic external fun siluInplace(self: Long)
    @JvmStatic external fun addScalar(a: Long, s: Double): Long
    @JvmStatic external fun mulScalar(a: Long, s: Double): Long
    @JvmStatic external fun powScalar(a: Long, exp: Double): Long
    @JvmStatic external fun unaryOp(a: Long, op: Int): Long
    @JvmStatic external fun clamp(a: Long, minVal: Double, hasMin: Boolean, maxVal: Double, hasMax: Boolean): Long
    @JvmStatic external fun softmax(a: Long, dim: Long): Long
    @JvmStatic external fun mean(a: Long, dims: LongArray, keepDim: Boolean): Long
    @JvmStatic external fun sum(a: Long, dims: LongArray, keepDim: Boolean): Long
    @JvmStatic external fun argmax(a: Long, dim: Long, keepDim: Boolean): Long
    @JvmStatic external fun where(cond: Long, x: Long, y: Long): Long
    @JvmStatic external fun tril(a: Long, diagonal: Long): Long
    @JvmStatic external fun triu(a: Long, diagonal: Long): Long

    @JvmStatic external fun matmul(a: Long, b: Long): Long
    @JvmStatic external fun outer(a: Long, b: Long): Long
    @JvmStatic external fun linear(input: Long, weight: Long, bias: Long): Long
    @JvmStatic external fun conv2d(
        input: Long, weight: Long, bias: Long,
        strideH: Long, strideW: Long,
        padH: Long, padW: Long,
        dilH: Long, dilW: Long,
        groups: Long,
    ): Long
    @JvmStatic external fun convTranspose2d(
        input: Long, weight: Long, bias: Long,
        strideH: Long, strideW: Long,
        padH: Long, padW: Long,
        outPadH: Long, outPadW: Long,
        dilH: Long, dilW: Long,
        groups: Long,
    ): Long
    @JvmStatic external fun maxPool2d(
        input: Long, kH: Long, kW: Long, sH: Long, sW: Long, pH: Long, pW: Long,
    ): Long
    @JvmStatic external fun fftLowPass2d(input: Long, cutoff: Double): Long
    @JvmStatic external fun conv3d(
        input: Long, weight: Long, bias: Long,
        sT: Long, sH: Long, sW: Long,
        pT: Long, pH: Long, pW: Long,
        dT: Long, dH: Long, dW: Long,
        groups: Long,
    ): Long
    @JvmStatic external fun groupNorm(input: Long, numGroups: Long, weight: Long, bias: Long, eps: Double): Long
    @JvmStatic external fun layerNorm(input: Long, normalizedShape: LongArray, weight: Long, bias: Long, eps: Double): Long
    @JvmStatic external fun rmsNorm(input: Long, weight: Long, eps: Double): Long
    @JvmStatic external fun l2Normalize(input: Long, dim: Long, eps: Double): Long
    @JvmStatic external fun embedding(weight: Long, indices: Long): Long
    @JvmStatic external fun scaledDotProductAttention(
        q: Long, k: Long, v: Long, mask: Long, isCausal: Boolean, scale: Double, hasScale: Boolean,
    ): Long
    @JvmStatic external fun int8AttentionAvailable(): Boolean
    @JvmStatic external fun int8Sdpa(
        q: Long, k: Long, v: Long, mask: Long, isCausal: Boolean, scale: Double, hasScale: Boolean,
    ): Long
    @JvmStatic external fun interpolate2d(input: Long, outH: Long, outW: Long, mode: String, alignCorners: Boolean): Long
    @JvmStatic external fun avgPool2d(input: Long, kH: Long, kW: Long, sH: Long, sW: Long): Long
    @JvmStatic external fun applyRopeSplitHalf(x: Long, freqsCis: Long): Long
    @JvmStatic external fun rmsRopeSplitHalfQK(
        q: Long,
        k: Long,
        qWeight: Long,
        kWeight: Long,
        freqsCis: Long,
        eps: Double,
    ): LongArray
    @JvmStatic external fun adaLayerNorm(
        x: Long,
        scale: Long,
        shift: Long,
        eps: Double,
    ): Long
    @JvmStatic external fun adaRmsNorm(
        x: Long,
        weight: Long,
        scale: Long,
        shift: Long,
        eps: Double,
    ): Long

    @JvmStatic external fun int8Linear(
        input: Long,
        qWeight: Long,
        weightScale: Long,
        bias: Long,
        convrot: Boolean,
        convrotGroupSize: Long,
        outDtype: Int,
    ): Long

    @JvmStatic external fun int8LinearAct(
        input: Long,
        qWeight: Long,
        weightScale: Long,
        bias: Long,
        convrot: Boolean,
        convrotGroupSize: Long,
        outDtype: Int,
        inputAct: Int,
    ): Long

    @JvmStatic external fun fp8Linear(
        input: Long,
        qWeight: Long,
        weightScale: Long,
        inputScale: Long,
        bias: Long,
        outDtype: Int,
        inputAct: Int,
    ): Long

    @JvmStatic external fun int8LinearMulti(
        input: Long,
        qWeights: LongArray,
        weightScales: LongArray,
        biases: LongArray,
        convrot: Boolean,
        convrotGroupSize: Long,
        outDtype: Int,
        inputAct: Int,
    ): LongArray

    @JvmStatic external fun int8Embedding(
        qWeight: Long,
        weightScale: Long,
        indices: Long,
        convrotGroupSize: Long,
        outDtype: Int,
    ): Long

    @JvmStatic external fun conv1d(
        input: Long,
        weight: Long,
        bias: Long,
        stride: Long,
        padding: Long,
        dilation: Long,
        groups: Long,
    ): Long

    @JvmStatic external fun softplus(a: Long): Long

    // ---- SDPA Backend Selector & CUDA Graphs ----
    /** 0=AUTO, 1=FLASH, 2=MEM_EFFICIENT, 3=MATH, 4=CUDNN */
    @JvmStatic external fun setSdpaBackend(mode: Int)
    @JvmStatic external fun cudaGraphCreate(): Long
    @JvmStatic external fun cudaGraphWarmupBegin(handle: Long)
    @JvmStatic external fun cudaGraphWarmupEnd(handle: Long)
    @JvmStatic external fun cudaGraphCaptureBegin(handle: Long)
    @JvmStatic external fun cudaGraphCaptureEnd(handle: Long)
    @JvmStatic external fun cudaGraphCaptureAbort(handle: Long)
    @JvmStatic external fun cudaGraphReplay(handle: Long)
    @JvmStatic external fun cudaGraphDestroy(handle: Long)
    @JvmStatic external fun copyInPlace(dstHandle: Long, srcHandle: Long)
    @JvmStatic external fun fillScalarInPlace(dstHandle: Long, value: Double)

    // ---- On-The-Fly GGUF Dequantization, Linear & Embedding ----
    @JvmStatic external fun fromByteArray(data: ByteArray, shape: LongArray): Long
    @JvmStatic external fun ggufDequantize(rawBytes: Long, ggmlType: Int, shape: LongArray, outDtype: Int): Long
    @JvmStatic external fun ggufLinear(
        input: Long,
        rawWeight: Long,
        bias: Long,
        ggmlType: Int,
        outFeatures: Long,
        inFeatures: Long,
        outDtype: Int,
        inputAct: Int,
    ): Long
    @JvmStatic external fun ggufEmbedding(
        rawWeight: Long,
        indices: Long,
        ggmlType: Int,
        vocabSize: Long,
        embedDim: Long,
        outDtype: Int,
    ): Long
    @JvmStatic external fun situ(hidden: Long, gate: Long): Long
    @JvmStatic external fun chunkGatedDeltaRule(
        q: Long,
        k: Long,
        v: Long,
        g: Long,
        beta: Long,
        chunkSize: Long,
    ): Long

    // ---- ACE Music V1 Flash / Audio / Autoregressive Ops ----
    @JvmStatic external fun flip(handle: Long, dims: LongArray): Long
    @JvmStatic external fun sliceCopyInPlace(dstHandle: Long, dim: Long, start: Long, srcHandle: Long)
    @JvmStatic external fun sliceAddInPlace(dstHandle: Long, dim: Long, start: Long, srcHandle: Long, alpha: Double)
    @JvmStatic external fun istftRealImag(
        realHandle: Long,
        imagHandle: Long,
        nFft: Long,
        hopLength: Long,
        length: Long,
        padLastFreqBin: Boolean,
    ): Long
    @JvmStatic external fun chunkGatedDeltaRuleWithState(
        q: Long,
        k: Long,
        v: Long,
        g: Long,
        beta: Long,
        initialState: Long,
        chunkSize: Long,
    ): LongArray
    @JvmStatic external fun deltanetDecodeStep(
        qkvProj: Long,
        z: Long,
        a: Long,
        b: Long,
        convWeight: Long,
        aLog: Long,
        dtBias: Long,
        normWeight: Long,
        convState: Long,
        recurrentState: Long,
        numKeyHeads: Long,
        numValueHeads: Long,
        keyHeadDim: Long,
        valueHeadDim: Long,
        eps: Double,
    ): Long
    @JvmStatic external fun sampleLogitsTopKTopP(
        logits: Long,
        penaltyIndices: LongArray?,
        penaltyScales: FloatArray?,
        topK: Int,
        topP: Double,
        temperature: Double,
        uniformSample: Double,
    ): Long
}

object NativeAimdo {
    init {
        NativeLibraryLoader.ensureLoaded()
    }

    @JvmStatic external fun loadLibrary(path: String): Boolean
    @JvmStatic external fun initDevice(deviceId: Int, extraVramHeadroom: Long, simpleVramHeadroom: Long): Boolean
    @JvmStatic external fun deinit()
    @JvmStatic external fun getDevCtx(deviceId: Int): Long
    @JvmStatic external fun getTotalVramUsage(devCtx: Long): Long
    @JvmStatic external fun setSimpleVramHeadroom(headroomBytes: Long)
    @JvmStatic external fun vbarAllocate(devCtx: Long, sizeBytes: Long, deviceId: Int): Long
    @JvmStatic external fun vbarGetBaseAddr(devCtx: Long, vbarPtr: Long): Long
    @JvmStatic external fun vbarPrioritize(devCtx: Long, vbarPtr: Long)
    @JvmStatic external fun vbarDeprioritize(devCtx: Long, vbarPtr: Long)
    @JvmStatic external fun vbarFault(devCtx: Long, vbarPtr: Long, offset: Long, sizeBytes: Long): Int
    @JvmStatic external fun vbarUnpin(devCtx: Long, vbarPtr: Long, offset: Long, sizeBytes: Long): Boolean
    @JvmStatic external fun vbarLoadedSize(devCtx: Long, vbarPtr: Long): Long
    @JvmStatic external fun vbarFreeMemory(devCtx: Long, vbarPtr: Long, sizeBytes: Long): Long
    @JvmStatic external fun vbarFree(devCtx: Long, vbarPtr: Long)
    @JvmStatic external fun vbarsAnalyze(devCtx: Long): Long
    @JvmStatic external fun vbarStageTensor(
        devCtx: Long,
        vbarPtr: Long,
        baseAddr: Long,
        offset: Long,
        deviceId: Int,
        srcTensorHandle: Long,
    ): Long
}
