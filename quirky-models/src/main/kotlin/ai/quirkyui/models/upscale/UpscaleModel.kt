package ai.quirkyui.models.upscale

import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Native LibTorch super-resolution upscaler supporting the dominant Spandrel/ComfyUI
 * upscaler architectures:
 * - **RRDBNet** (ESRGAN, Real-ESRGAN x2/x4, BSRGAN, 4x-UltraSharp, Remacri, NMKD-Siax)
 * - **SRVGGNetCompact** (Real-ESRGAN Compact / realesr-animevideov3)
 * - **RCAN** (Residual Channel Attention Network, e.g. 2x-AnimeSharpV4_RCAN)
 *
 * Loads weights directly from `.safetensors` or PyTorch `.pth` / `.pt` zip archives via [PyTorchZipFile].
 */
class UpscaleModel(
    val modelName: String,
    val architecture: String,
    val scale: Int,
    private val weights: Map<String, Tensor>,
    private val runner: UpscaleRunner,
    val device: Device,
    val dtype: DType,
) : AutoCloseable {

    interface UpscaleRunner {
        fun forward(nchw: Tensor): Tensor
    }

    /**
     * Upscales a ComfyUI `[B, H, W, C]` float32 `[0..1]` image tensor using tiled inference
     * with feathered overlap blending, returning `[B, H*scale, W*scale, C]` clamped to `[0..1]`.
     */
    fun upscaleImage(
        imageBhwc: Tensor,
        tileSize: Int = 512,
        tileOverlap: Int = 32,
    ): Tensor = tensorScope {
        val shape = imageBhwc.shape
        require(shape.size == 4) { "Expected [B, H, W, C] image tensor, got ${shape.contentToString()}" }
        val batch = shape[0].toInt()
        val height = shape[1].toInt()
        val width = shape[2].toInt()
        val channels = shape[3].toInt()

        val outH = height * scale
        val outW = width * scale
        val outData = FloatArray(batch * outH * outW * channels)
        val inData = imageBhwc.to(Device.CPU, DType.FLOAT32).also { track(it) }.toFloatArray()

        // Ensure VRAM headroom on CUDA (evict cached diffusion/VAE models if needed)
        if (device.isCuda) {
            val neededBytes = 600_000_000L
            val freeBytes = TorchRuntime.cudaMemoryInfo(device.index).freeBytes
            if (freeBytes < neededBytes) {
                VramCoordinator.evictOthers(except = null, targetDevice = device, neededFreeBytes = neededBytes)
                TorchRuntime.emptyCache()
            }
        }

        // Fast path when entire image fits in a single tile
        if (height <= tileSize && width <= tileSize) {
            for (b in 0 until batch) {
                val nchw = bhwcSliceToNchw(inData, b, height, width, channels, 0, 0, height, width)
                val upNchw = try {
                    val gpuIn = nchw.to(device, dtype)
                    try {
                        runner.forward(gpuIn).let { out ->
                            val cpuOut = out.to(Device.CPU, DType.FLOAT32)
                            out.close()
                            cpuOut
                        }
                    } finally {
                        gpuIn.close()
                    }
                } finally {
                    nchw.close()
                }
                val upArr = upNchw.toFloatArray()
                upNchw.close()
                writeNchwToBhwc(upArr, outData, b, outH, outW, channels)
            }
            return@tensorScope keep(Tensor.fromFloatArray(outData, batch.toLong(), outH.toLong(), outW.toLong(), channels.toLong()))
        }

        // Tiled inference with linear feather blending across overlaps
        val stride = (tileSize - tileOverlap * 2).coerceAtLeast(64)
        for (b in 0 until batch) {
            val accum = FloatArray(outH * outW * channels)
            val weightSum = FloatArray(outH * outW)

            var y0 = 0
            while (y0 < height) {
                val y1 = min(height, y0 + tileSize)
                val ty0 = max(0, y1 - tileSize)
                var x0 = 0
                while (x0 < width) {
                    val x1 = min(width, x0 + tileSize)
                    val tx0 = max(0, x1 - tileSize)
                    val th = y1 - ty0
                    val tw = x1 - tx0

                    val nchw = bhwcSliceToNchw(inData, b, height, width, channels, ty0, tx0, th, tw)
                    val upNchw = try {
                        val gpuIn = nchw.to(device, dtype)
                        try {
                            runner.forward(gpuIn).let { out ->
                                val cpuOut = out.to(Device.CPU, DType.FLOAT32)
                                out.close()
                                cpuOut
                            }
                        } finally {
                            gpuIn.close()
                        }
                    } finally {
                        nchw.close()
                    }
                    val upArr = upNchw.toFloatArray()
                    upNchw.close()

                    val outTh = th * scale
                    val outTw = tw * scale
                    val feather = (tileOverlap * scale).coerceAtLeast(1)
                    val outPlane = outTh * outTw

                    for (py in 0 until outTh) {
                        val wy = min(
                            if (ty0 > 0) (py + 1f) / feather else 1f,
                            if (y1 < height) (outTh - py) / feather.toFloat() else 1f,
                        ).coerceIn(0.01f, 1f)
                        val gy = ty0 * scale + py
                        for (px in 0 until outTw) {
                            val wx = min(
                                if (tx0 > 0) (px + 1f) / feather else 1f,
                                if (x1 < width) (outTw - px) / feather.toFloat() else 1f,
                            ).coerceIn(0.01f, 1f)
                            val w = wx * wy
                            val gx = tx0 * scale + px
                            val gIdx = gy * outW + gx
                            weightSum[gIdx] += w
                            val srcPix = py * outTw + px
                            val dstBase = gIdx * channels
                            for (c in 0 until channels) {
                                accum[dstBase + c] += upArr[c * outPlane + srcPix] * w
                            }
                        }
                    }

                    if (x1 >= width) break
                    x0 += stride
                }
                if (y1 >= height) break
                y0 += stride
            }

            val bBase = b * outH * outW * channels
            for (i in 0 until outH * outW) {
                val inv = if (weightSum[i] > 0f) 1f / weightSum[i] else 1f
                val dst = bBase + i * channels
                val src = i * channels
                for (c in 0 until channels) {
                    outData[dst + c] = (accum[src + c] * inv).coerceIn(0f, 1f)
                }
            }
        }
        keep(Tensor.fromFloatArray(outData, batch.toLong(), outH.toLong(), outW.toLong(), channels.toLong()))
    }

    override fun close() {
        weights.values.forEach { runCatching { it.close() } }
    }

    companion object {
        private val logger = LoggerFactory.getLogger(UpscaleModel::class.java)

        fun load(
            file: File,
            device: Device = Device.default(),
            dtype: DType = if (device.isCuda) DType.FLOAT16 else DType.FLOAT32,
        ): UpscaleModel {
            val rawWeights: Map<String, Tensor> = when {
                file.extension.equals("safetensors", ignoreCase = true) -> {
                    SafetensorsFile(file).use { sf ->
                        sf.keys.associateWith { k -> sf.loadTensor(k, device = device, dtype = dtype, autoTrack = false) }
                    }
                }
                PyTorchZipFile.isPyTorchZip(file) -> {
                    PyTorchZipFile(file).use { pf -> pf.loadAll(device = device, targetDType = dtype) }
                }
                else -> error("Unsupported upscaler weight format '${file.name}' (expected .safetensors or PyTorch zip .pth/.pt)")
            }

            return try {
                fromStateDict(file.name, rawWeights, device, dtype)
            } catch (e: Throwable) {
                rawWeights.values.forEach { runCatching { it.close() } }
                throw e
            }
        }

        fun fromStateDict(
            modelName: String,
            rawWeights: Map<String, Tensor>,
            device: Device,
            dtype: DType,
        ): UpscaleModel {
            // Strip optional "module." prefix
            val sd = rawWeights.entries.associate { (k, v) -> k.removePrefix("module.") to v }

            // 1. Classic ESRGAN (model.0.weight, model.1.sub.0.RDB1.conv1.0.weight, ...)
            if ("model.0.weight" in sd && sd.keys.any { it.startsWith("model.1.sub.") }) {
                val mapped = mapClassicEsrganKeys(sd)
                return buildRrdbNet(modelName, mapped, device, dtype)
            }

            // 2. Modern Real-ESRGAN / BasicSR RRDBNet (conv_first.weight, body.0.rdb1.conv1.weight, ...)
            if ("conv_first.weight" in sd && sd.keys.any { it.startsWith("body.0.rdb1.") }) {
                return buildRrdbNet(modelName, sd, device, dtype)
            }

            // 3. SRVGGNetCompact (Real-ESRGAN Compact: body.0.weight, body.1.weight [1D PReLU], ...)
            if ("body.0.weight" in sd && "body.1.weight" in sd && sd["body.1.weight"]!!.shape.size == 1) {
                return buildSrvggCompact(modelName, sd, device, dtype)
            }

            // 4. RCAN (Residual Channel Attention Network: head.0.weight, body.0.body.0.body.3.conv_du.0.weight, tail.1.weight)
            if ("head.0.weight" in sd && "body.0.body.0.body.3.conv_du.0.weight" in sd && "tail.1.weight" in sd) {
                return buildRcan(modelName, sd, device, dtype)
            }

            error(
                "Unrecognized upscaler architecture in '$modelName' (sample keys: ${sd.keys.take(8)}). " +
                    "Supported native architectures: RRDBNet (ESRGAN / Real-ESRGAN), SRVGGNetCompact, and RCAN."
            )
        }

        private fun mapClassicEsrganKeys(sd: Map<String, Tensor>): Map<String, Tensor> {
            val out = LinkedHashMap<String, Tensor>(sd.size)
            val blockIndices = sd.keys.mapNotNull { k ->
                Regex("""^model\.1\.sub\.(\d+)\.RDB""").find(k)?.groupValues?.get(1)?.toIntOrNull()
            }
            val numBlocks = (blockIndices.maxOrNull() ?: 22) + 1
            val convBodyPrefix = "model.1.sub.$numBlocks."

            // Find upsample conv indices (model.3, model.6, model.9, ...) before final two convs
            val topConvIndices = sd.keys.mapNotNull { k ->
                Regex("""^model\.(\d+)\.weight$""").find(k)?.groupValues?.get(1)?.toIntOrNull()
            }.filter { it >= 2 }.sorted()

            val convLastIdx = topConvIndices.last()
            val convHrIdx = topConvIndices[topConvIndices.size - 2]
            val upIndices = topConvIndices.dropLast(2)

            for ((k, v) in sd) {
                val newKey = when {
                    k.startsWith("model.0.") -> k.replaceFirst("model.0.", "conv_first.")
                    k.startsWith(convBodyPrefix) -> k.replaceFirst(convBodyPrefix, "conv_body.")
                    k.startsWith("model.1.sub.") -> {
                        // model.1.sub.<i>.RDB<r>.conv<c>.0.<param> -> body.<i>.rdb<r>.conv<c>.<param>
                        val m = Regex("""^model\.1\.sub\.(\d+)\.RDB(\d+)\.conv(\d+)\.0\.(.+)$""").matchEntire(k)
                        if (m != null) "body.${m.groupValues[1]}.rdb${m.groupValues[2]}.conv${m.groupValues[3]}.${m.groupValues[4]}"
                        else k
                    }
                    k.startsWith("model.$convHrIdx.") -> k.replaceFirst("model.$convHrIdx.", "conv_hr.")
                    k.startsWith("model.$convLastIdx.") -> k.replaceFirst("model.$convLastIdx.", "conv_last.")
                    else -> {
                        val m = Regex("""^model\.(\d+)\.(.+)$""").matchEntire(k)
                        val upPos = m?.groupValues?.get(1)?.toIntOrNull()?.let { upIndices.indexOf(it) } ?: -1
                        if (upPos >= 0 && m != null) "conv_up${upPos + 1}.${m.groupValues[2]}" else k
                    }
                }
                out[newKey] = v
            }
            return out
        }

        private fun buildRrdbNet(
            modelName: String,
            sd: Map<String, Tensor>,
            device: Device,
            dtype: DType,
        ): UpscaleModel {
            val convFirstW = sd["conv_first.weight"] ?: error("RRDBNet missing conv_first.weight")
            val inCh = convFirstW.shape[1].toInt()
            val numBlocks = sd.keys.mapNotNull {
                Regex("""^body\.(\d+)\.rdb1\.conv1\.weight$""").find(it)?.groupValues?.get(1)?.toIntOrNull()
            }.maxOrNull()?.plus(1) ?: error("RRDBNet has no body.<i>.rdb1 blocks")

            val upKeys = (1..4).filter { "conv_up$it.weight" in sd }
            val unshuffleFactor = when (inCh) {
                12 -> 2 // Real-ESRGAN x2plus (3 * 2^2)
                48 -> 4 // Real-ESRGAN x1 (3 * 4^2)
                else -> 1
            }
            val rawUpScale = 1 shl upKeys.size
            val effectiveScale = (rawUpScale / unshuffleFactor).coerceAtLeast(1)

            val runner = object : UpscaleRunner {
                override fun forward(nchw: Tensor): Tensor = tensorScope {
                    var feat = if (unshuffleFactor > 1) {
                        track(pixelUnshuffle(nchw, unshuffleFactor))
                    } else {
                        nchw
                    }

                    val bodyStart = track(conv3x3(feat, sd, "conv_first"))
                    var x = bodyStart

                    for (b in 0 until numBlocks) {
                        val next = runRrdb(x, sd, "body.$b")
                        if (x !== bodyStart) release(x)
                        x = track(next)
                    }

                    val bodyOut = track(conv3x3(x, sd, "conv_body"))
                    x = track(bodyStart.add(bodyOut))

                    for (u in upKeys) {
                        val h2 = x.shape[2] * 2L
                        val w2 = x.shape[3] * 2L
                        val up = track(x.interpolate2d(h2, w2, mode = "nearest", alignCorners = false))
                        val conv = track(conv3x3(up, sd, "conv_up$u"))
                        x = track(leakyRelu(conv, 0.2))
                    }

                    val hr = track(leakyRelu(track(conv3x3(x, sd, "conv_hr")), 0.2))
                    keep(conv3x3(hr, sd, "conv_last"))
                }
            }

            logger.info("Loaded RRDBNet upscaler '{}' (scale={}x, blocks={}, unshuffle={})", modelName, effectiveScale, numBlocks, unshuffleFactor)
            return UpscaleModel(modelName, "RRDBNet", effectiveScale, sd, runner, device, dtype)
        }

        private fun buildSrvggCompact(
            modelName: String,
            sd: Map<String, Tensor>,
            device: Device,
            dtype: DType,
        ): UpscaleModel {
            val layerIndices = sd.keys.mapNotNull {
                Regex("""^body\.(\d+)\.weight$""").find(it)?.groupValues?.get(1)?.toIntOrNull()
            }.sorted()
            val lastIdx = layerIndices.last()
            val inCh = sd["body.0.weight"]!!.shape[1].toInt()
            val lastOutCh = sd["body.$lastIdx.weight"]!!.shape[0].toInt()
            val scale = sqrt((lastOutCh / inCh.coerceAtLeast(1)).toDouble()).toInt().coerceAtLeast(1)

            val runner = object : UpscaleRunner {
                override fun forward(nchw: Tensor): Tensor = tensorScope {
                    var x = nchw
                    for (idx in layerIndices) {
                        val w = sd["body.$idx.weight"]!!
                        x = if (w.shape.size == 4) {
                            track(conv3x3(x, sd, "body.$idx"))
                        } else {
                            // 1D PReLU parameter
                            track(prelu(x, w))
                        }
                    }
                    val shuffled = track(pixelShuffle(x, scale))
                    val base = track(
                        nchw.interpolate2d(
                            nchw.shape[2] * scale.toLong(),
                            nchw.shape[3] * scale.toLong(),
                            mode = "nearest",
                            alignCorners = false,
                        )
                    )
                    keep(shuffled.add(base))
                }
            }

            logger.info("Loaded SRVGGNetCompact upscaler '{}' (scale={}x, layers={})", modelName, scale, layerIndices.size)
            return UpscaleModel(modelName, "SRVGGNetCompact", scale, sd, runner, device, dtype)
        }

        private fun buildRcan(
            modelName: String,
            sd: Map<String, Tensor>,
            device: Device,
            dtype: DType,
        ): UpscaleModel {
            val groupIndices = sd.keys.mapNotNull {
                Regex("""^body\.(\d+)\.body\.0\.body\.0\.weight$""").find(it)?.groupValues?.get(1)?.toIntOrNull()
            }.distinct().sorted()
            val numGroups = groupIndices.size
            val blockIndices = sd.keys.mapNotNull {
                Regex("""^body\.0\.body\.(\d+)\.body\.0\.weight$""").find(it)?.groupValues?.get(1)?.toIntOrNull()
            }.distinct().sorted()
            val numBlocks = blockIndices.size

            // Upsampler convs under tail.0.<idx>.weight (e.g. tail.0.0 for 2x/3x, tail.0.0 + tail.0.2 for 4x)
            val tailUpStages = sd.keys.mapNotNull {
                Regex("""^tail\.0\.(\d+)\.weight$""").find(it)?.groupValues?.get(1)?.toIntOrNull()
            }.distinct().sorted().map { idx ->
                val w = sd["tail.0.$idx.weight"]!!
                val ratio = (w.shape[0] / w.shape[1]).toInt()
                val factor = sqrt(ratio.toDouble()).toInt().coerceAtLeast(1)
                idx to factor
            }
            val scale = tailUpStages.fold(1) { acc, (_, f) -> acc * f }
            val hasSubMean = "sub_mean.weight" in sd
            val hasAddMean = "add_mean.weight" in sd

            val runner = object : UpscaleRunner {
                override fun forward(nchw: Tensor): Tensor = tensorScope {
                    var x = if (hasSubMean) track(conv1x1(nchw, sd, "sub_mean")) else nchw
                    val headOut = track(conv3x3(x, sd, "head.0"))
                    var res = headOut

                    for (g in 0 until numGroups) {
                        val groupIn = res
                        var gx = groupIn
                        for (b in 0 until numBlocks) {
                            val nextGx = tensorScope {
                                val bp = "body.$g.body.$b.body"
                                val c1 = conv3x3(gx, sd, "$bp.0").relu()
                                val c2 = conv3x3(c1, sd, "$bp.2")
                                // Channel Attention (CALayer): global avg pool -> 1x1 -> ReLU -> 1x1 -> Sigmoid
                                val gap = c2.mean(longArrayOf(2L, 3L), keepDim = true)
                                val ca1 = conv1x1(gap, sd, "$bp.3.conv_du.0").relu()
                                val ca2 = conv1x1(ca1, sd, "$bp.3.conv_du.2").sigmoid()
                                val weighted = c2 * ca2
                                keep(gx + weighted)
                            }
                            if (gx !== groupIn) release(gx)
                            gx = track(nextGx)
                        }
                        val groupTail = track(conv3x3(gx, sd, "body.$g.body.$numBlocks"))
                        if (gx !== groupIn) release(gx)
                        val nextRes = track(groupIn + groupTail)
                        release(groupTail)
                        if (groupIn !== headOut) release(groupIn)
                        res = nextRes
                    }

                    val bodyTail = track(conv3x3(res, sd, "body.$numGroups"))
                    var up = track(headOut + bodyTail)
                    for ((idx, factor) in tailUpStages) {
                        val conv = track(conv3x3(up, sd, "tail.0.$idx"))
                        up = if (factor > 1) track(pixelShuffle(conv, factor)) else conv
                    }
                    val out = track(conv3x3(up, sd, "tail.1"))
                    keep(if (hasAddMean) conv1x1(out, sd, "add_mean") else out)
                }
            }

            logger.info(
                "Loaded RCAN upscaler '{}' (scale={}x, groups={}, blocks={}, meanShift={})",
                modelName, scale, numGroups, numBlocks, hasSubMean,
            )
            return UpscaleModel(modelName, "RCAN", scale, sd, runner, device, dtype)
        }

        private fun conv1x1(x: Tensor, sd: Map<String, Tensor>, prefix: String): Tensor {
            val w = sd["$prefix.weight"] ?: error("Missing weight '$prefix.weight'")
            val b = sd["$prefix.bias"]
            return x.conv2d(w, b, stride = 1 to 1, padding = 0 to 0)
        }

        private fun conv3x3(x: Tensor, sd: Map<String, Tensor>, prefix: String): Tensor {
            val w = sd["$prefix.weight"] ?: error("Missing weight '$prefix.weight'")
            val b = sd["$prefix.bias"]
            return x.conv2d(w, b, stride = 1 to 1, padding = 1 to 1)
        }

        private fun runRrdb(x: Tensor, sd: Map<String, Tensor>, prefix: String): Tensor = tensorScope {
            val r1 = track(runRdb(x, sd, "$prefix.rdb1"))
            val r2 = track(runRdb(r1, sd, "$prefix.rdb2"))
            val r3 = track(runRdb(r2, sd, "$prefix.rdb3"))
            val scaled = track(r3 * 0.2)
            keep(x + scaled)
        }

        private fun runRdb(x: Tensor, sd: Map<String, Tensor>, prefix: String): Tensor = tensorScope {
            val x1 = track(leakyRelu(track(conv3x3(x, sd, "$prefix.conv1")), 0.2))
            val c1 = track(Tensor.cat(listOf(x, x1), dim = 1))
            val x2 = track(leakyRelu(track(conv3x3(c1, sd, "$prefix.conv2")), 0.2))
            val c2 = track(Tensor.cat(listOf(x, x1, x2), dim = 1))
            val x3 = track(leakyRelu(track(conv3x3(c2, sd, "$prefix.conv3")), 0.2))
            val c3 = track(Tensor.cat(listOf(x, x1, x2, x3), dim = 1))
            val x4 = track(leakyRelu(track(conv3x3(c3, sd, "$prefix.conv4")), 0.2))
            val c4 = track(Tensor.cat(listOf(x, x1, x2, x3, x4), dim = 1))
            val x5 = track(conv3x3(c4, sd, "$prefix.conv5"))
            val scaled = track(x5 * 0.2)
            keep(x + scaled)
        }

        private fun leakyRelu(x: Tensor, alpha: Double): Tensor = tensorScope {
            val pos = track(x.relu())
            val neg = track(track(-x).relu())
            val scaledNeg = track(neg * alpha)
            keep(pos - scaledNeg)
        }

        private fun prelu(x: Tensor, weight: Tensor): Tensor = tensorScope {
            val pos = track(x.relu())
            val neg = track(track(-x).relu())
            val w = track(weight.reshape(1L, -1L, 1L, 1L))
            val scaledNeg = track(neg * w)
            keep(pos - scaledNeg)
        }

        private fun pixelShuffle(x: Tensor, scale: Int): Tensor = tensorScope {
            val b = x.shape[0]
            val c = x.shape[1]
            val h = x.shape[2]
            val w = x.shape[3]
            val s = scale.toLong()
            val outC = c / (s * s)
            val reshaped = track(x.reshape(b, outC, s, s, h, w))
            val permuted = track(reshaped.permute(0, 1, 4, 2, 5, 3))
            keep(permuted.contiguous().reshape(b, outC, h * s, w * s))
        }

        private fun pixelUnshuffle(x: Tensor, scale: Int): Tensor = tensorScope {
            val b = x.shape[0]
            val c = x.shape[1]
            val h = x.shape[2]
            val w = x.shape[3]
            val s = scale.toLong()
            // Pad to multiple of scale if needed
            val padH = ((s - (h % s)) % s).toInt()
            val padW = ((s - (w % s)) % s).toInt()
            val padded = if (padH > 0 || padW > 0) {
                track(x.pad(longArrayOf(0L, padW.toLong(), 0L, padH.toLong()), mode = "reflect"))
            } else x
            val ph = padded.shape[2]
            val pw = padded.shape[3]
            val reshaped = track(padded.reshape(b, c, ph / s, s, pw / s, s))
            val permuted = track(reshaped.permute(0, 1, 3, 5, 2, 4))
            keep(permuted.contiguous().reshape(b, c * s * s, ph / s, pw / s))
        }

        private fun bhwcSliceToNchw(
            bhwc: FloatArray,
            batchIdx: Int,
            fullH: Int,
            fullW: Int,
            channels: Int,
            y0: Int,
            x0: Int,
            h: Int,
            w: Int,
        ): Tensor {
            val out = FloatArray(channels * h * w)
            val bBase = batchIdx * fullH * fullW * channels
            val plane = h * w
            for (y in 0 until h) {
                val srcRow = bBase + (y0 + y) * fullW * channels
                val dstRow = y * w
                for (x in 0 until w) {
                    val srcPix = srcRow + (x0 + x) * channels
                    val dstPix = dstRow + x
                    for (c in 0 until channels) {
                        out[c * plane + dstPix] = bhwc[srcPix + c]
                    }
                }
            }
            return Tensor.fromFloatArray(out, 1L, channels.toLong(), h.toLong(), w.toLong())
        }

        private fun writeNchwToBhwc(
            nchw: FloatArray,
            bhwcOut: FloatArray,
            batchIdx: Int,
            outH: Int,
            outW: Int,
            channels: Int,
        ) {
            val plane = outH * outW
            val bBase = batchIdx * plane * channels
            for (i in 0 until plane) {
                val dst = bBase + i * channels
                for (c in 0 until channels) {
                    bhwcOut[dst + c] = nchw[c * plane + i].coerceIn(0f, 1f)
                }
            }
        }
    }
}
