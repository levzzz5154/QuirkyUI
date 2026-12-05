package ai.quirkyui.models.sdxl

import ai.quirkyui.core.Conditioning
import ai.quirkyui.core.ImageBatch
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import org.slf4j.LoggerFactory
import java.io.File
import kotlin.math.ln

/**
 * Residuals emitted by a ControlNet forward pass and injected into SDXL UNet's
 * middle block and `output_blocks.0..8` skip connections.
 */
data class ControlNetResiduals(
    val outputSkips: List<Tensor>, // 9 tensors matching input_blocks.0..8
    val middle: Tensor?,
) : AutoCloseable {
    override fun close() {
        outputSkips.forEach { if (!it.isClosed) it.close() }
        middle?.let { if (!it.isClosed) it.close() }
    }
}

/**
 * Chained ControlNet attachment stored in `ConditioningEntry.metadata["control"]`
 * (matching ComfyUI's `ControlNetApply` / `ControlNetApplyAdvanced` convention).
 */
data class ControlNetApplication(
    val controlNet: SdxlControlNet,
    val hintImage: ImageBatch,
    val strength: Float = 1.0f,
    val startPercent: Float = 0.0f,
    val endPercent: Float = 1.0f,
    val previous: ControlNetApplication? = null,
) {
    fun flatten(): List<ControlNetApplication> {
        val list = mutableListOf<ControlNetApplication>()
        var cur: ControlNetApplication? = this
        while (cur != null) {
            list.add(cur)
            cur = cur.previous
        }
        return list.reversed()
    }
}

/**
 * Native LibTorch SDXL ControlNet encoder supporting standard ComfyUI/OpenAI-keyed
 * `.safetensors` ControlNet checkpoints (`input_hint_block.*`, `input_blocks.0..8`,
 * `zero_convs.0..8`, `middle_block.*`, `middle_block_out.*`).
 */
class SdxlControlNet(
    val weights: WeightStore,
    val computeDtype: DType = DType.FLOAT16,
    val name: String = "SDXL ControlNet",
) : AutoCloseable {

    private val prefix: String = when {
        weights.keys.any { it.startsWith("control_model.") } -> "control_model"
        else -> ""
    }

    private fun k(sub: String): String = if (prefix.isEmpty()) sub else "$prefix.$sub"

    fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device)
    }

    private fun timestepEmbedding(timesteps: FloatArray, dim: Int, device: Device): Tensor = tensorScope {
        val half = dim / 2
        val freqs = FloatArray(half) { i ->
            kotlin.math.exp(-ln(10000.0) * i.toDouble() / half.toDouble()).toFloat()
        }
        val tTensor = Tensor.fromFloatArray(timesteps, timesteps.size.toLong(), 1L).to(device)
        val fTensor = Tensor.fromFloatArray(freqs, 1L, half.toLong()).to(device)
        val args = tTensor * fTensor
        Tensor.cat(listOf(args.cos(), args.sin()), dim = -1).to(dtype = computeDtype)
    }

    private fun encodeAdm(cond: Conditioning, batchSize: Int, device: Device): Tensor = tensorScope {
        val entry = cond.first()
        val pooled = (entry.metadata["pooled_output"] as? Tensor)
            ?: Tensor.zeros(1, 1280, dtype = computeDtype, device = device)
        val pooledDev = pooled.to(device = device, dtype = computeDtype)
        val width = (entry.metadata["width"] as? Number)?.toFloat() ?: 1024f
        val height = (entry.metadata["height"] as? Number)?.toFloat() ?: 1024f
        val cropW = (entry.metadata["crop_w"] as? Number)?.toFloat() ?: 0f
        val cropH = (entry.metadata["crop_h"] as? Number)?.toFloat() ?: 0f
        val targetW = (entry.metadata["target_width"] as? Number)?.toFloat() ?: width
        val targetH = (entry.metadata["target_height"] as? Number)?.toFloat() ?: height

        val sizeVals = floatArrayOf(height, width, cropH, cropW, targetH, targetW)
        val sizeEmb = timestepEmbedding(sizeVals, 256, device).reshape(1, 1536)
        val adm = Tensor.cat(listOf(pooledDev, sizeEmb), dim = -1)
        if (adm.size(0).toInt() < batchSize) adm.repeat(batchSize.toLong(), 1L) else adm
    }

    private fun encodeHint(hintImage: ImageBatch, targetH: Long, targetW: Long, batchSize: Int, device: Device): Tensor = tensorScope {
        // Convert ComfyUI [B, H, W, C] float32 [0..1] -> [B, 3, targetH*8, targetW*8]
        val img = hintImage.tensor.to(device = device, dtype = computeDtype)
        var nchw = img.permute(0, 3, 1, 2).contiguous()
        if (nchw.size(1) > 3L) {
            nchw = nchw.slice(1, 0, 3)
        }
        val reqH = targetH * 8L
        val reqW = targetW * 8L
        if (nchw.size(2) != reqH || nchw.size(3) != reqW) {
            nchw = nchw.interpolate2d(reqH, reqW, mode = "bilinear", alignCorners = false)
        }
        if (nchw.size(0).toInt() < batchSize) {
            nchw = nchw.repeat(batchSize.toLong(), 1L, 1L, 1L)
        }

        // Run input_hint_block sequential convs (0, 2, 4, 6, 8, 10, 12, 14) with SiLU between them
        val convIndices = weights.keys.mapNotNull { key ->
            val p = k("input_hint_block.")
            if (key.startsWith(p) && key.endsWith(".weight")) {
                key.removePrefix(p).removeSuffix(".weight").toIntOrNull()
            } else null
        }.sorted()

        var h = nchw
        for ((pos, idx) in convIndices.withIndex()) {
            val w = weights.weight(k("input_hint_block.$idx.weight"), device, computeDtype)
            val b = weights.opt(k("input_hint_block.$idx.bias"))?.to(device = device, dtype = computeDtype)
            // Standard ControlNet hint block uses stride=2 on conv indices 4, 8, 12 (2x2x2 = 8x downsample)
            val stride = if (idx == 4 || idx == 8 || idx == 12) 2 to 2 else 1 to 1
            h = h.conv2d(w, b, stride = stride, padding = 1 to 1)
            if (pos < convIndices.lastIndex) {
                h = h.silu()
            }
        }
        if (h.size(2) != targetH || h.size(3) != targetW) {
            h = h.interpolate2d(targetH, targetW, mode = "bilinear", alignCorners = false)
        }
        keep(h)
    }

    private fun resBlock(bp: String, x: Tensor, emb: Tensor, device: Device): Tensor = tensorScope {
        var h = x.groupNorm(
            32,
            weights.weight("$bp.in_layers.0.weight", device, computeDtype),
            weights.weight("$bp.in_layers.0.bias", device, computeDtype),
            1e-5,
        ).silu()
        h = h.conv2d(
            weights.weight("$bp.in_layers.2.weight", device, computeDtype),
            weights.weight("$bp.in_layers.2.bias", device, computeDtype),
            padding = 1 to 1,
        )
        val embOut = emb.silu().linear(
            weights.weight("$bp.emb_layers.1.weight", device, computeDtype),
            weights.weight("$bp.emb_layers.1.bias", device, computeDtype),
        ).unsqueeze(-1).unsqueeze(-1)
        h = h + embOut
        h = h.groupNorm(
            32,
            weights.weight("$bp.out_layers.0.weight", device, computeDtype),
            weights.weight("$bp.out_layers.0.bias", device, computeDtype),
            1e-5,
        ).silu()
        h = h.conv2d(
            weights.weight("$bp.out_layers.3.weight", device, computeDtype),
            weights.weight("$bp.out_layers.3.bias", device, computeDtype),
            padding = 1 to 1,
        )
        val skip = if (weights.contains("$bp.skip_connection.weight")) {
            x.conv2d(
                weights.weight("$bp.skip_connection.weight", device, computeDtype),
                weights.weight("$bp.skip_connection.bias", device, computeDtype),
            )
        } else x
        keep(skip + h)
    }

    private fun crossAttention(bp: String, x: Tensor, context: Tensor?, numHeads: Long, headDim: Long, device: Device): Tensor = tensorScope {
        val ctx = context ?: x
        val b = x.size(0); val seqQ = x.size(1); val seqK = ctx.size(1)
        val q = x.linear(weights.weight("$bp.to_q.weight", device, computeDtype)).reshape(b, seqQ, numHeads, headDim).transpose(1, 2)
        val k = ctx.linear(weights.weight("$bp.to_k.weight", device, computeDtype)).reshape(b, seqK, numHeads, headDim).transpose(1, 2)
        val v = ctx.linear(weights.weight("$bp.to_v.weight", device, computeDtype)).reshape(b, seqK, numHeads, headDim).transpose(1, 2)
        val out = Tensor.sdpa(q, k, v).transpose(1, 2).contiguous().reshape(b, seqQ, numHeads * headDim)
        keep(out.linear(weights.weight("$bp.to_out.0.weight", device, computeDtype), weights.weight("$bp.to_out.0.bias", device, computeDtype)))
    }

    private fun spatialTransformer(bp: String, x: Tensor, context: Tensor, numHeads: Long, headDim: Long, device: Device): Tensor = tensorScope {
        val depth = weights.keys.mapNotNull { key ->
            val pref = "$bp.transformer_blocks."
            if (key.startsWith(pref)) key.removePrefix(pref).substringBefore('.').toIntOrNull() else null
        }.maxOrNull()?.plus(1) ?: return@tensorScope keep(x.clone())

        val b = x.size(0); val c = x.size(1); val h = x.size(2); val w = x.size(3)
        var t = x.groupNorm(32, weights.weight("$bp.norm.weight", device, computeDtype), weights.weight("$bp.norm.bias", device, computeDtype), 1e-6)
        t = t.permute(0, 2, 3, 1).contiguous().reshape(b, h * w, c)
        val projInW = weights.weight("$bp.proj_in.weight", device, computeDtype)
        val projInB = weights.weight("$bp.proj_in.bias", device, computeDtype)
        t = if (projInW.ndim == 2) t.linear(projInW, projInB) else t.linear(projInW.squeeze(-1).squeeze(-1), projInB)

        for (i in 0 until depth) {
            t = tensorScope {
                val tb = "$bp.transformer_blocks.$i"
                val n1 = t.layerNorm(weight = weights.weight("$tb.norm1.weight", device, computeDtype), bias = weights.weight("$tb.norm1.bias", device, computeDtype), eps = 1e-5)
                val t1 = t + crossAttention("$tb.attn1", n1, null, numHeads, headDim, device)
                val n2 = t1.layerNorm(weight = weights.weight("$tb.norm2.weight", device, computeDtype), bias = weights.weight("$tb.norm2.bias", device, computeDtype), eps = 1e-5)
                val t2 = t1 + crossAttention("$tb.attn2", n2, context, numHeads, headDim, device)
                val n3 = t2.layerNorm(weight = weights.weight("$tb.norm3.weight", device, computeDtype), bias = weights.weight("$tb.norm3.bias", device, computeDtype), eps = 1e-5)
                val proj = n3.linear(weights.weight("$tb.ff.net.0.proj.weight", device, computeDtype), weights.weight("$tb.ff.net.0.proj.bias", device, computeDtype))
                val (a, gate) = proj.chunk(2, dim = -1)
                val ff = (a * gate.gelu(approximate = false)).linear(weights.weight("$tb.ff.net.2.weight", device, computeDtype), weights.weight("$tb.ff.net.2.bias", device, computeDtype))
                keep(t2 + ff)
            }
        }

        val projOutW = weights.weight("$bp.proj_out.weight", device, computeDtype)
        val projOutB = weights.weight("$bp.proj_out.bias", device, computeDtype)
        t = if (projOutW.ndim == 2) t.linear(projOutW, projOutB) else t.linear(projOutW.squeeze(-1).squeeze(-1), projOutB)
        keep(x + t.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous())
    }

    private fun zeroConv(index: Int, x: Tensor, strength: Float, device: Device): Tensor = tensorScope {
        val w = weights.weight(k("zero_convs.$index.0.weight"), device, computeDtype)
        val b = weights.weight(k("zero_convs.$index.0.bias"), device, computeDtype)
        val z = x.conv2d(w, b)
        keep(if (strength == 1.0f) z else z * strength.toDouble())
    }

    fun forward(
        x: Tensor,
        tVal: Float,
        cond: Conditioning,
        hintImage: ImageBatch,
        strength: Float,
        device: Device,
    ): ControlNetResiduals {
        prepareForInference(device)
        val b = x.size(0).toInt()
        val skips = ArrayList<Tensor>(9)
        var midOut: Tensor? = null

        tensorScope {
            val tEmbIn = timestepEmbedding(FloatArray(b) { tVal }, 320, device)
            var emb = tEmbIn
                .linear(weights.weight(k("time_embed.0.weight"), device, computeDtype), weights.weight(k("time_embed.0.bias"), device, computeDtype))
                .silu()
                .linear(weights.weight(k("time_embed.2.weight"), device, computeDtype), weights.weight(k("time_embed.2.bias"), device, computeDtype))

            if (weights.contains(k("label_emb.0.0.weight"))) {
                val adm = encodeAdm(cond, b, device)
                val admEmb = adm
                    .linear(weights.weight(k("label_emb.0.0.weight"), device, computeDtype), weights.weight(k("label_emb.0.0.bias"), device, computeDtype))
                    .silu()
                    .linear(weights.weight(k("label_emb.0.2.weight"), device, computeDtype), weights.weight(k("label_emb.0.2.bias"), device, computeDtype))
                emb = emb + admEmb
            }

            var context = cond.first().cond.to(device = device, dtype = computeDtype)
            if (context.size(0).toInt() < b) context = context.repeat(b.toLong(), 1L, 1L)

            val guidedHint = encodeHint(hintImage, x.size(2), x.size(3), b, device)

            // input_blocks.0: conv_in + guidedHint
            var h = x.to(device = device, dtype = computeDtype).conv2d(
                weights.weight(k("input_blocks.0.0.weight"), device, computeDtype),
                weights.weight(k("input_blocks.0.0.bias"), device, computeDtype),
                padding = 1 to 1,
            ) + guidedHint
            skips.add(untrackedScope { zeroConv(0, h, strength, device) })

            // input_blocks.1, 2: ResBlock (320)
            h = resBlock(k("input_blocks.1.0"), h, emb, device)
            skips.add(untrackedScope { zeroConv(1, h, strength, device) })
            h = resBlock(k("input_blocks.2.0"), h, emb, device)
            skips.add(untrackedScope { zeroConv(2, h, strength, device) })

            // input_blocks.3: Downsample
            h = h.conv2d(
                weights.weight(k("input_blocks.3.0.op.weight"), device, computeDtype),
                weights.weight(k("input_blocks.3.0.op.bias"), device, computeDtype),
                stride = 2 to 2, padding = 1 to 1,
            )
            skips.add(untrackedScope { zeroConv(3, h, strength, device) })

            // input_blocks.4, 5: ResBlock + SpatialTransformer (640, heads=10)
            h = resBlock(k("input_blocks.4.0"), h, emb, device)
            if (weights.contains(k("input_blocks.4.1.norm.weight"))) {
                h = spatialTransformer(k("input_blocks.4.1"), h, context, numHeads = 10, headDim = 64, device = device)
            }
            skips.add(untrackedScope { zeroConv(4, h, strength, device) })

            h = resBlock(k("input_blocks.5.0"), h, emb, device)
            if (weights.contains(k("input_blocks.5.1.norm.weight"))) {
                h = spatialTransformer(k("input_blocks.5.1"), h, context, numHeads = 10, headDim = 64, device = device)
            }
            skips.add(untrackedScope { zeroConv(5, h, strength, device) })

            // input_blocks.6: Downsample
            h = h.conv2d(
                weights.weight(k("input_blocks.6.0.op.weight"), device, computeDtype),
                weights.weight(k("input_blocks.6.0.op.bias"), device, computeDtype),
                stride = 2 to 2, padding = 1 to 1,
            )
            skips.add(untrackedScope { zeroConv(6, h, strength, device) })

            // input_blocks.7, 8: ResBlock + SpatialTransformer (1280, heads=20)
            h = resBlock(k("input_blocks.7.0"), h, emb, device)
            if (weights.contains(k("input_blocks.7.1.norm.weight"))) {
                h = spatialTransformer(k("input_blocks.7.1"), h, context, numHeads = 20, headDim = 64, device = device)
            }
            skips.add(untrackedScope { zeroConv(7, h, strength, device) })

            h = resBlock(k("input_blocks.8.0"), h, emb, device)
            if (weights.contains(k("input_blocks.8.1.norm.weight"))) {
                h = spatialTransformer(k("input_blocks.8.1"), h, context, numHeads = 20, headDim = 64, device = device)
            }
            skips.add(untrackedScope { zeroConv(8, h, strength, device) })

            // middle_block + middle_block_out
            if (weights.contains(k("middle_block.0.in_layers.0.weight"))) {
                h = resBlock(k("middle_block.0"), h, emb, device)
                if (weights.contains(k("middle_block.1.norm.weight"))) {
                    h = spatialTransformer(k("middle_block.1"), h, context, numHeads = 20, headDim = 64, device = device)
                }
                h = resBlock(k("middle_block.2"), h, emb, device)
                if (weights.contains(k("middle_block_out.0.weight"))) {
                    midOut = untrackedScope {
                        val m = h.conv2d(
                            weights.weight(k("middle_block_out.0.weight"), device, computeDtype),
                            weights.weight(k("middle_block_out.0.bias"), device, computeDtype),
                        )
                        if (strength == 1.0f) m else m * strength.toDouble()
                    }
                }
            }
        }
        return ControlNetResiduals(skips, midOut)
    }

    override fun close() {
        weights.close()
    }

    companion object {
        private val logger = LoggerFactory.getLogger(SdxlControlNet::class.java)

        fun load(file: File, dtype: DType = DType.FLOAT16): SdxlControlNet {
            val ws = when {
                file.extension.equals("safetensors", ignoreCase = true) -> {
                    SafetensorsFile(file).use { st ->
                        WeightStore.loadFromSafetensors(st, file.name, floatTargetDtype = dtype)
                    }
                }
                PyTorchZipFile.isPyTorchZip(file) -> {
                    PyTorchZipFile(file).use { pf ->
                        val map = LinkedHashMap<String, Tensor>(pf.entries.size)
                        for (k in pf.entries.keys) map[k] = pf.loadTensor(k, Device.CPU, dtype)
                        WeightStore(file.name, map, Device.CPU)
                    }
                }
                else -> error("Unsupported ControlNet format '${file.name}' (expected .safetensors or .pth)")
            }
            logger.info("Loaded SDXL ControlNet '{}' ({} tensors, {} MB)", file.name, ws.keys.size, ws.estimatedVramBytes / (1024 * 1024))
            return SdxlControlNet(ws, computeDtype = dtype, name = file.name)
        }
    }
}
