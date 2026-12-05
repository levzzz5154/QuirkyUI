package ai.quirkyui.models.sdxl

import ai.quirkyui.core.Conditioning
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlin.math.ln

/**
 * Pure Kotlin + QuirkyTorch SDXL UNet (`OpenAI UNetModel`) matching ComfyUI `model.diffusion_model.*`.
 *
 * Config:
 * - model_channels = 320, channel_mult = [1, 2, 4] (320, 640, 1280)
 * - transformer_depth = [0, 2, 10], context_dim = 2048, num_head_channels = 64
 * - adm_in_channels = 2816 (1280 pooled + 6 * 256 sinusoidal size/crop embeddings)
 */
class SdxlUnet(
    val weights: WeightStore,
    override val modelSampling: ModelSampling,
    override val computeDtype: DType = DType.FLOAT16,
    override val name: String = "SDXL UNet",
) : DiffusionModel {

    override val latentFormat: LatentFormat = LatentFormat.SDXL
    override val weightStore: WeightStore get() = weights

    override fun prepareForInference(device: Device) {
        VramCoordinator.ensureOnDevice(weights, device)
    }

    override fun withSampling(newSampling: ModelSampling): DiffusionModel =
        SdxlUnet(weights, newSampling, computeDtype, name)

    private fun timestepEmbedding(timesteps: FloatArray, dim: Int, device: Device, dtype: DType): Tensor = tensorScope {
        val half = dim / 2
        val freqs = FloatArray(half) { i ->
            kotlin.math.exp(-ln(10000.0) * i.toDouble() / half.toDouble()).toFloat()
        }
        val tTensor = Tensor.fromFloatArray(timesteps, timesteps.size.toLong(), 1L).to(device)
        val fTensor = Tensor.fromFloatArray(freqs, 1L, half.toLong()).to(device)
        val args = tTensor * fTensor
        Tensor.cat(listOf(args.cos(), args.sin()), dim = -1).to(dtype = dtype)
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
        val sizeEmb = timestepEmbedding(sizeVals, 256, device, computeDtype).reshape(1, 1536)
        val adm = Tensor.cat(listOf(pooledDev, sizeEmb), dim = -1) // [1, 2816]
        if (adm.size(0).toInt() < batchSize) adm.repeat(batchSize.toLong(), 1L) else adm
    }

    private fun resBlock(prefix: String, x: Tensor, emb: Tensor, device: Device): Tensor = tensorScope {
        var h = x.groupNorm(
            32,
            weights.weight("$prefix.in_layers.0.weight", device, computeDtype),
            weights.weight("$prefix.in_layers.0.bias", device, computeDtype),
            1e-5,
        ).silu()
        h = h.conv2d(
            weights.weight("$prefix.in_layers.2.weight", device, computeDtype),
            weights.weight("$prefix.in_layers.2.bias", device, computeDtype),
            padding = 1 to 1,
        )
        val embOut = emb.silu().linear(
            weights.weight("$prefix.emb_layers.1.weight", device, computeDtype),
            weights.weight("$prefix.emb_layers.1.bias", device, computeDtype),
        ).unsqueeze(-1).unsqueeze(-1)
        h = h + embOut
        h = h.groupNorm(
            32,
            weights.weight("$prefix.out_layers.0.weight", device, computeDtype),
            weights.weight("$prefix.out_layers.0.bias", device, computeDtype),
            1e-5,
        ).silu()
        h = h.conv2d(
            weights.weight("$prefix.out_layers.3.weight", device, computeDtype),
            weights.weight("$prefix.out_layers.3.bias", device, computeDtype),
            padding = 1 to 1,
        )
        val skip = if (weights.contains("$prefix.skip_connection.weight")) {
            x.conv2d(
                weights.weight("$prefix.skip_connection.weight", device, computeDtype),
                weights.weight("$prefix.skip_connection.bias", device, computeDtype),
            )
        } else x
        skip + h
    }

    private fun crossAttention(prefix: String, x: Tensor, context: Tensor?, numHeads: Long, headDim: Long, device: Device): Tensor = tensorScope {
        val ctx = context ?: x
        val b = x.size(0)
        val seqQ = x.size(1)
        val seqK = ctx.size(1)

        val q = x.linear(weights.weight("$prefix.to_q.weight", device, computeDtype))
            .reshape(b, seqQ, numHeads, headDim).transpose(1, 2)
        val k = ctx.linear(weights.weight("$prefix.to_k.weight", device, computeDtype))
            .reshape(b, seqK, numHeads, headDim).transpose(1, 2)
        val v = ctx.linear(weights.weight("$prefix.to_v.weight", device, computeDtype))
            .reshape(b, seqK, numHeads, headDim).transpose(1, 2)

        var out = Tensor.sdpa(q, k, v)
            .transpose(1, 2).contiguous().reshape(b, seqQ, numHeads * headDim)

        // Inject decoupled IP-Adapter cross-attention when active on attn2
        val ipAdapters = if (context != null) IpAdapterContext.currentAdapters() else null
        if (!ipAdapters.isNullOrEmpty()) {
            val attnIdx = IpAdapterContext.nextAttn2Index()
            for (adapter in ipAdapters) {
                val kv = adapter.kvWeights[attnIdx] ?: continue
                val ipTok = if (adapter.ipTokens.size(0) < b) adapter.ipTokens.repeat(b, 1L, 1L) else adapter.ipTokens
                val seqIp = ipTok.size(1)
                val kIp = ipTok.linear(kv.first.to(device = device, dtype = computeDtype))
                    .reshape(b, seqIp, numHeads, headDim).transpose(1, 2)
                val vIp = ipTok.linear(kv.second.to(device = device, dtype = computeDtype))
                    .reshape(b, seqIp, numHeads, headDim).transpose(1, 2)
                val ipOut = Tensor.sdpa(q, kIp, vIp)
                    .transpose(1, 2).contiguous().reshape(b, seqQ, numHeads * headDim)
                out = out + ipOut * adapter.weight.toDouble()
            }
        }

        out.linear(
            weights.weight("$prefix.to_out.0.weight", device, computeDtype),
            weights.weight("$prefix.to_out.0.bias", device, computeDtype),
        )
    }

    private fun gegluFeedForward(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val proj = x.linear(
            weights.weight("$prefix.net.0.proj.weight", device, computeDtype),
            weights.weight("$prefix.net.0.proj.bias", device, computeDtype),
        )
        val (a, gate) = proj.chunk(2, dim = -1)
        val h = a * gate.gelu(approximate = false)
        h.linear(
            weights.weight("$prefix.net.2.weight", device, computeDtype),
            weights.weight("$prefix.net.2.bias", device, computeDtype),
        )
    }

    private fun spatialTransformer(prefix: String, x: Tensor, context: Tensor, depth: Int, numHeads: Long, headDim: Long, device: Device): Tensor = tensorScope {
        val b = x.size(0)
        val c = x.size(1)
        val h = x.size(2)
        val w = x.size(3)
        var t = x.groupNorm(
            32,
            weights.weight("$prefix.norm.weight", device, computeDtype),
            weights.weight("$prefix.norm.bias", device, computeDtype),
            1e-6,
        )
        t = t.permute(0, 2, 3, 1).contiguous().reshape(b, h * w, c)
        val projInW = weights.weight("$prefix.proj_in.weight", device, computeDtype)
        val projInB = weights.weight("$prefix.proj_in.bias", device, computeDtype)
        t = if (projInW.ndim == 2) {
            t.linear(projInW, projInB)
        } else {
            t.linear(projInW.squeeze(-1).squeeze(-1), projInB)
        }

        for (i in 0 until depth) {
            t = tensorScope {
                val bp = "$prefix.transformer_blocks.$i"
                val n1 = t.layerNorm(
                    weight = weights.weight("$bp.norm1.weight", device, computeDtype),
                    bias = weights.weight("$bp.norm1.bias", device, computeDtype),
                    eps = 1e-5,
                )
                val t1 = t + crossAttention("$bp.attn1", n1, null, numHeads, headDim, device)
                val n2 = t1.layerNorm(
                    weight = weights.weight("$bp.norm2.weight", device, computeDtype),
                    bias = weights.weight("$bp.norm2.bias", device, computeDtype),
                    eps = 1e-5,
                )
                val t2 = t1 + crossAttention("$bp.attn2", n2, context, numHeads, headDim, device)
                val n3 = t2.layerNorm(
                    weight = weights.weight("$bp.norm3.weight", device, computeDtype),
                    bias = weights.weight("$bp.norm3.bias", device, computeDtype),
                    eps = 1e-5,
                )
                t2 + gegluFeedForward("$bp.ff", n3, device)
            }
        }

        val projOutW = weights.weight("$prefix.proj_out.weight", device, computeDtype)
        val projOutB = weights.weight("$prefix.proj_out.bias", device, computeDtype)
        t = if (projOutW.ndim == 2) {
            t.linear(projOutW, projOutB)
        } else {
            t.linear(projOutW.squeeze(-1).squeeze(-1), projOutB)
        }
        val out = t.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        x + out
    }

    private fun downsample(prefix: String, x: Tensor, device: Device): Tensor =
        x.conv2d(
            weights.weight("$prefix.op.weight", device, computeDtype),
            weights.weight("$prefix.op.bias", device, computeDtype),
            stride = 2 to 2,
            padding = 1 to 1,
        )

    private fun upsample(prefix: String, x: Tensor, device: Device): Tensor = tensorScope {
        val up = x.interpolate2d(x.size(2) * 2, x.size(3) * 2, mode = "nearest")
        up.conv2d(
            weights.weight("$prefix.conv.weight", device, computeDtype),
            weights.weight("$prefix.conv.bias", device, computeDtype),
            padding = 1 to 1,
        )
    }

    override fun forward(x: Tensor, sigma: Float, cond: Conditioning, device: Device): Tensor = tensorScope {
        val p = "model.diffusion_model"
        val b = x.size(0).toInt()
        val tVal = modelSampling.timestep(sigma)
        val tEmbIn = timestepEmbedding(FloatArray(b) { tVal }, 320, device, computeDtype)
        var emb = tEmbIn
            .linear(weights.weight("$p.time_embed.0.weight", device, computeDtype), weights.weight("$p.time_embed.0.bias", device, computeDtype))
            .silu()
            .linear(weights.weight("$p.time_embed.2.weight", device, computeDtype), weights.weight("$p.time_embed.2.bias", device, computeDtype))

        val adm = encodeAdm(cond, b, device)
        val admEmb = adm
            .linear(weights.weight("$p.label_emb.0.0.weight", device, computeDtype), weights.weight("$p.label_emb.0.0.bias", device, computeDtype))
            .silu()
            .linear(weights.weight("$p.label_emb.0.2.weight", device, computeDtype), weights.weight("$p.label_emb.0.2.bias", device, computeDtype))
        emb = emb + admEmb

        var context = cond.first().cond.to(device = device, dtype = computeDtype)
        if (context.size(0).toInt() < b) {
            context = context.repeat(b.toLong(), 1L, 1L)
        }

        val hs = ArrayDeque<Tensor>()
        var h = x.to(device = device, dtype = computeDtype)

        // Evaluate any attached ControlNet chain for the current timestep
        val ctrlChain = (cond.first().metadata["control"] as? ControlNetApplication)?.flatten().orEmpty()
        val ctrlSkips = arrayOfNulls<Tensor>(9)
        var ctrlMid: Tensor? = null
        if (ctrlChain.isNotEmpty()) {
            val progress = HookGroup.sigmaToProgress(modelSampling, sigma)
            for (app in ctrlChain) {
                if (progress !in app.startPercent..app.endPercent || app.strength == 0f) continue
                val res = app.controlNet.forward(x, tVal, cond, app.hintImage, app.strength, device)
                for (si in 0 until minOf(9, res.outputSkips.size)) {
                    val cur = ctrlSkips[si]
                    val addT = res.outputSkips[si].also { track(it) }
                    ctrlSkips[si] = if (cur == null) addT else (cur + addT)
                }
                res.middle?.let { m ->
                    val addM = m.also { track(it) }
                    ctrlMid = if (ctrlMid == null) addM else (ctrlMid!! + addM)
                }
            }
        }

        // input_blocks.0: conv_in
        h = h.conv2d(weights.weight("$p.input_blocks.0.0.weight", device, computeDtype), weights.weight("$p.input_blocks.0.0.bias", device, computeDtype), padding = 1 to 1)
        hs.addLast(h)
        // input_blocks.1, 2: ResBlock (320, depth=0)
        h = resBlock("$p.input_blocks.1.0", h, emb, device); hs.addLast(h)
        h = resBlock("$p.input_blocks.2.0", h, emb, device); hs.addLast(h)
        // input_blocks.3: Downsample
        h = downsample("$p.input_blocks.3.0", h, device); hs.addLast(h)
        // input_blocks.4, 5: ResBlock + SpatialTransformer(depth=2, heads=10, dim=64)
        h = resBlock("$p.input_blocks.4.0", h, emb, device)
        h = spatialTransformer("$p.input_blocks.4.1", h, context, depth = 2, numHeads = 10, headDim = 64, device = device); hs.addLast(h)
        h = resBlock("$p.input_blocks.5.0", h, emb, device)
        h = spatialTransformer("$p.input_blocks.5.1", h, context, depth = 2, numHeads = 10, headDim = 64, device = device); hs.addLast(h)
        // input_blocks.6: Downsample
        h = downsample("$p.input_blocks.6.0", h, device); hs.addLast(h)
        // input_blocks.7, 8: ResBlock + SpatialTransformer(depth=10, heads=20, dim=64)
        h = resBlock("$p.input_blocks.7.0", h, emb, device)
        h = spatialTransformer("$p.input_blocks.7.1", h, context, depth = 10, numHeads = 20, headDim = 64, device = device); hs.addLast(h)
        h = resBlock("$p.input_blocks.8.0", h, emb, device)
        h = spatialTransformer("$p.input_blocks.8.1", h, context, depth = 10, numHeads = 20, headDim = 64, device = device); hs.addLast(h)

        // middle_block
        h = resBlock("$p.middle_block.0", h, emb, device)
        h = spatialTransformer("$p.middle_block.1", h, context, depth = 10, numHeads = 20, headDim = 64, device = device)
        h = resBlock("$p.middle_block.2", h, emb, device)
        ctrlMid?.let { m -> h = h + m }

        // output_blocks 0..2 (1280ch, depth=10, heads=20; block 2 has upsample at .2)
        for (i in 0..2) {
            val rawSkip = hs.removeLast()
            val skip = ctrlSkips[8 - i]?.let { rawSkip + it } ?: rawSkip
            val cat = Tensor.cat(listOf(h, skip), dim = 1); release(h); release(rawSkip)
            val r = resBlock("$p.output_blocks.$i.0", cat, emb, device); release(cat)
            h = spatialTransformer("$p.output_blocks.$i.1", r, context, depth = 10, numHeads = 20, headDim = 64, device = device); release(r)
            if (i == 2) {
                val up = upsample("$p.output_blocks.$i.2", h, device); release(h); h = up
            }
        }
        // output_blocks 3..5 (640ch, depth=2, heads=10; block 5 has upsample at .2)
        for (i in 3..5) {
            val rawSkip = hs.removeLast()
            val skip = ctrlSkips[8 - i]?.let { rawSkip + it } ?: rawSkip
            val cat = Tensor.cat(listOf(h, skip), dim = 1); release(h); release(rawSkip)
            val r = resBlock("$p.output_blocks.$i.0", cat, emb, device); release(cat)
            h = spatialTransformer("$p.output_blocks.$i.1", r, context, depth = 2, numHeads = 10, headDim = 64, device = device); release(r)
            if (i == 5) {
                val up = upsample("$p.output_blocks.$i.2", h, device); release(h); h = up
            }
        }
        // output_blocks 6..8 (320ch, depth=0)
        for (i in 6..8) {
            val rawSkip = hs.removeLast()
            val skip = ctrlSkips[8 - i]?.let { rawSkip + it } ?: rawSkip
            val cat = Tensor.cat(listOf(h, skip), dim = 1); release(h); release(rawSkip)
            h = resBlock("$p.output_blocks.$i.0", cat, emb, device); release(cat)
        }

        // out
        h = h.groupNorm(
            32,
            weights.weight("$p.out.0.weight", device, computeDtype),
            weights.weight("$p.out.0.bias", device, computeDtype),
            1e-5,
        ).silu()
        h.conv2d(
            weights.weight("$p.out.2.weight", device, computeDtype),
            weights.weight("$p.out.2.bias", device, computeDtype),
            padding = 1 to 1,
        )
    }
}
