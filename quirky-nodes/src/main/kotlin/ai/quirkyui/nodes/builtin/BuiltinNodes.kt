package ai.quirkyui.nodes.builtin

import ai.quirkyui.core.*
import ai.quirkyui.models.moss.MossLoader
import ai.quirkyui.models.samplers.*
import ai.quirkyui.models.sdxl.LoadedCheckpoint
import ai.quirkyui.models.sdxl.SdxlLoader
import ai.quirkyui.torch.*
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import javax.imageio.ImageIO
import kotlin.math.max

/**
 * Thread-safe LRU cache of loaded model objects so repeated runs or 2-stage pipelines (e.g. Microraptor,
 * SDXL+Refiner) don't re-read gigabytes from disk, while evicting & closing stale models from prior workflows
 * so native RAM/mmap address space stays strictly bounded.
 */
object ModelCache {
    private val logger = LoggerFactory.getLogger(ModelCache::class.java)
    private const val MAX_CHECKPOINTS = 1
    private const val MAX_UNETS = 2
    private const val MAX_CLIPS = 2
    private const val MAX_VAES = 2

    private val lock = Any()
    private val checkpoints = LinkedHashMap<String, LoadedCheckpoint>(4, 0.75f, true)
    private val unets = LinkedHashMap<String, DiffusionModel>(4, 0.75f, true)
    private val clips = LinkedHashMap<String, TextEncoderModel>(4, 0.75f, true)
    private val vaes = LinkedHashMap<String, VaeModel>(4, 0.75f, true)

    private fun closeCheckpoint(cp: LoadedCheckpoint) {
        runCatching { cp.model.releaseWeights() }
        runCatching { cp.clip.releaseWeights() }
        runCatching { cp.vae.releaseWeights() }
    }

    private fun <V> evictIfNeeded(map: LinkedHashMap<String, V>, maxSize: Int, onEvict: (String, V) -> Unit) {
        var evicted = false
        val it = map.entries.iterator()
        while (map.size > maxSize && it.hasNext()) {
            val (k, v) = it.next()
            it.remove()
            onEvict(k, v)
            evicted = true
        }
        if (evicted) {
            TorchRuntime.emptyCache()
            TorchRuntime.trimCpuMemory()
        }
    }

    fun getOrLoadCheckpoint(file: File): LoadedCheckpoint {
        val key = file.canonicalPath
        synchronized(lock) {
            checkpoints[key]?.let { existing ->
                if (!existing.model.isClosed && !existing.clip.isClosed && !existing.vae.isClosed) return existing
                checkpoints.remove(key)
            }
        }
        val loaded = SdxlLoader.loadCheckpoint(file)
        synchronized(lock) {
            checkpoints.put(key, loaded)?.let { if (it !== loaded) closeCheckpoint(it) }
            evictIfNeeded(checkpoints, MAX_CHECKPOINTS) { oldKey, oldCp ->
                logger.info("Evicting cached checkpoint '{}' from ModelCache", File(oldKey).name)
                closeCheckpoint(oldCp)
            }
        }
        return loaded
    }

    fun getOrLoadUnet(file: File, weightDtype: String): DiffusionModel {
        val key = "${file.canonicalPath}:$weightDtype"
        synchronized(lock) {
            unets[key]?.let { existing ->
                if (!existing.isClosed) return existing
                unets.remove(key)
            }
        }
        val loaded = MossLoader.loadDiffusionModelAuto(file, weightDtype)
        synchronized(lock) {
            unets.put(key, loaded)?.let { if (it !== loaded) runCatching { it.releaseWeights() } }
            evictIfNeeded(unets, MAX_UNETS) { _, oldModel ->
                logger.info("Evicting cached diffusion model '{}' from ModelCache", oldModel.name)
                runCatching { oldModel.releaseWeights() }
            }
        }
        return loaded
    }

    fun getOrLoadClip(file: File, clipType: String = "auto"): TextEncoderModel {
        val key = "${file.canonicalPath}:$clipType"
        synchronized(lock) {
            clips[key]?.let { existing ->
                if (!existing.isClosed) return existing
                clips.remove(key)
            }
        }
        val loaded = MossLoader.loadTextEncoderAuto(file, clipType)
        synchronized(lock) {
            clips.put(key, loaded)?.let { if (it !== loaded) runCatching { it.releaseWeights() } }
            evictIfNeeded(clips, MAX_CLIPS) { _, oldClip ->
                logger.info("Evicting cached text encoder '{}' from ModelCache", oldClip.name)
                runCatching { oldClip.releaseWeights() }
            }
        }
        return loaded
    }

    fun getOrLoadVae(file: File): VaeModel {
        val key = file.canonicalPath
        synchronized(lock) {
            vaes[key]?.let { existing ->
                if (!existing.isClosed) return existing
                vaes.remove(key)
            }
        }
        val loaded = MossLoader.loadVaeAuto(file)
        synchronized(lock) {
            vaes.put(key, loaded)?.let { if (it !== loaded) runCatching { it.releaseWeights() } }
            evictIfNeeded(vaes, MAX_VAES) { _, oldVae ->
                logger.info("Evicting cached VAE '{}' from ModelCache", oldVae.name)
                runCatching { oldVae.releaseWeights() }
            }
        }
        return loaded
    }

    fun clearAll() {
        VramCoordinator.offloadAll()
        synchronized(lock) {
            checkpoints.values.forEach(::closeCheckpoint)
            unets.values.forEach { runCatching { it.releaseWeights() } }
            clips.values.forEach { runCatching { it.releaseWeights() } }
            vaes.values.forEach { runCatching { it.releaseWeights() } }
            checkpoints.clear()
            unets.clear()
            clips.clear()
            vaes.clear()
        }
        TorchRuntime.emptyCache()
        TorchRuntime.trimCpuMemory()
    }
}

object BuiltinNodes {
    private val logger = LoggerFactory.getLogger(BuiltinNodes::class.java)

    fun registerAll(registry: NodeRegistry) {
        registry.registerAll(allDefinitions())
        registry.registerAll(ExtraBuiltinNodes.all())
        registry.registerAll(ParityBuiltinNodes.all())
        registry.registerAll(BoundingBoxNodes.all())
        registry.registerAll(AceMusicAndAudioNodes.all())
    }

    fun allDefinitions(): List<NodeDefinition> = listOf(
        // ==================== LOADERS ====================
        quirkyNode("CheckpointLoaderSimple") {
            displayName = "Load Checkpoint"
            category = "loaders"
            comboInput("ckpt_name") { FolderPaths.listFiles("checkpoints").ifEmpty { listOf("none") } }
            output("MODEL", "MODEL")
            output("CLIP", "CLIP")
            output("VAE", "VAE")
            execute { inp ->
                val name = inp.string("ckpt_name")
                val file = FolderPaths.resolveFile("checkpoints", name)
                    ?: error("Checkpoint '$name' not found in checkpoints folders")
                val loaded = ModelCache.getOrLoadCheckpoint(file)
                NodeResult(listOf(loaded.model, loaded.clip, loaded.vae))
            }
        },

        quirkyNode("UNETLoader") {
            displayName = "Load Diffusion Model"
            category = "advanced/loaders"
            comboInput("unet_name") { FolderPaths.listFiles("diffusion_models").ifEmpty { listOf("none") } }
            comboInput("weight_dtype", listOf("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2", "bf16", "fp16"), default = "default")
            output("MODEL", "MODEL")
            execute { inp ->
                val name = inp.string("unet_name")
                val dtype = inp.string("weight_dtype", "default")
                val file = FolderPaths.resolveFile("diffusion_models", name)
                    ?: error("Diffusion model '$name' not found in diffusion_models/unet folders")
                val model = ModelCache.getOrLoadUnet(file, dtype)
                NodeResult(listOf(model))
            }
        },

        quirkyNode("CLIPLoader") {
            displayName = "Load CLIP"
            category = "advanced/loaders"
            comboInput("clip_name") { FolderPaths.listFiles("text_encoders").ifEmpty { listOf("none") } }
            comboInput("type", listOf("anima", "moss_image", "krea2", "flux2", "klein", "qwen_image21", "qwen_image", "stable_diffusion", "sdxl", "lumina2", "wan"), default = "anima")
            comboInput("device", listOf("default", "cpu"), default = "default", required = false)
            output("CLIP", "CLIP")
            execute { inp ->
                val name = inp.string("clip_name")
                val clipType = inp.string("type", "auto")
                val file = FolderPaths.resolveFile("text_encoders", name)
                    ?: error("Text encoder '$name' not found in text_encoders/clip folders")
                val te = ModelCache.getOrLoadClip(file, clipType)
                NodeResult(listOf(te))
            }
        },

        quirkyNode("VAELoader") {
            displayName = "Load VAE"
            category = "loaders"
            comboInput("vae_name") { FolderPaths.listFiles("vae").ifEmpty { listOf("none") } }
            output("VAE", "VAE")
            execute { inp ->
                val name = inp.string("vae_name")
                val file = FolderPaths.resolveFile("vae", name)
                    ?: error("VAE '$name' not found in vae folders")
                val vae = ModelCache.getOrLoadVae(file)
                NodeResult(listOf(vae))
            }
        },

        quirkyNode("LoraLoader") {
            displayName = "Load LoRA"
            category = "loaders"
            input("model", "MODEL")
            input("clip", "CLIP")
            comboInput("lora_name") { FolderPaths.listFiles("loras").ifEmpty { listOf("none") } }
            floatInput("strength_model", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            floatInput("strength_clip", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            output("MODEL", "MODEL")
            output("CLIP", "CLIP")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val clip = inp.optional<TextEncoderModel>("clip")
                val name = inp.string("lora_name")
                val sm = inp.float("strength_model", 1f)
                val sc = inp.float("strength_clip", 1f)
                if (name == "none" || (sm == 0f && sc == 0f)) {
                    NodeResult(listOf(model, clip))
                } else {
                    val file = FolderPaths.resolveFile("loras", name)
                        ?: error("LoRA '$name' not found in loras folders")
                    val (m2, c2) = MossLoader.applyLoraAuto(model, clip, file, sm, sc)
                    NodeResult(listOf(m2, c2))
                }
            }
        },

        quirkyNode("LoraLoaderModelOnly") {
            displayName = "Load LoRA (Model Only)"
            category = "loaders"
            input("model", "MODEL")
            comboInput("lora_name") { FolderPaths.listFiles("loras").ifEmpty { listOf("none") } }
            floatInput("strength_model", default = 1.0, min = -20.0, max = 20.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val name = inp.string("lora_name")
                val sm = inp.float("strength_model", 1f)
                if (name == "none" || sm == 0f) {
                    NodeResult(listOf(model))
                } else {
                    val file = FolderPaths.resolveFile("loras", name)
                        ?: error("LoRA '$name' not found in loras folders")
                    val (m2, _) = MossLoader.applyLoraAuto(model, null, file, sm, 0f)
                    NodeResult(listOf(m2 ?: model))
                }
            }
        },

        // ==================== CONDITIONING ====================
        quirkyNode("CLIPTextEncode") {
            displayName = "CLIP Text Encode (Prompt)"
            category = "conditioning"
            stringInput("text", default = "", multiline = true, dynamicPrompts = true)
            input("clip", "CLIP")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val clip = inp.require<TextEncoderModel>("clip")
                val text = inp.string("text")
                NodeResult(listOf(clip.encode(text)))
            }
        },

        quirkyNode("CLIPTextEncodeSDXL") {
            displayName = "CLIPTextEncodeSDXL"
            category = "advanced/conditioning"
            intInput("width", default = 1024, min = 0, max = 16384)
            intInput("height", default = 1024, min = 0, max = 16384)
            intInput("crop_w", default = 0, min = 0, max = 16384)
            intInput("crop_h", default = 0, min = 0, max = 16384)
            intInput("target_width", default = 1024, min = 0, max = 16384)
            intInput("target_height", default = 1024, min = 0, max = 16384)
            stringInput("text_g", default = "", multiline = true)
            stringInput("text_l", default = "", multiline = true)
            input("clip", "CLIP")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val clip = inp.require<TextEncoderModel>("clip")
                val prompt = inp.string("text_g").ifBlank { inp.string("text_l") }
                val meta = mapOf(
                    "width" to inp.int("width", 1024),
                    "height" to inp.int("height", 1024),
                    "crop_w" to inp.int("crop_w", 0),
                    "crop_h" to inp.int("crop_h", 0),
                    "target_width" to inp.int("target_width", 1024),
                    "target_height" to inp.int("target_height", 1024),
                )
                NodeResult(listOf(clip.encode(prompt, meta)))
            }
        },

        quirkyNode("ConditioningCombine") {
            displayName = "Conditioning (Combine)"
            category = "conditioning"
            input("conditioning_1", "CONDITIONING")
            input("conditioning_2", "CONDITIONING")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val c1 = inp.require<Conditioning>("conditioning_1")
                val c2 = inp.require<Conditioning>("conditioning_2")
                NodeResult(listOf(c1 + c2))
            }
        },

        quirkyNode("ConditioningZeroOut") {
            displayName = "ConditioningZeroOut"
            category = "advanced/conditioning"
            input("conditioning", "CONDITIONING")
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val c = inp.require<Conditioning>("conditioning")
                val zeroed = c.map { entry ->
                    val z = untrackedScope { Tensor.zeros(*entry.cond.shape, dtype = entry.cond.dtype, device = entry.cond.device) }
                    val newMeta = LinkedHashMap<String, Any?>(entry.metadata)
                    (entry.metadata["pooled_output"] as? Tensor)?.let { p ->
                        newMeta["pooled_output"] = untrackedScope { Tensor.zeros(*p.shape, dtype = p.dtype, device = p.device) }
                    }
                    ConditioningEntry(z, newMeta)
                }
                NodeResult(listOf(zeroed))
            }
        },

        // ==================== LATENT ====================
        quirkyNode("EmptyLatentImage") {
            displayName = "Empty Latent Image"
            category = "latent"
            intInput("width", default = 1024, min = 64, max = 8192, step = 8)
            intInput("height", default = 1024, min = 64, max = 8192, step = 8)
            intInput("batch_size", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            execute { inp ->
                val w = max(1, inp.int("width", 1024) / 8)
                val h = max(1, inp.int("height", 1024) / 8)
                val b = max(1, inp.int("batch_size", 1))
                val t = untrackedScope { Tensor.zeros(b.toLong(), 4, h.toLong(), w.toLong(), dtype = DType.FLOAT32, device = Device.CPU) }
                NodeResult(listOf(Latent(t)))
            }
        },

        quirkyNode("EmptySD3LatentImage") {
            displayName = "EmptySD3LatentImage"
            category = "latent/sd3"
            intInput("width", default = 1024, min = 64, max = 8192, step = 16)
            intInput("height", default = 1024, min = 64, max = 8192, step = 16)
            intInput("batch_size", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            execute { inp ->
                val w = max(1, inp.int("width", 1024) / 8)
                val h = max(1, inp.int("height", 1024) / 8)
                val b = max(1, inp.int("batch_size", 1))
                val t = untrackedScope { Tensor.zeros(b.toLong(), 16, h.toLong(), w.toLong(), dtype = DType.FLOAT32, device = Device.CPU) }
                NodeResult(listOf(Latent(t)))
            }
        },

        quirkyNode("EmptyFlux2LatentImage") {
            displayName = "Empty Flux 2 / MOSS Latent"
            category = "latent"
            intInput("width", default = 1024, min = 64, max = 8192, step = 16)
            intInput("height", default = 1024, min = 64, max = 8192, step = 16)
            intInput("batch_size", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            execute { inp ->
                val w = max(1, inp.int("width", 1024) / 16)
                val h = max(1, inp.int("height", 1024) / 16)
                val b = max(1, inp.int("batch_size", 1))
                val t = untrackedScope { Tensor.zeros(b.toLong(), 128, h.toLong(), w.toLong(), dtype = DType.FLOAT32, device = Device.CPU) }
                NodeResult(listOf(Latent(t)))
            }
        },

        quirkyNode("EmptyQwenImage21LatentImage") {
            displayName = "Empty Qwen-Image 2.1 Latent"
            category = "latent"
            intInput("width", default = 1024, min = 64, max = 8192, step = 16)
            intInput("height", default = 1024, min = 64, max = 8192, step = 16)
            intInput("batch_size", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            execute { inp ->
                val w = max(1, inp.int("width", 1024) / 16)
                val h = max(1, inp.int("height", 1024) / 16)
                val b = max(1, inp.int("batch_size", 1))
                val t = untrackedScope { Tensor.zeros(b.toLong(), 64, h.toLong(), w.toLong(), dtype = DType.FLOAT32, device = Device.CPU) }
                NodeResult(listOf(Latent(t)))
            }
        },

        quirkyNode("EmptyPixelSpaceLatentImage") {
            displayName = "Empty Pixel Space Latent (PiD)"
            category = "latent"
            intInput("width", default = 1024, min = 64, max = 8192, step = 16)
            intInput("height", default = 1024, min = 64, max = 8192, step = 16)
            intInput("batch_size", default = 1, min = 1, max = 64)
            output("LATENT", "LATENT")
            execute { inp ->
                val w = max(16, inp.int("width", 1024))
                val h = max(16, inp.int("height", 1024))
                val b = max(1, inp.int("batch_size", 1))
                val t = untrackedScope { Tensor.zeros(b.toLong(), 3, h.toLong(), w.toLong(), dtype = DType.FLOAT32, device = Device.CPU) }
                NodeResult(listOf(Latent(t)))
            }
        },

        quirkyNode("PiDConditioning") {
            displayName = "PiD Conditioning"
            category = "model/conditioning"
            input("positive", "CONDITIONING")
            input("latent", "LATENT")
            comboInput("latent_format", listOf("flux", "sd3", "sdxl", "qwenimage"), default = "flux")
            floatInput("degrade_sigma", default = 0.0, min = 0.0, max = 1.0, step = 0.01)
            output("CONDITIONING", "CONDITIONING")
            execute { inp ->
                val pos = inp.require<Conditioning>("positive")
                val lat = inp.require<Latent>("latent").samples
                val fmtName = inp.string("latent_format", "flux").lowercase()
                val degradeSigma = inp.float("degrade_sigma", 0.0f)
                val fmt = when (fmtName) {
                    "flux" -> if (lat.size(1) == 128L) LatentFormat.Flux2 else LatentFormat.Flux
                    "sd3" -> LatentFormat.SD3
                    "sdxl" -> LatentFormat.SDXL
                    "qwenimage" -> LatentFormat.Wan21
                    else -> error("Unknown PiD latent_format: $fmtName")
                }
                val lqLatent = untrackedScope {
                    val processed = fmt.processIn(lat)
                    if (processed.ndim == 5) processed.select(2, 0).contiguous() else processed
                }
                val updated = pos.map { entry ->
                    entry.copy(metadata = entry.metadata + mapOf("lq_latent" to lqLatent, "degrade_sigma" to degradeSigma))
                }
                NodeResult(listOf(updated))
            }
        },

        quirkyNode("LatentUpscale") {
            displayName = "Upscale Latent"
            category = "latent"
            input("samples", "LATENT")
            comboInput("upscale_method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "nearest-exact")
            intInput("width", default = 1024, min = 64, max = 8192, step = 8)
            intInput("height", default = 1024, min = 64, max = 8192, step = 8)
            comboInput("crop", listOf("disabled", "center"), default = "disabled")
            output("LATENT", "LATENT")
            execute { inp ->
                val lat = inp.require<Latent>("samples")
                val mode = inp.string("upscale_method", "nearest-exact")
                val outW = max(1, inp.int("width", 1024) / 8).toLong()
                val outH = max(1, inp.int("height", 1024) / 8).toLong()
                val scaled = untrackedScope {
                    val s = lat.samples
                    if (s.ndim == 5) {
                        s.select(2, 0).interpolate2d(outH, outW, mode = mode).unsqueeze(2)
                    } else {
                        s.interpolate2d(outH, outW, mode = mode)
                    }
                }
                NodeResult(listOf(Latent(scaled)))
            }
        },

        // ==================== SAMPLING & MODEL PATCHES ====================
        quirkyNode("ModelSamplingDiscrete") {
            displayName = "ModelSamplingDiscrete"
            category = "advanced/model"
            input("model", "MODEL")
            comboInput("sampling", listOf("eps", "v_prediction"), default = "v_prediction")
            boolInput("zsnr", default = false)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val pred = if (inp.string("sampling") == "v_prediction") PredictionType.V_PREDICTION else PredictionType.EPS
                val zsnr = inp.bool("zsnr", false)
                NodeResult(listOf(model.withSampling(ModelSamplingDiscrete(pred, zsnr))))
            }
        },

        quirkyNode("ModelSamplingAuraFlow") {
            displayName = "ModelSamplingAuraFlow"
            category = "advanced/model"
            input("model", "MODEL")
            floatInput("shift", default = 3.0, min = 0.0, max = 100.0, step = 0.01)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val shift = inp.float("shift", 3.0f)
                val mult = (model.modelSampling as? ModelSamplingDiscreteFlow)?.multiplier ?: 1.0f
                NodeResult(listOf(model.withSampling(ModelSamplingDiscreteFlow(shift = shift, multiplier = mult))))
            }
        },

        quirkyNode("ModelAttentionBackend") {
            displayName = "Model Attention Backend"
            category = "model/patch"
            input("model", "MODEL")
            val backends = buildList {
                add(AttentionBackend.PYTORCH.comfyName)
                add(AttentionBackend.FLASH_SDP.comfyName)
                add(AttentionBackend.MEM_EFFICIENT_SDP.comfyName)
                add(AttentionBackend.CUDNN_SDP.comfyName)
                add(AttentionBackend.MATH_SDP.comfyName)
                if (TorchRuntime.int8AttentionAvailable) {
                    add(AttentionBackend.COMFY_KITCHEN_INT8.comfyName)
                }
            }
            comboInput("attention", backends, default = AttentionBackend.PYTORCH.comfyName)
            output("MODEL", "MODEL")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val backend = AttentionBackend.fromComfyName(inp.string("attention", AttentionBackend.PYTORCH.comfyName))
                val effective = if (backend == AttentionBackend.COMFY_KITCHEN_INT8 && !TorchRuntime.int8AttentionAvailable) {
                    logger.warn("Attention backend '{}' is unavailable; falling back to PyTorch attention.", backend.comfyName)
                    AttentionBackend.PYTORCH
                } else backend
                NodeResult(listOf(model.withAttentionBackend(effective)))
            }
        },

        quirkyNode("KSampler") {
            displayName = "KSampler"
            category = "sampling"
            input("model", "MODEL")
            intInput("seed", default = 0, min = 0, max = 0xffffffffffffffffUL.toLong().ushr(1), controlAfterGenerate = true)
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("cfg", default = 7.0, min = 0.0, max = 100.0, step = 0.1, round = 0.01)
            comboInput("sampler_name", default = "euler") { SamplerRegistry.allNames() }
            comboInput("scheduler", default = "normal") { SchedulerRegistry.allNames() }
            input("positive", "CONDITIONING")
            input("negative", "CONDITIONING")
            input("latent_image", "LATENT")
            floatInput("denoise", default = 1.0, min = 0.0, max = 1.0, step = 0.01)
            output("LATENT", "LATENT")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val positive = inp.require<Conditioning>("positive")
                val negative = inp.require<Conditioning>("negative")
                val latent = inp.require<Latent>("latent_image")
                val sampled = KSamplerEngine.sample(
                    model = model,
                    latentInput = latent,
                    positive = positive,
                    negative = negative,
                    seed = inp.long("seed", 0L),
                    steps = inp.int("steps", 20),
                    cfg = inp.float("cfg", 7.0f),
                    samplerName = inp.string("sampler_name", "euler"),
                    scheduler = inp.string("scheduler", "normal"),
                    denoise = inp.float("denoise", 1.0f),
                    checkCancelled = { checkCancelled() },
                    onStep = { step, total, preview -> reportProgress(step, total, preview) },
                )
                NodeResult(listOf(sampled))
            }
        },

        // ==================== VAE & IMAGE ====================
        quirkyNode("VAEDecode") {
            displayName = "VAE Decode"
            category = "latent"
            input("samples", "LATENT")
            input("vae", "VAE")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val samples = inp.require<Latent>("samples")
                if (samples.samples.ndim == 4 && samples.samples.size(1) == 3L) {
                    val img = untrackedScope {
                        ((samples.samples.float32().cpu() + 1.0) * 0.5).clamp(0.0, 1.0)
                            .permute(0, 2, 3, 1).contiguous()
                    }
                    NodeResult(listOf(ImageBatch(img)))
                } else {
                    val vae = inp.require<VaeModel>("vae")
                    NodeResult(listOf(vae.decode(samples.samples)))
                }
            }
        },

        quirkyNode("VAEEncode") {
            displayName = "VAE Encode"
            category = "latent"
            input("pixels", "IMAGE")
            input("vae", "VAE")
            output("LATENT", "LATENT")
            execute { inp ->
                val pixels = inp.require<ImageBatch>("pixels")
                val vae = inp.require<VaeModel>("vae")
                NodeResult(listOf(Latent(vae.encode(pixels))))
            }
        },

        quirkyNode("SaveImage") {
            displayName = "Save Image"
            category = "image"
            isOutputNode = true
            input("images", "IMAGE")
            stringInput("filename_prefix", default = "QuirkyUI")
            execute { inp ->
                val images = inp.require<ImageBatch>("images")
                val prefix = inp.string("filename_prefix", "QuirkyUI").ifBlank { "QuirkyUI" }
                val bufferedList = ImageCodec.tensorToBufferedImages(images)
                val savedUi = buildJsonArray {
                    for (img in bufferedList) {
                        val file = nextOutputFile(FolderPaths.outputDir, prefix)
                        val savePrompt = if (QuirkyRuntimeSettings.embedWorkflowMetadata) promptJson else null
                        val saveWorkflow = if (QuirkyRuntimeSettings.embedWorkflowMetadata) workflowJson else null
                        ImageCodec.savePngWithMetadata(img, file, promptJson = savePrompt, workflowJson = saveWorkflow)
                        logger.info("Saved image -> {}", file.absolutePath)
                        add(buildJsonObject {
                            put("filename", file.name)
                            put("subfolder", "")
                            put("type", "output")
                        })
                    }
                }
                NodeResult(ui = buildJsonObject { put("images", savedUi) })
            }
        },

        quirkyNode("PreviewImage") {
            displayName = "Preview Image"
            category = "image"
            isOutputNode = true
            input("images", "IMAGE")
            execute { inp ->
                val images = inp.require<ImageBatch>("images")
                val bufferedList = ImageCodec.tensorToBufferedImages(images)
                val savedUi = buildJsonArray {
                    for (img in bufferedList) {
                        val file = nextOutputFile(FolderPaths.tempDir, "QuirkyUI_temp")
                        val savePrompt = if (QuirkyRuntimeSettings.embedWorkflowMetadata) promptJson else null
                        val saveWorkflow = if (QuirkyRuntimeSettings.embedWorkflowMetadata) workflowJson else null
                        ImageCodec.savePngWithMetadata(img, file, promptJson = savePrompt, workflowJson = saveWorkflow)
                        add(buildJsonObject {
                            put("filename", file.name)
                            put("subfolder", "")
                            put("type", "temp")
                        })
                    }
                }
                NodeResult(ui = buildJsonObject { put("images", savedUi) })
            }
        },

        quirkyNode("LoadImage") {
            displayName = "Load Image"
            category = "image"
            comboInput("image") { FolderPaths.listInputImages().ifEmpty { listOf("none") } }
            output("IMAGE", "IMAGE")
            output("MASK", "MASK")
            isChanged { inp ->
                val name = inp.string("image")
                val file = FolderPaths.resolveAnnotatedImageFile(name)
                    ?: File(FolderPaths.inputDir, name).takeIf { it.isFile }
                    ?: File(name)
                if (file.isFile) "${file.canonicalPath}:${file.lastModified()}:${file.length()}" else "missing:$name"
            }
            execute { inp ->
                val name = inp.string("image")
                val file = FolderPaths.resolveAnnotatedImageFile(name)
                    ?: File(FolderPaths.inputDir, name).takeIf { it.isFile }
                    ?: File(name)
                require(file.isFile) { "Input image not found: $name" }
                val bi = ImageIO.read(file) ?: error("Could not decode image: ${file.absolutePath}")
                val batch = untrackedScope { ImageCodec.bufferedImageToTensor(bi) }
                val mask = untrackedScope { ImageCodec.extractChannelMask(bi, "alpha") }
                NodeResult(listOf(batch, mask))
            }
        },

        quirkyNode("ImageScale") {
            displayName = "Upscale Image"
            category = "image/upscaling"
            input("image", "IMAGE")
            comboInput("upscale_method", listOf("nearest-exact", "bilinear", "area", "bicubic"), default = "bilinear")
            intInput("width", default = 512, min = 1, max = 16384)
            intInput("height", default = 512, min = 1, max = 16384)
            comboInput("crop", listOf("disabled", "center"), default = "disabled")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val mode = inp.string("upscale_method", "bilinear")
                val w = inp.int("width", 512).toLong()
                val h = inp.int("height", 512).toLong()
                val out = untrackedScope {
                    tensorScope {
                        val nchw = img.tensor.permute(0, 3, 1, 2).contiguous()
                        val resized = nchw.interpolate2d(h, w, mode = mode)
                        resized.permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
                    }
                }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("ImageInvert") {
            displayName = "Invert Image"
            category = "image"
            input("image", "IMAGE")
            output("IMAGE", "IMAGE")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val out = untrackedScope { (img.tensor * -1.0 + 1.0).clamp(0.0, 1.0) }
                NodeResult(listOf(ImageBatch(out)))
            }
        },
    )

    private fun nextOutputFile(dir: File, prefix: String): File {
        dir.mkdirs()
        val safePrefix = prefix.replace(Regex("[^a-zA-Z0-9_\\-/]"), "_")
        var counter = 1
        while (true) {
            val name = "${safePrefix}_${counter.toString().padStart(5, '0')}_.png"
            val candidate = File(dir, name)
            if (!candidate.exists()) return candidate
            counter++
        }
    }
}
