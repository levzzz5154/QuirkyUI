package ai.quirkyui.nodes.builtin

import ai.quirkyui.core.*
import ai.quirkyui.models.acemusic.AceFlashStageSampling
import ai.quirkyui.models.acemusic.AceMusicFlashTextEncoder
import ai.quirkyui.models.samplers.*
import ai.quirkyui.torch.*
import kotlinx.serialization.json.*
import org.slf4j.LoggerFactory
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Built-in ComfyUI-compatible ACE Music v1 Flash & Audio nodes:
 * - `AceMusicFlashGenerateABC`
 * - `TextEncodeAceMusicFlash`
 * - `EmptyAceMusicFlashLatentAudio`
 * - `SampleAceMusicFlash`
 * - `VAEDecodeAudio`
 * - `SaveAudio`, `SaveAudioMP3`, `SaveAudioOpus`, `SaveAudioAdvanced`, `PreviewAudio`
 * - `SeedNode`
 */
object AceMusicAndAudioNodes {
    private val logger = LoggerFactory.getLogger(AceMusicAndAudioNodes::class.java)

    private fun NodeBuilder.addFlashSamplingInputs(stage: String) {
        val d = AceMusicFlashTextEncoder.SAMPLING_DEFAULTS.getValue(stage)
        floatInput("${stage}_temperature", default = d.temperature, min = 0.05, max = 2.0, step = 0.05, required = false)
        inputMeta("${stage}_temperature", advanced = true)
        intInput("${stage}_top_k", default = d.topK.toLong(), min = 1, max = 1000, required = false)
        inputMeta("${stage}_top_k", advanced = true)
        floatInput("${stage}_top_p", default = d.topP, min = 0.01, max = 1.0, step = 0.01, required = false)
        inputMeta("${stage}_top_p", advanced = true)
        floatInput("${stage}_repetition_penalty", default = d.repetitionPenalty, min = 1.0, max = 2.0, step = 0.005, required = false)
        inputMeta("${stage}_repetition_penalty", advanced = true)
        intInput(
            "${stage}_penalty_window",
            default = d.penaltyWindow.toLong(),
            min = 0,
            max = 100,
            required = false,
            tooltip = "Number of recent tokens checked for repetition. Zero disables the penalty.",
        )
        inputMeta("${stage}_penalty_window", advanced = true)
    }

    private fun NodeBuilder.addFlashPlanModeInput() {
        val planDef = AceMusicFlashTextEncoder.SAMPLING_DEFAULTS.getValue("plan")
        dynamicComboInput("plan_mode", default = "generate", required = false, tooltip = "Generate a YAML plan or supply one.") {
            option("generate") {
                floatInput("plan_temperature", default = planDef.temperature, min = 0.05, max = 2.0, step = 0.05, required = false)
                inputMeta("plan_temperature", advanced = true)
                intInput("plan_top_k", default = planDef.topK.toLong(), min = 1, max = 1000, required = false)
                inputMeta("plan_top_k", advanced = true)
                floatInput("plan_top_p", default = planDef.topP, min = 0.01, max = 1.0, step = 0.01, required = false)
                inputMeta("plan_top_p", advanced = true)
                floatInput("plan_repetition_penalty", default = planDef.repetitionPenalty, min = 1.0, max = 2.0, step = 0.005, required = false)
                inputMeta("plan_repetition_penalty", advanced = true)
                intInput("plan_penalty_window", default = planDef.penaltyWindow.toLong(), min = 0, max = 100, required = false)
                inputMeta("plan_penalty_window", advanced = true)
            }
            option("use supplied plan") {
                stringInput(
                    "plan",
                    default = "",
                    multiline = true,
                    required = false,
                    tooltip = "Write a plan, connect the plan output of Generate ABC, or leave it empty.",
                )
            }
        }
    }

    private fun resolvePlanText(inp: NodeInputs): String {
        val mode = when (val raw = inp["plan_mode"]) {
            is Map<*, *> -> raw["plan_mode"]?.toString() ?: "generate"
            is String -> raw
            else -> "generate"
        }
        if (mode == "generate") return ""
        val fromMap = (inp["plan_mode"] as? Map<*, *>)?.get("plan")?.toString()
        return fromMap
            ?: inp.string("plan", "").ifBlank { inp.string("plan_mode.plan", "") }
    }

    private fun resolveStageSampling(inp: NodeInputs, vararg stages: String): Map<String, AceFlashStageSampling> {
        val map = LinkedHashMap<String, AceFlashStageSampling>()
        val planSub = inp["plan_mode"] as? Map<*, *>
        fun numOr(stage: String, field: String, default: Double): Double {
            val k = "${stage}_$field"
            val v = inp[k] ?: inp["plan_mode.$k"] ?: planSub?.get(k)
            return when (v) {
                is Number -> v.toDouble()
                is String -> v.toDoubleOrNull() ?: default
                else -> default
            }
        }
        for (stage in stages) {
            val d = AceMusicFlashTextEncoder.SAMPLING_DEFAULTS.getValue(stage)
            map[stage] = AceFlashStageSampling(
                topK = numOr(stage, "top_k", d.topK.toDouble()).toInt().coerceAtLeast(1),
                topP = numOr(stage, "top_p", d.topP).coerceIn(0.01, 1.0),
                temperature = numOr(stage, "temperature", d.temperature).coerceAtLeast(0.0),
                penaltyWindow = numOr(stage, "penalty_window", d.penaltyWindow.toDouble()).toInt().coerceAtLeast(0),
                repetitionPenalty = numOr(stage, "repetition_penalty", d.repetitionPenalty).coerceAtLeast(1.0),
            )
        }
        return map
    }

    fun all(): List<NodeDefinition> = listOf(
        // ==================== PRIMITIVES ====================
        quirkyNode("SeedNode") {
            displayName = "Seed"
            category = "utils/primitive"
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("seed", "INT")
            execute { inp ->
                NodeResult(listOf(inp.long("seed", 0L)))
            }
        },

        // ==================== ACE MUSIC V1 FLASH ====================
        quirkyNode("AceMusicFlashGenerateABC") {
            displayName = "ACE Music Flash Generate ABC"
            category = "model/conditioning/ace"
            description = "Generate an ABC score and a YAML plan. Both can be edited or connected to Generate Music."
            input("clip", "CLIP")
            stringInput("caption", default = "", multiline = true, dynamicPrompts = true)
            stringInput("lyrics", default = "", multiline = true, dynamicPrompts = true)
            floatInput("duration", default = 30.0, min = 0.08, max = 600.0, step = 0.04)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            addFlashPlanModeInput()
            intInput("max_abc_tokens", default = 8192, min = 1, max = 8192, required = false)
            inputMeta("max_abc_tokens", advanced = true)
            addFlashSamplingInputs("abc")
            intInput(
                "loop_depth",
                default = 2,
                min = 1,
                max = 3,
                required = false,
                tooltip = "Number of passes through the language model's shared layers for each generated token.",
            )
            inputMeta("loop_depth", advanced = true)
            output("abc", "STRING")
            output("plan", "STRING")
            execute { inp ->
                val clip = inp.require<TextEncoderModel>("clip") as? AceMusicFlashTextEncoder
                    ?: error("AceMusicFlashGenerateABC requires an ACE Music v1 Flash CLIP/TextEncoder from CheckpointLoaderSimple")
                val caption = inp.string("caption")
                val lyrics = inp.string("lyrics")
                val duration = inp.double("duration", 30.0)
                val seed = inp.long("seed", 0L)
                val maxAbcTokens = inp.int("max_abc_tokens", 8192)
                val loopDepth = inp.int("loop_depth", 2)
                val plan = resolvePlanText(inp)
                val sampling = resolveStageSampling(inp, "abc", "plan")

                val (abcScore, yamlPlan) = clip.generateAbc(
                    caption = caption,
                    lyrics = lyrics,
                    duration = duration,
                    seed = seed,
                    suppliedPlan = plan,
                    maxAbcTokens = maxAbcTokens,
                    sampling = sampling,
                    loopDepth = loopDepth,
                    checkCancelled = { checkCancelled() },
                    onProgress = { step, total -> reportProgress(step, total) },
                )
                NodeResult(listOf(abcScore, yamlPlan))
            }
        },

        quirkyNode("TextEncodeAceMusicFlash") {
            displayName = "ACE Music Flash Generate Music"
            category = "model/conditioning/ace"
            description = "Generate music tokens and conditioning with ACE Music v1 Flash. Connect seconds to Empty ACE Music Flash Latent Audio."
            input("clip", "CLIP")
            stringInput("caption", default = "", multiline = true, dynamicPrompts = true)
            stringInput("lyrics", default = "", multiline = true, dynamicPrompts = true)
            floatInput("duration", default = 30.0, min = 0.08, max = 600.0, step = 0.04, tooltip = "Maximum duration in seconds. The song can finish earlier.")
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            boolInput("use_abc", default = false, required = false, tooltip = "Generate a score here if the ABC input is empty.")
            inputMeta("use_abc", advanced = true)
            addFlashPlanModeInput()
            stringInput(
                "abc",
                default = "",
                multiline = true,
                required = false,
                tooltip = "Connect Generate ABC, paste a score, or leave empty for music without a score.",
            )
            addFlashSamplingInputs("music")
            addFlashSamplingInputs("abc")
            intInput(
                "loop_depth",
                default = 2,
                min = 1,
                max = 3,
                required = false,
                tooltip = "Number of passes through the language model's shared layers for each generated token.",
            )
            inputMeta("loop_depth", advanced = true)
            output("CONDITIONING", "CONDITIONING")
            output("seconds", "FLOAT")
            execute { inp ->
                val clip = inp.require<TextEncoderModel>("clip") as? AceMusicFlashTextEncoder
                    ?: error("TextEncodeAceMusicFlash requires an ACE Music v1 Flash CLIP/TextEncoder from CheckpointLoaderSimple")
                val caption = inp.string("caption")
                val lyrics = inp.string("lyrics")
                val duration = inp.double("duration", 30.0)
                val seed = inp.long("seed", 0L)
                val useAbc = inp.bool("use_abc", false)
                val abc = inp.string("abc", "")
                val loopDepth = inp.int("loop_depth", 2)
                val plan = resolvePlanText(inp)
                val sampling = resolveStageSampling(inp, "music", "plan", "abc")

                val (conditioning, seconds) = clip.encodeMusic(
                    caption = caption,
                    lyrics = lyrics,
                    duration = duration,
                    seed = seed,
                    useAbc = useAbc,
                    suppliedPlan = plan,
                    suppliedAbc = abc,
                    sampling = sampling,
                    loopDepth = loopDepth,
                    checkCancelled = { checkCancelled() },
                    onProgress = { step, total -> reportProgress(step, total) },
                )
                NodeResult(listOf(conditioning, seconds))
            }
        },

        quirkyNode("EmptyAceMusicFlashLatentAudio") {
            displayName = "Empty ACE Music Flash Latent Audio"
            category = "model/latent/ace"
            floatInput("seconds", default = 30.0, min = 0.04, max = 600.0, step = 0.04)
            intInput("batch_size", default = 1, min = 1, max = 4096)
            output("LATENT", "LATENT")
            execute { inp ->
                val seconds = inp.double("seconds", 30.0)
                val batch = max(1, inp.int("batch_size", 1))
                val frames = max(1, (seconds * AceMusicFlashTextEncoder.FRAMES_PER_SECOND).roundToInt())
                val latent = untrackedScope {
                    Tensor.zeros(batch.toLong(), 128L, frames.toLong(), dtype = DType.FLOAT32, device = Device.CPU)
                }
                NodeResult(listOf(Latent(latent)))
            }
        },

        quirkyNode("SampleAceMusicFlash") {
            displayName = "ACE Music Flash Sampler"
            category = "sampling/audio"
            input("model", "MODEL")
            input("conditioning", "CONDITIONING")
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            comboInput("sampler", listOf("ab3", "euler"), default = "ab3")
            intInput("steps", default = 15, min = 1, max = 1000)
            output("LATENT", "LATENT")
            execute { inp ->
                val model = inp.require<DiffusionModel>("model")
                val cond = inp.require<Conditioning>("conditioning")
                val seed = inp.long("seed", 0L)
                val sampler = inp.string("sampler", "ab3")
                val steps = inp.int("steps", 15)
                val codes = cond.firstOrNull()?.metadata?.get("audio_codes") as? Tensor
                    ?: error("SampleAceMusicFlash conditioning missing audio_codes")
                val frames = codes.size(-1).coerceAtLeast(1L)
                val empty = untrackedScope { Tensor.zeros(1L, 128L, frames, dtype = DType.FLOAT32, device = Device.CPU) }
                try {
                    val sampled = KSamplerEngine.sample(
                        model = model,
                        latentInput = Latent(empty),
                        positive = cond,
                        negative = emptyList(),
                        seed = seed,
                        steps = steps,
                        cfg = 1.0f,
                        samplerName = sampler,
                        scheduler = "simple",
                        denoise = 1.0f,
                        checkCancelled = { checkCancelled() },
                        onStep = { step, total, _ -> reportProgress(step, total) },
                    )
                    NodeResult(listOf(sampled))
                } finally {
                    empty.close()
                }
            }
        },

        // ==================== AUDIO VAE & SAVE / PREVIEW NODES ====================
        quirkyNode("VAEDecodeAudio") {
            displayName = "VAE Decode Audio"
            category = "model/latent"
            input("samples", "LATENT")
            input("vae", "VAE")
            output("AUDIO", "AUDIO")
            execute { inp ->
                val samples = inp.require<Latent>("samples")
                val vae = inp.require<VaeModel>("vae")
                val rawAudio = vae.decodeAudio(samples.samples)
                // Match ComfyUI `vae_decode_audio` safety normalization: std = std(dim=[1,2])*5; clamp_min(1.0); audio /= std
                val normalized = untrackedScope {
                    tensorScope {
                        val wf = rawAudio.waveform.float32().cpu().contiguous()
                        val b = wf.size(0).toInt()
                        val c = wf.size(1).toInt()
                        val t = wf.size(2).toInt()
                        val flat = wf.toFloatArray()
                        val stride = c * t
                        for (bi in 0 until b) {
                            val off = bi * stride
                            var sum = 0.0
                            for (k in 0 until stride) sum += flat[off + k]
                            val mean = sum / stride.coerceAtLeast(1)
                            var sq = 0.0
                            for (k in 0 until stride) {
                                val d = flat[off + k] - mean
                                sq += d * d
                            }
                            val std = sqrt(sq / (stride - 1).coerceAtLeast(1)) * 5.0
                            if (std > 1.0) {
                                val inv = (1.0 / std).toFloat()
                                for (k in 0 until stride) flat[off + k] *= inv
                            }
                        }
                        Tensor.fromFloatArray(flat, b.toLong(), c.toLong(), t.toLong())
                    }
                }
                rawAudio.waveform.close()
                NodeResult(listOf(AudioData(waveform = normalized, sampleRate = rawAudio.sampleRate)))
            }
        },

        quirkyNode("SaveAudio") {
            displayName = "Save Audio (FLAC)"
            category = "audio"
            isOutputNode = true
            input("audio", "AUDIO")
            stringInput("filename_prefix", default = "audio/QuirkyUI")
            output("audio", "AUDIO")
            execute { inp ->
                val audio = inp.require<AudioData>("audio")
                val prefix = inp.string("filename_prefix", "audio/QuirkyUI").ifBlank { "audio/QuirkyUI" }
                val ui = saveAudioBatch(audio, FolderPaths.outputDir, prefix, format = "flac", quality = null, type = "output")
                NodeResult(listOf(audio), ui = ui)
            }
        },

        quirkyNode("SaveAudioMP3") {
            displayName = "Save Audio (MP3)"
            category = "audio"
            isOutputNode = true
            input("audio", "AUDIO")
            stringInput("filename_prefix", default = "audio/QuirkyUI")
            comboInput("quality", listOf("V0", "128k", "320k"), default = "V0")
            output("audio", "AUDIO")
            execute { inp ->
                val audio = inp.require<AudioData>("audio")
                val prefix = inp.string("filename_prefix", "audio/QuirkyUI").ifBlank { "audio/QuirkyUI" }
                val quality = inp.string("quality", "V0")
                val ui = saveAudioBatch(audio, FolderPaths.outputDir, prefix, format = "mp3", quality = quality, type = "output")
                NodeResult(listOf(audio), ui = ui)
            }
        },

        quirkyNode("SaveAudioOpus") {
            displayName = "Save Audio (Opus)"
            category = "audio"
            isOutputNode = true
            input("audio", "AUDIO")
            stringInput("filename_prefix", default = "audio/QuirkyUI")
            comboInput("quality", listOf("64k", "96k", "128k", "192k", "320k"), default = "128k")
            output("audio", "AUDIO")
            execute { inp ->
                val audio = inp.require<AudioData>("audio")
                val prefix = inp.string("filename_prefix", "audio/QuirkyUI").ifBlank { "audio/QuirkyUI" }
                val quality = inp.string("quality", "128k")
                val ui = saveAudioBatch(audio, FolderPaths.outputDir, prefix, format = "opus", quality = quality, type = "output")
                NodeResult(listOf(audio), ui = ui)
            }
        },

        quirkyNode("SaveAudioAdvanced") {
            displayName = "Save Audio (Advanced)"
            category = "audio"
            isOutputNode = true
            input("audio", "AUDIO")
            stringInput("filename_prefix", default = "audio/ace_music_flash")
            dynamicComboInput("format", default = "mp3") {
                option("flac") {}
                option("mp3") {
                    comboInput("quality", listOf("V0", "128k", "320k"), default = "V0")
                }
                option("opus") {
                    comboInput("quality", listOf("64k", "96k", "128k", "192k", "320k"), default = "128k")
                }
                option("wav") {}
            }
            output("audio", "AUDIO")
            execute { inp ->
                val audio = inp.require<AudioData>("audio")
                val prefix = inp.string("filename_prefix", "audio/ace_music_flash").ifBlank { "audio/ace_music_flash" }
                val rawFmt = inp["format"]
                val fmt = when (rawFmt) {
                    is Map<*, *> -> rawFmt["format"]?.toString() ?: "mp3"
                    is String -> rawFmt
                    else -> "mp3"
                }.lowercase()
                val quality = (rawFmt as? Map<*, *>)?.get("quality")?.toString()
                    ?: inp.string("quality", "").ifBlank { inp.string("format.quality", "") }.ifBlank { null }
                val ui = saveAudioBatch(audio, FolderPaths.outputDir, prefix, format = fmt, quality = quality, type = "output")
                NodeResult(listOf(audio), ui = ui)
            }
        },

        quirkyNode("PreviewAudio") {
            displayName = "Preview Audio"
            category = "audio"
            isOutputNode = true
            input("audio", "AUDIO")
            output("audio", "AUDIO")
            execute { inp ->
                val audio = inp.require<AudioData>("audio")
                val ui = saveAudioBatch(audio, FolderPaths.tempDir, "QuirkyUI_audio_temp", format = "wav", quality = null, type = "temp")
                NodeResult(listOf(audio), ui = ui)
            }
        },
    )

    // ---- Audio File Writer (pure Java WAV + optional ffmpeg FLAC/MP3/Opus) ----

    internal fun saveAudioBatch(
        audio: AudioData,
        rootDir: File,
        filenamePrefix: String,
        format: String,
        quality: String?,
        type: String,
    ): JsonObject {
        val normPrefix = filenamePrefix.replace('\\', '/').trim('/')
        val slashIdx = normPrefix.lastIndexOf('/')
        val subfolder = if (slashIdx > 0) normPrefix.substring(0, slashIdx) else ""
        val basePrefix = if (slashIdx >= 0) normPrefix.substring(slashIdx + 1).ifBlank { "QuirkyUI" } else normPrefix.ifBlank { "QuirkyUI" }
        val targetDir = if (subfolder.isNotEmpty()) File(rootDir, subfolder) else rootDir
        targetDir.mkdirs()

        val wf = tensorScope { audio.waveform.float32().cpu().contiguous() }
        val data = try { wf.toFloatArray() } finally { wf.close() }
        val b = audio.batchSize
        val c = audio.channels
        val n = audio.numSamples
        val sr = audio.sampleRate
        val batchStride = c * n

        val savedUi = buildJsonArray {
            for (bi in 0 until b) {
                val ext = when (format.lowercase()) {
                    "mp3", "flac", "opus", "wav" -> format.lowercase()
                    else -> "wav"
                }
                val destFile = nextAudioFile(targetDir, basePrefix, ext)
                val actualFile = writeSingleAudio(
                    data = data,
                    batchOffset = bi * batchStride,
                    channels = c,
                    numSamples = n,
                    sampleRate = sr,
                    destFile = destFile,
                    format = ext,
                    quality = quality,
                )
                logger.info("Saved audio ({} Hz, {}ch, {}s) -> {}", sr, c, String.format("%.2f", n.toDouble() / sr), actualFile.absolutePath)
                add(buildJsonObject {
                    put("filename", actualFile.name)
                    put("subfolder", subfolder)
                    put("type", type)
                })
            }
        }
        return buildJsonObject { put("audio", savedUi) }
    }

    private fun nextAudioFile(dir: File, prefix: String, ext: String): File {
        var idx = 1
        while (true) {
            val f = File(dir, "${prefix}_%05d_.${ext}".format(idx))
            if (!f.exists()) return f
            idx++
        }
    }

    private fun writeSingleAudio(
        data: FloatArray,
        batchOffset: Int,
        channels: Int,
        numSamples: Int,
        sampleRate: Int,
        destFile: File,
        format: String,
        quality: String?,
    ): File {
        if (format == "wav") {
            writePcm16Wav(data, batchOffset, channels, numSamples, sampleRate, destFile)
            return destFile
        }
        val tmpWav = File(destFile.parentFile, ".tmp_${destFile.nameWithoutExtension}.wav")
        writePcm16Wav(data, batchOffset, channels, numSamples, sampleRate, tmpWav)
        val encoded = runCatching {
            val cmd = buildList {
                add("ffmpeg")
                add("-y")
                add("-loglevel"); add("error")
                add("-i"); add(tmpWav.absolutePath)
                when (format) {
                    "flac" -> { add("-c:a"); add("flac") }
                    "mp3" -> {
                        add("-c:a"); add("libmp3lame")
                        when (quality?.uppercase()) {
                            "128K" -> { add("-b:a"); add("128k") }
                            "320K" -> { add("-b:a"); add("320k") }
                            else -> { add("-q:a"); add("0") } // V0
                        }
                    }
                    "opus" -> {
                        add("-c:a"); add("libopus")
                        add("-b:a"); add(quality ?: "128k")
                    }
                }
                add(destFile.absolutePath)
            }
            val proc = ProcessBuilder(cmd).redirectErrorStream(true).start()
            val exit = proc.waitFor()
            exit == 0 && destFile.isFile && destFile.length() > 0L
        }.getOrDefault(false)

        if (encoded) {
            tmpWav.delete()
            return destFile
        }
        logger.warn("ffmpeg unavailable or failed for format '{}'; saving uncompressed WAV instead", format)
        val wavFallback = File(destFile.parentFile, "${destFile.nameWithoutExtension}.wav")
        tmpWav.renameTo(wavFallback)
        return wavFallback
    }

    /** Writes standard 16-bit signed little-endian PCM RIFF WAV from planar `[C, T]` float32 in `[-1, 1]`. */
    internal fun writePcm16Wav(
        data: FloatArray,
        batchOffset: Int,
        channels: Int,
        numSamples: Int,
        sampleRate: Int,
        file: File,
    ) {
        val bitsPerSample = 16
        val byteRate = sampleRate * channels * (bitsPerSample / 8)
        val blockAlign = channels * (bitsPerSample / 8)
        val dataBytes = numSamples.toLong() * blockAlign.toLong()
        val riffSize = (36L + dataBytes).coerceAtMost(0xFFFFFFFFL).toInt()

        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(riffSize)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16) // PCM chunk size
            putShort(1) // PCM format
            putShort(channels.toShort())
            putInt(sampleRate)
            putInt(byteRate)
            putShort(blockAlign.toShort())
            putShort(bitsPerSample.toShort())
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataBytes.coerceAtMost(0xFFFFFFFFL).toInt())
        }

        BufferedOutputStream(FileOutputStream(file), 65536).use { out ->
            out.write(header.array())
            val frameBuf = ByteArray(4096 * blockAlign)
            var t = 0
            while (t < numSamples) {
                val chunk = minOf(4096, numSamples - t)
                var bp = 0
                for (i in 0 until chunk) {
                    val sampleIdx = t + i
                    for (ch in 0 until channels) {
                        val v = data[batchOffset + ch * numSamples + sampleIdx].coerceIn(-1f, 1f)
                        val pcm = (v * 32767f).roundToInt().coerceIn(-32768, 32767)
                        frameBuf[bp++] = (pcm and 0xFF).toByte()
                        frameBuf[bp++] = ((pcm shr 8) and 0xFF).toByte()
                    }
                }
                out.write(frameBuf, 0, bp)
                t += chunk
            }
        }
    }
}
