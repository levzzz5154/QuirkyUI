package ai.quirkyui.models.acemusic

import ai.quirkyui.models.samplers.WeightStore
import ai.quirkyui.models.sdxl.LoadedCheckpoint
import ai.quirkyui.torch.Device
import ai.quirkyui.torch.SafetensorEntry
import ai.quirkyui.torch.SafetensorsFile
import org.slf4j.LoggerFactory
import java.io.File

/**
 * Loader & auto-detector for single-file `Comfy-Org/ACE-Music-V1-Flash` checkpoints
 * (`ace_music_v1_flash_int8_convrot.safetensors`).
 */
object AceMusicFlashLoader {
    private val logger = LoggerFactory.getLogger(AceMusicFlashLoader::class.java)

    fun isAceMusicFlashCheckpoint(entries: Map<String, SafetensorEntry>): Boolean =
        "model.diffusion_model.embeddings.hk_music_token_pair_proj.weight" in entries &&
            "model.diffusion_model.layers.23.refiner_key" in entries

    fun loadCheckpoint(file: File, st: SafetensorsFile): LoadedCheckpoint {
        logger.info("Loading ACE Music v1 Flash checkpoint: {}", file.name)

        // Extract embedded HuggingFace tokenizer JSON buffers
        val lmTokBytes = st.loadTensor("text_encoders.ace_lm_tokenizer_json", device = Device.CPU, autoTrack = false)
            .use { it.toByteArray() }
        val ditTokBytes = st.loadTensor("text_encoders.ace_dit_tokenizer_json", device = Device.CPU, autoTrack = false)
            .use { it.toByteArray() }
        val lmTokenizer = HfBpeTokenizer.fromJsonBytes(lmTokBytes)
        val ditTokenizer = HfBpeTokenizer.fromJsonBytes(ditTokBytes)

        // Load independent mmap-backed WeightStores so VramCoordinator can seamlessly swap LM / Encoders / DiT / VAE
        val ditStore = WeightStore.loadFromSafetensors(
            st,
            "${file.name}:DiT",
            keyFilter = { it.startsWith("model.diffusion_model.") },
        )
        val lmStore = WeightStore.loadFromSafetensors(
            st,
            "${file.name}:FlashLM",
            keyFilter = { it.startsWith("text_encoders.lm.") },
        )
        val promptStore = WeightStore.loadFromSafetensors(
            st,
            "${file.name}:PromptEncoder",
            keyFilter = { it.startsWith("text_encoders.prompt_encoder.") },
        )
        val lyricsStore = WeightStore.loadFromSafetensors(
            st,
            "${file.name}:LyricsEncoder",
            keyFilter = { it.startsWith("text_encoders.lyrics_encoder.") },
        )
        val vaeStore = WeightStore.loadFromSafetensors(
            st,
            "${file.name}:AudioVAE",
            keyFilter = { it.startsWith("vae.") },
        )

        val ditModel = AceMusicFlashModel(
            weights = ditStore,
            name = "${file.name} (ACE Music v1 Flash DiT)",
        )
        val textEncoder = AceMusicFlashTextEncoder(
            lmWeights = lmStore,
            promptWeights = promptStore,
            lyricsWeights = lyricsStore,
            lmTokenizer = lmTokenizer,
            ditTokenizer = ditTokenizer,
            name = "${file.name} (ACE Music v1 Flash LM)",
        )
        val vaeDecoder = AceMusicFlashDecoder(
            weights = vaeStore,
            prefix = "vae.",
            name = "${file.name} (ACE Music v1 Flash Audio VAE)",
        )

        logger.info("Loaded ACE Music v1 Flash checkpoint '{}' successfully", file.name)
        return LoadedCheckpoint(model = ditModel, clip = textEncoder, vae = vaeDecoder)
    }
}
