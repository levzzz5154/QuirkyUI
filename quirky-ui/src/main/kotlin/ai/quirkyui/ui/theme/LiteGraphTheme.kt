package ai.quirkyui.ui.theme

import androidx.compose.foundation.ScrollbarStyle
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

/**
 * Authentic ComfyUI Nodes 1.0 (LiteGraph.js) color tokens & slot type palette.
 */
object LiteGraphTheme {
    val CanvasBg = Color(0xFF1A1A1A)
    val GridMinor = Color(0xFF242424)
    val GridMajor = Color(0xFF2F2F2F)

    val NodeBg = Color(0xFF353535)
    val NodeHeaderBg = Color(0xFF222222)
    val NodeBorder = Color(0xFF181818)
    val NodeSelectedBorder = Color(0xFFE0E0E0)
    val NodeExecutingBorder = Color(0xFF4CFF50)
    val NodeErrorBorder = Color(0xFFFF4C4C)
    val NodeBypassTint = Color(0xFF5D3A8E)
    val NodeMuteAlpha = 0.45f

    val WidgetBg = Color(0xFF222222)
    val WidgetBorder = Color(0xFF484848)
    val TextPrimary = Color(0xFFE5E5E5)
    val TextSecondary = Color(0xFF9E9E9E)
    val PanelBg = Color(0xEE1F1F1F)
    val PanelBorder = Color(0xFF3A3A3A)
    val AccentBlue = Color(0xFF3B82F6)
    val AccentGreen = Color(0xFF22C55E)
    val AccentRed = Color(0xFFEF4444)

    val ScrollbarStyleDark = ScrollbarStyle(
        minimalHeight = 24.dp,
        thickness = 6.dp,
        shape = RoundedCornerShape(3.dp),
        hoverDurationMillis = 200,
        unhoverColor = Color(0x8594A3B8),
        hoverColor = Color(0xD8CBD5E1),
    )

    fun slotColor(type: String): Color = when (type.uppercase()) {
        "MODEL" -> Color(0xFFB39DDB)
        "CLIP" -> Color(0xFFFFD500)
        "VAE" -> Color(0xFFFF6E6E)
        "CONDITIONING" -> Color(0xFFFFA931)
        "LATENT" -> Color(0xFFFF9CF9)
        "IMAGE" -> Color(0xFF64B5F6)
        "AUDIO" -> Color(0xFF4ECDC4)
        "MASK" -> Color(0xFF81C784)
        "INT" -> Color(0xFF29B6F6)
        "FLOAT" -> Color(0xFF4DD0E1)
        "STRING" -> Color(0xFFD7CCC8)
        "BOOLEAN" -> Color(0xFFAED581)
        "CONTROL_NET" -> Color(0xFF6EE7B7)
        "BBOX" -> Color(0xFFFF8A65)
        "ARRAY" -> Color(0xFFCE93D8)
        "NOISE" -> Color(0xFFB0BEC5)
        "GUIDER" -> Color(0xFFFFB74D)
        "SAMPLER" -> Color(0xFFECB4B4)
        "SIGMAS" -> Color(0xFFCDFFCD)
        else -> Color(0xFFAAAAAA)
    }

    fun parseHexColor(hex: String?, fallback: Color): Color {
        if (hex.isNullOrBlank()) return fallback
        val clean = hex.trim().removePrefix("#")
        return try {
            when (clean.length) {
                6 -> Color(0xFF000000L or clean.toLong(16))
                8 -> Color(clean.toLong(16))
                else -> fallback
            }
        } catch (_: Throwable) {
            fallback
        }
    }
}
