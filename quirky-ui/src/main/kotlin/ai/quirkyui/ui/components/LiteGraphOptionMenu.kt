package ai.quirkyui.ui.components

import ai.quirkyui.ui.theme.LiteGraphTheme
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.key.*
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.onPointerEvent
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Popup
import androidx.compose.ui.window.PopupProperties

/**
 * Compact, LiteGraph-style searchable & scrollable dropdown/context menu.
 * Replaces Material3's oversized 48dp DropdownMenuItem with cozy padding,
 * a live filter input, keyboard navigation, and a visible desktop scrollbar.
 */
@OptIn(ExperimentalComposeUiApi::class)
@Composable
fun LiteGraphOptionMenu(
    expanded: Boolean,
    options: List<String>,
    selectedOption: String? = null,
    onSelect: (String) -> Unit,
    onDismiss: () -> Unit,
    offset: IntOffset = IntOffset(0, 26),
    alignment: Alignment = Alignment.TopStart,
    anchorWidth: Dp? = null,
    placeholder: String = "Search...",
) {
    if (!expanded) return

    Popup(
        alignment = alignment,
        offset = offset,
        onDismissRequest = onDismiss,
        properties = PopupProperties(focusable = true),
    ) {
        LiteGraphOptionMenuContent(
            options = options,
            selectedOption = selectedOption,
            onSelect = onSelect,
            onDismiss = onDismiss,
            anchorWidth = anchorWidth,
            placeholder = placeholder,
        )
    }
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
internal fun LiteGraphOptionMenuContent(
    options: List<String>,
    selectedOption: String? = null,
    onSelect: (String) -> Unit,
    onDismiss: () -> Unit,
    anchorWidth: Dp? = null,
    placeholder: String = "Search...",
    modifier: Modifier = Modifier,
) {
    var query by remember { mutableStateOf("") }
    val searchFocus = remember { FocusRequester() }
    val scrollState = rememberScrollState()

    val filtered = remember(query, options) {
        val q = query.trim()
        if (q.isEmpty()) options else options.filter { it.contains(q, ignoreCase = true) }
    }

    val menuWidth = remember(options, anchorWidth) {
        val maxChars = options.maxOfOrNull { it.length } ?: 12
        val natural = (maxChars * 7.2f + 42f).coerceIn(156f, 400f).dp
        if (anchorWidth != null) maxOf(anchorWidth, natural).coerceAtMost(420.dp) else natural
    }

    LaunchedEffect(Unit) {
        runCatching { searchFocus.requestFocus() }
    }

    Column(
        modifier = modifier
            .width(menuWidth)
            .shadow(10.dp, RoundedCornerShape(5.dp))
            .clip(RoundedCornerShape(5.dp))
            .background(Color(0xFF1D1E21))
            .border(1.dp, LiteGraphTheme.PanelBorder, RoundedCornerShape(5.dp))
            .padding(vertical = 3.dp)
            .onPreviewKeyEvent { ev ->
                if (ev.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                when (ev.key) {
                    Key.Escape -> {
                        onDismiss()
                        true
                    }
                    Key.Enter -> {
                        val first = filtered.firstOrNull()
                        if (first != null) {
                            onSelect(first)
                            onDismiss()
                        }
                        true
                    }
                    else -> false
                }
            }
    ) {
            // Compact search input
            Box(
                contentAlignment = Alignment.CenterStart,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 4.dp, vertical = 2.dp)
                    .height(22.dp)
                    .clip(RoundedCornerShape(3.dp))
                    .background(LiteGraphTheme.WidgetBg)
                    .border(1.dp, LiteGraphTheme.WidgetBorder, RoundedCornerShape(3.dp))
                    .padding(horizontal = 6.dp),
            ) {
                if (query.isEmpty()) {
                    Text(
                        text = placeholder,
                        color = LiteGraphTheme.TextSecondary.copy(alpha = 0.7f),
                        fontSize = 11.sp,
                        lineHeight = 13.sp,
                        maxLines = 1,
                    )
                }
                BasicTextField(
                    value = query,
                    onValueChange = { query = it },
                    singleLine = true,
                    textStyle = TextStyle(
                        color = LiteGraphTheme.TextPrimary,
                        fontSize = 11.sp,
                        lineHeight = 13.sp,
                    ),
                    cursorBrush = SolidColor(LiteGraphTheme.AccentBlue),
                    modifier = Modifier.fillMaxWidth().focusRequester(searchFocus),
                )
            }

            HorizontalDivider(
                color = LiteGraphTheme.PanelBorder,
                thickness = 1.dp,
                modifier = Modifier.padding(vertical = 2.dp),
            )

            // Scrollable options list + desktop VerticalScrollbar (only fixed height when list overflows)
            if (filtered.isEmpty()) {
                Text(
                    text = "No matches",
                    color = LiteGraphTheme.TextSecondary,
                    fontSize = 11.sp,
                    lineHeight = 13.sp,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                )
            } else {
                val needsScroll = filtered.size > 12
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .then(if (needsScroll) Modifier.height(248.dp) else Modifier.wrapContentHeight())
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .verticalScroll(scrollState)
                            .padding(end = if (needsScroll) 8.dp else 0.dp)
                    ) {
                        for (opt in filtered) {
                            var hovered by remember(opt) { mutableStateOf(false) }
                            val isSelected = opt == selectedOption
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(
                                        when {
                                            hovered -> LiteGraphTheme.AccentBlue.copy(alpha = 0.28f)
                                            isSelected -> Color(0xFF2B3240)
                                            else -> Color.Transparent
                                        }
                                    )
                                    .onPointerEvent(PointerEventType.Enter) { hovered = true }
                                    .onPointerEvent(PointerEventType.Exit) { hovered = false }
                                    .clickable {
                                        onSelect(opt)
                                        onDismiss()
                                    }
                                    .padding(horizontal = 8.dp, vertical = 3.dp),
                            ) {
                                Text(
                                    text = opt,
                                    color = if (isSelected) LiteGraphTheme.AccentBlue else LiteGraphTheme.TextPrimary,
                                    fontSize = 11.5.sp,
                                    lineHeight = 14.sp,
                                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f, fill = false),
                                )
                                if (isSelected) {
                                    Spacer(Modifier.width(8.dp))
                                    Text(
                                        text = "✓",
                                        color = LiteGraphTheme.AccentBlue,
                                        fontSize = 10.sp,
                                        lineHeight = 12.sp,
                                    )
                                }
                            }
                        }
                    }

                    if (needsScroll) {
                        VerticalScrollbar(
                            adapter = rememberScrollbarAdapter(scrollState),
                            style = defaultScrollbarStyle().copy(
                                minimalHeight = 20.dp,
                                thickness = 6.dp,
                                unhoverColor = Color(0x66888C96),
                                hoverColor = Color(0xBBADB3C0),
                                shape = RoundedCornerShape(3.dp),
                            ),
                            modifier = Modifier
                                .align(Alignment.CenterEnd)
                                .fillMaxHeight()
                                .padding(end = 1.dp, top = 1.dp, bottom = 1.dp),
                        )
                    }
                }
            }
        }
}
