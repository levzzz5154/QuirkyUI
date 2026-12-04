package ai.quirkyui.ui.overlays

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.awt.Desktop
import java.awt.Image
import java.awt.Toolkit
import java.awt.datatransfer.DataFlavor
import java.awt.datatransfer.Transferable
import java.awt.datatransfer.UnsupportedFlavorException
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import javax.swing.JFileChooser
import javax.swing.SwingUtilities
import javax.swing.filechooser.FileNameExtensionFilter

private var lastPickedDir: File = File(System.getProperty("user.home"))

internal suspend fun chooseDirectory(
    title: String = "Select Directory",
    initialDir: File? = null,
): File? = withContext(Dispatchers.IO) {
    val startDir = initialDir?.takeIf { it.isDirectory } ?: lastPickedDir
    val os = System.getProperty("os.name").orEmpty().lowercase()
    val picked = if (os.contains("linux")) {
        chooseDirectoryLinuxNative(title, startDir) ?: chooseDirectorySwing(title, startDir)
    } else {
        chooseDirectorySwing(title, startDir)
    }
    if (picked != null && picked.isDirectory) {
        lastPickedDir = picked
    }
    picked
}

internal suspend fun choosePluginFile(
    title: String = "Select QuirkyUI Plugin (.jar or .quirky.kts)",
): File? = withContext(Dispatchers.IO) {
    val os = System.getProperty("os.name").orEmpty().lowercase()
    val picked = if (os.contains("linux")) {
        choosePluginFileLinuxNative(title, lastPickedDir) ?: choosePluginFileSwing(title, lastPickedDir)
    } else {
        choosePluginFileSwing(title, lastPickedDir)
    }
    if (picked != null) {
        picked.parentFile?.takeIf { it.isDirectory }?.let { lastPickedDir = it }
    }
    picked
}

internal suspend fun chooseImageFile(
    title: String = "Choose Image",
): File? = withContext(Dispatchers.IO) {
    val os = System.getProperty("os.name").orEmpty().lowercase()
    val picked = if (os.contains("linux")) {
        chooseImageFileLinuxNative(title, lastPickedDir) ?: chooseImageFileSwing(title, lastPickedDir)
    } else {
        chooseImageFileSwing(title, lastPickedDir)
    }
    if (picked != null) {
        picked.parentFile?.takeIf { it.isDirectory }?.let { lastPickedDir = it }
    }
    picked
}

internal suspend fun chooseSaveImageFile(
    defaultFilename: String = "image.png",
    title: String = "Save Image As",
): File? = withContext(Dispatchers.IO) {
    val cleanName = File(defaultFilename).name.ifBlank { "image.png" }.let {
        if (it.lowercase().endsWith(".png")) it else "$it.png"
    }
    val startFile = File(lastPickedDir, cleanName)
    val os = System.getProperty("os.name").orEmpty().lowercase()
    val picked = if (os.contains("linux")) {
        chooseSaveImageLinuxNative(title, startFile) ?: chooseSaveImageSwing(title, startFile)
    } else {
        chooseSaveImageSwing(title, startFile)
    }
    if (picked != null) {
        picked.parentFile?.takeIf { it.isDirectory }?.let { lastPickedDir = it }
    }
    picked
}

internal fun copyImageToSystemClipboard(image: BufferedImage): Boolean = runCatching {
    val transferable = object : Transferable {
        override fun getTransferDataFlavors(): Array<DataFlavor> = arrayOf(DataFlavor.imageFlavor)
        override fun isDataFlavorSupported(flavor: DataFlavor): Boolean = flavor == DataFlavor.imageFlavor
        override fun getTransferData(flavor: DataFlavor): Any {
            if (flavor == DataFlavor.imageFlavor) return image
            throw UnsupportedFlavorException(flavor)
        }
    }
    Toolkit.getDefaultToolkit().systemClipboard.setContents(transferable, null)
    true
}.getOrDefault(false)

internal fun readImageFromSystemClipboard(): BufferedImage? = runCatching {
    val cb = Toolkit.getDefaultToolkit().systemClipboard
    val contents = cb.getContents(null) ?: return@runCatching null
    if (contents.isDataFlavorSupported(DataFlavor.imageFlavor)) {
        val awtImg = contents.getTransferData(DataFlavor.imageFlavor) as? Image ?: return@runCatching null
        if (awtImg is BufferedImage) return@runCatching awtImg
        val w = awtImg.getWidth(null)
        val h = awtImg.getHeight(null)
        if (w > 0 && h > 0) {
            return@runCatching BufferedImage(w, h, BufferedImage.TYPE_INT_ARGB).apply {
                val g = createGraphics()
                g.drawImage(awtImg, 0, 0, null)
                g.dispose()
            }
        }
    }
    if (contents.isDataFlavorSupported(DataFlavor.javaFileListFlavor)) {
        @Suppress("UNCHECKED_CAST")
        val files = contents.getTransferData(DataFlavor.javaFileListFlavor) as? List<*>
        val first = files?.firstOrNull() as? File
        if (first != null && first.isFile) {
            return@runCatching ImageIO.read(first)
        }
    }
    null
}.getOrNull()

internal fun openInSystemDesktop(target: File) {
    Thread({
        runCatching {
            val os = System.getProperty("os.name").orEmpty().lowercase()
            if (os.contains("linux")) {
                ProcessBuilder("xdg-open", target.absolutePath).start()
            } else if (Desktop.isDesktopSupported()) {
                Desktop.getDesktop().open(target)
            }
        }
    }, "quirky-open-desktop").apply {
        isDaemon = true
        start()
    }
}

private fun linuxDialogToolOrder(): List<String> {
    val desktop = System.getenv("XDG_CURRENT_DESKTOP").orEmpty().lowercase()
    val hasKdialog = File("/usr/bin/kdialog").canExecute()
    val hasZenity = File("/usr/bin/zenity").canExecute()
    return if (desktop.contains("kde") || desktop.contains("plasma")) {
        listOfNotNull(if (hasKdialog) "kdialog" else null, if (hasZenity) "zenity" else null)
    } else {
        listOfNotNull(if (hasZenity) "zenity" else null, if (hasKdialog) "kdialog" else null)
    }
}

private fun chooseDirectoryLinuxNative(title: String, startDir: File): File? {
    for (tool in linuxDialogToolOrder()) {
        val cmd = when (tool) {
            "kdialog" -> listOf("kdialog", "--title", title, "--getexistingdirectory", startDir.absolutePath)
            "zenity" -> listOf("zenity", "--file-selection", "--directory", "--title=$title", "--filename=${startDir.absolutePath}/")
            else -> continue
        }
        val res = runCatching {
            val proc = ProcessBuilder(cmd).redirectErrorStream(false).start()
            val out = proc.inputStream.bufferedReader().readText().trim()
            val code = proc.waitFor()
            if (code == 0 && out.isNotEmpty()) File(out) else null
        }.getOrNull()
        if (res != null) return res
        // If user cancelled native dialog (non-zero exit), don't pop up a second Swing dialog
        return null
    }
    return null
}

private fun choosePluginFileLinuxNative(title: String, startDir: File): File? {
    for (tool in linuxDialogToolOrder()) {
        val cmd = when (tool) {
            "kdialog" -> listOf(
                "kdialog", "--title", title, "--getopenfilename",
                startDir.absolutePath, "*.jar *.quirky.kts|QuirkyUI Plugins (*.jar, *.quirky.kts)",
            )
            "zenity" -> listOf(
                "zenity", "--file-selection", "--title=$title",
                "--filename=${startDir.absolutePath}/",
                "--file-filter=QuirkyUI Plugins (*.jar, *.quirky.kts) | *.jar *.quirky.kts",
            )
            else -> continue
        }
        val res = runCatching {
            val proc = ProcessBuilder(cmd).redirectErrorStream(false).start()
            val out = proc.inputStream.bufferedReader().readText().trim()
            val code = proc.waitFor()
            if (code == 0 && out.isNotEmpty()) File(out) else null
        }.getOrNull()
        if (res != null) return res
        return null
    }
    return null
}

private fun chooseDirectorySwing(title: String, startDir: File): File? {
    var result: File? = null
    runCatching {
        SwingUtilities.invokeAndWait {
            val fc = JFileChooser(startDir).apply {
                dialogTitle = title
                fileSelectionMode = JFileChooser.DIRECTORIES_ONLY
                isAcceptAllFileFilterUsed = false
            }
            if (fc.showOpenDialog(null) == JFileChooser.APPROVE_OPTION) {
                result = fc.selectedFile
            }
        }
    }
    return result
}

private fun choosePluginFileSwing(title: String, startDir: File): File? {
    var result: File? = null
    runCatching {
        SwingUtilities.invokeAndWait {
            val fc = JFileChooser(startDir).apply {
                dialogTitle = title
                fileSelectionMode = JFileChooser.FILES_ONLY
                fileFilter = FileNameExtensionFilter("QuirkyUI Plugins (*.jar, *.quirky.kts)", "jar", "kts")
            }
            if (fc.showOpenDialog(null) == JFileChooser.APPROVE_OPTION) {
                result = fc.selectedFile
            }
        }
    }
    return result
}

private fun chooseImageFileLinuxNative(title: String, startDir: File): File? {
    for (tool in linuxDialogToolOrder()) {
        val cmd = when (tool) {
            "kdialog" -> listOf(
                "kdialog", "--title", title, "--getopenfilename",
                startDir.absolutePath, "*.png *.jpg *.jpeg *.webp *.bmp|Images (*.png, *.jpg, *.webp, *.bmp)",
            )
            "zenity" -> listOf(
                "zenity", "--file-selection", "--title=$title",
                "--filename=${startDir.absolutePath}/",
                "--file-filter=Images | *.png *.jpg *.jpeg *.webp *.bmp",
            )
            else -> continue
        }
        val res = runCatching {
            val proc = ProcessBuilder(cmd).redirectErrorStream(false).start()
            val out = proc.inputStream.bufferedReader().readText().trim()
            val code = proc.waitFor()
            if (code == 0 && out.isNotEmpty()) File(out) else null
        }.getOrNull()
        if (res != null) return res
        return null
    }
    return null
}

private fun chooseSaveImageLinuxNative(title: String, startFile: File): File? {
    for (tool in linuxDialogToolOrder()) {
        val cmd = when (tool) {
            "kdialog" -> listOf("kdialog", "--title", title, "--getsavefilename", startFile.absolutePath, "*.png|PNG Image (*.png)")
            "zenity" -> listOf(
                "zenity", "--file-selection", "--save", "--confirm-overwrite",
                "--title=$title", "--filename=${startFile.absolutePath}",
                "--file-filter=PNG Image (*.png) | *.png",
            )
            else -> continue
        }
        val res = runCatching {
            val proc = ProcessBuilder(cmd).redirectErrorStream(false).start()
            val out = proc.inputStream.bufferedReader().readText().trim()
            val code = proc.waitFor()
            if (code == 0 && out.isNotEmpty()) File(out) else null
        }.getOrNull()
        if (res != null) return res
        return null
    }
    return null
}

private fun chooseImageFileSwing(title: String, startDir: File): File? {
    var result: File? = null
    runCatching {
        SwingUtilities.invokeAndWait {
            val fc = JFileChooser(startDir).apply {
                dialogTitle = title
                fileSelectionMode = JFileChooser.FILES_ONLY
                fileFilter = FileNameExtensionFilter("Images (*.png, *.jpg, *.webp, *.bmp)", "png", "jpg", "jpeg", "webp", "bmp")
            }
            if (fc.showOpenDialog(null) == JFileChooser.APPROVE_OPTION) {
                result = fc.selectedFile
            }
        }
    }
    return result
}

private fun chooseSaveImageSwing(title: String, startFile: File): File? {
    var result: File? = null
    runCatching {
        SwingUtilities.invokeAndWait {
            val fc = JFileChooser(startFile.parentFile).apply {
                dialogTitle = title
                selectedFile = startFile
                fileFilter = FileNameExtensionFilter("PNG Image (*.png)", "png")
            }
            if (fc.showSaveDialog(null) == JFileChooser.APPROVE_OPTION) {
                result = fc.selectedFile
            }
        }
    }
    return result
}
