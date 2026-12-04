package ai.komfyui.app

import ai.komfyui.server.KomfyServer
import ai.komfyui.torch.AimdoManager
import ai.komfyui.torch.TorchRuntime
import ai.komfyui.ui.KomfyMainScreen
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import org.slf4j.LoggerFactory

fun main(args: Array<String>) {
    val logger = LoggerFactory.getLogger("KomfyUI")
    var headless = false
    var host = "127.0.0.1"
    var port = 8189
    var connectUrl: String? = null

    var i = 0
    while (i < args.size) {
        when (args[i]) {
            "--headless" -> headless = true
            "--host" -> if (i + 1 < args.size) host = args[++i]
            "--port" -> if (i + 1 < args.size) port = args[++i].toIntOrNull() ?: port
            "--connect" -> if (i + 1 < args.size) connectUrl = args[++i]
        }
        i++
    }

    if (TorchRuntime.cudaAvailable) {
        logger.info("CUDA GPU detected: {}", TorchRuntime.deviceName(0))
        AimdoManager.init(0)
    } else {
        logger.info("Running on CPU (no CUDA GPU detected)")
    }

    if (headless) {
        logger.info("Starting KomfyUI in headless ComfyUI-compatible server mode on http://{}:{}", host, port)
        val server = KomfyServer(host = host, port = port)
        Runtime.getRuntime().addShutdownHook(Thread {
            server.close()
            AimdoManager.shutdown()
        })
        server.start(wait = true)
        return
    }

    // Embedded server by default unless --connect URL was specified
    val embeddedServer = if (connectUrl == null) {
        KomfyServer(host = host, port = port).also { it.start(wait = false) }
    } else null

    val targetUrl = connectUrl ?: "http://$host:$port"
    logger.info("Launching KomfyUI Compose+Skia Desktop UI connected to {}", targetUrl)

    application {
        Window(
            onCloseRequest = {
                embeddedServer?.close()
                AimdoManager.shutdown()
                exitApplication()
            },
            title = "KomfyUI — Kotlin + Skia Nodes 1.0",
            state = rememberWindowState(size = DpSize(1520.dp, 920.dp)),
        ) {
            KomfyMainScreen(serverUrl = targetUrl)
        }
    }
}
