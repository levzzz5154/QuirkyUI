package ai.quirkyui.app

import ai.quirkyui.server.QuirkyServer
import ai.quirkyui.torch.AimdoManager
import ai.quirkyui.torch.TorchRuntime
import ai.quirkyui.ui.QuirkyMainScreen
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import org.slf4j.LoggerFactory

fun main(args: Array<String>) {
    val logger = LoggerFactory.getLogger("QuirkyUI")
    var headless = false
    var disableCustomNodes = false
    var host = "127.0.0.1"
    var port = 8189
    var connectUrl: String? = null

    var i = 0
    while (i < args.size) {
        when (args[i]) {
            "--headless" -> headless = true
            "--disable-custom-nodes" -> disableCustomNodes = true
            "--host" -> if (i + 1 < args.size) host = args[++i]
            "--port" -> if (i + 1 < args.size) port = args[++i].toIntOrNull() ?: port
            "--connect" -> if (i + 1 < args.size) connectUrl = args[++i]
        }
        i++
    }

    // Pure remote/ComfyUI frontend mode (--connect): zero LibTorch / CUDA / aimdo required!
    if (connectUrl != null && !headless) {
        logger.info("Launching QuirkyUI Desktop UI connected to remote server {} (embedded engine skipped)", connectUrl)
        application {
            Window(
                onCloseRequest = { exitApplication() },
                title = "QuirkyUI — Kotlin + Skia Nodes 1.0",
                state = rememberWindowState(size = DpSize(1520.dp, 920.dp)),
            ) {
                QuirkyMainScreen(serverUrl = connectUrl)
            }
        }
        return
    }

    if (TorchRuntime.cudaAvailable) {
        logger.info("CUDA GPU detected: {}", TorchRuntime.deviceName(0))
        AimdoManager.init(0)
    } else {
        logger.info("Running on CPU (no CUDA GPU detected)")
    }

    if (headless) {
        logger.info("Starting QuirkyUI in headless ComfyUI-compatible server mode on http://{}:{}", host, port)
        val server = QuirkyServer(host = host, port = port, loadCustomNodes = !disableCustomNodes)
        Runtime.getRuntime().addShutdownHook(Thread {
            server.close()
            AimdoManager.shutdown()
        })
        server.start(wait = true)
        return
    }

    val embeddedServer = QuirkyServer(host = host, port = port, loadCustomNodes = !disableCustomNodes).also { it.start(wait = false) }
    val targetUrl = "http://$host:$port"
    logger.info("Launching QuirkyUI Compose+Skia Desktop UI connected to {}", targetUrl)

    application {
        Window(
            onCloseRequest = {
                embeddedServer.close()
                AimdoManager.shutdown()
                exitApplication()
            },
            title = "QuirkyUI — Kotlin + Skia Nodes 1.0",
            state = rememberWindowState(size = DpSize(1520.dp, 920.dp)),
        ) {
            QuirkyMainScreen(serverUrl = targetUrl)
        }
    }
}
