package ai.quirkyui.server

import ai.quirkyui.core.FolderPaths
import io.ktor.client.request.*
import io.ktor.client.statement.*
import io.ktor.http.*
import io.ktor.server.testing.*
import kotlinx.serialization.json.*
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.*

class ServerParityTest {

    @Test
    fun `api prefix routes, features, userdata, settings, jobs, internal, and view transforms work`() = testApplication {
        val quirky = QuirkyServer()
        application {
            QuirkyServer.installQuirkyModule(this, quirky)
        }
        try {
            // 1. /api/features & /features
            val featResp = client.get("/api/features")
            assertEquals(HttpStatusCode.OK, featResp.status)
            val featJson = Json.parseToJsonElement(featResp.bodyAsText()).jsonObject
            assertEquals(true, featJson["supports_preview_metadata"]?.jsonPrimitive?.booleanOrNull)
            assertEquals(true, featJson["v2_execution"]?.jsonPrimitive?.booleanOrNull)

            // 2. /api/object_info returns new parity nodes (VAEDecodeTiled, GrowMask, LazySwitch, etc.)
            val oiResp = client.get("/api/object_info/VAEDecodeTiled")
            assertEquals(HttpStatusCode.OK, oiResp.status)
            assertTrue(oiResp.bodyAsText().contains("VAEDecodeTiled"))

            val switchResp = client.get("/api/object_info/LazySwitch")
            assertEquals(HttpStatusCode.OK, switchResp.status)
            assertTrue(switchResp.bodyAsText().contains("\"lazy\":true"))

            // 3. /api/users, /api/userdata CRUD
            assertEquals(HttpStatusCode.OK, client.get("/api/users").status)
            val putRes = client.post("/api/userdata/test_parity_note.txt") {
                setBody("hello quirky userdata")
            }
            assertEquals(HttpStatusCode.OK, putRes.status)
            val getRes = client.get("/api/userdata/test_parity_note.txt")
            assertEquals(HttpStatusCode.OK, getRes.status)
            assertEquals("hello quirky userdata", getRes.bodyAsText())
            val listRes = client.get("/api/userdata?full_info=true")
            assertTrue(listRes.bodyAsText().contains("test_parity_note.txt"))
            assertEquals(HttpStatusCode.NoContent, client.delete("/api/userdata/test_parity_note.txt").status)

            // 4. /api/settings & /api/settings/{id}
            assertEquals(HttpStatusCode.OK, client.post("/api/settings/Quirky.ParityTest") {
                setBody("\"enabled\"")
            }.status)
            val sVal = client.get("/api/settings/Quirky.ParityTest").bodyAsText()
            assertEquals("\"enabled\"", sVal)

            // 5. /api/jobs & /api/internal/*
            val jobsResp = client.get("/api/jobs")
            assertEquals(HttpStatusCode.OK, jobsResp.status)
            assertTrue(jobsResp.bodyAsText().contains("\"jobs\""))

            assertEquals(HttpStatusCode.OK, client.get("/api/internal/logs").status)
            assertEquals(HttpStatusCode.OK, client.get("/api/internal/logs/raw").status)
            val fpResp = client.get("/api/internal/folder_paths")
            assertEquals(HttpStatusCode.OK, fpResp.status)
            assertTrue(fpResp.bodyAsText().contains("vae_approx"))
            assertEquals(HttpStatusCode.OK, client.get("/api/internal/files/output").status)

            // 6. /api/view with channel=a and preview=jpeg;80
            val tmpImgFile = File(FolderPaths.tempDir, "parity_view_test.png")
            val bi = java.awt.image.BufferedImage(32, 32, java.awt.image.BufferedImage.TYPE_INT_ARGB)
            for (y in 0 until 32) for (x in 0 until 32) bi.setRGB(x, y, (0x80 shl 24) or 0xFF4020)
            ImageIO.write(bi, "png", tmpImgFile)
            try {
                val prevResp = client.get("/api/view?filename=parity_view_test.png&type=temp&preview=jpeg;80")
                assertEquals(HttpStatusCode.OK, prevResp.status)
                assertEquals(ContentType.Image.JPEG, prevResp.contentType()?.withoutParameters())

                val alphaResp = client.get("/api/view?filename=parity_view_test.png&type=temp&channel=a")
                assertEquals(HttpStatusCode.OK, alphaResp.status)
                assertEquals(ContentType.Image.PNG, alphaResp.contentType()?.withoutParameters())
            } finally {
                tmpImgFile.delete()
            }
        } finally {
            quirky.close()
        }
    }
}
