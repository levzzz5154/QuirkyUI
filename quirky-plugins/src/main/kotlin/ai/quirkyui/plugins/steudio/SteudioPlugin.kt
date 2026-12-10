package ai.quirkyui.plugins.steudio

import ai.quirkyui.core.*
import ai.quirkyui.nodes.scripting.QuirkyPlugin
import ai.quirkyui.torch.*
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.*

/**
 * Exact Kotlin port of `comfyui_steudio` (Divide and Conquer 2.0 + Utils):
 * - `Divide and Conquer Algorithm` (`DAC_DATA` calculation + upscaling + linear/spiral tile ordering)
 * - `Divide Image and Select Tile`
 * - `Combine Tiles` (feathered seam-free blending!)
 * - `Ratio Calculator`, `Ratio to Size`, `Seed Shifter`, `Sequence Generator`,
 *   `Simple Config`, `Load Images into List`, `Display UI`
 */
class SteudioPlugin : QuirkyPlugin {
    override val name: String = "ComfyUI-Steudio"

    data class DacData(
        val imageWidth: Int,
        val imageHeight: Int,
        val tileWidth: Int,
        val tileHeight: Int,
        val overlapX: Int,
        val overlapY: Int,
        val gridX: Int,
        val gridY: Int,
        val tiles: List<Pair<Int, Int>>, // (x, y) top-left per tile
    )

    companion object {
        private val OVERLAP_DICT = linkedMapOf(
            "None" to 0.0,
            "1/64 Tile" to 0.015625,
            "1/32 Tile" to 0.03125,
            "1/16 Tile" to 0.0625,
            "1/8 Tile" to 0.125,
            "1/4 Tile" to 0.25,
            "1/2 Tile" to 0.5,
        )

        fun createTileCoordinates(
            imgW: Int, imgH: Int,
            tileW: Int, tileH: Int,
            ovX: Int, ovY: Int,
            gridX: Int, gridY: Int,
            spiral: Boolean,
        ): List<Pair<Int, Int>> {
            val tiles = ArrayList<Pair<Int, Int>>(gridX * gridY)
            for (row in 0 until gridY) {
                val y = if (row == gridY - 1) (imgH - tileH).coerceAtLeast(0) else row * (tileH - ovY)
                for (col in 0 until gridX) {
                    val x = if (col == gridX - 1) (imgW - tileW).coerceAtLeast(0) else col * (tileW - ovX)
                    tiles.add(x to y)
                }
            }
            if (!spiral) return tiles
            val out = ArrayList<Pair<Int, Int>>(tiles.size)
            val visited = HashSet<Pair<Int, Int>>()
            var cx = gridX / 2; var cy = gridY / 2
            var dx = 1; var dy = 0; var layer = 1
            while (out.size < tiles.size) {
                repeat(2) {
                    repeat(layer) {
                        if (cx in 0 until gridX && cy in 0 until gridY && (cx to cy) !in visited) {
                            val idx = cy * gridX + cx
                            if (idx < tiles.size) {
                                out.add(tiles[idx])
                                visited.add(cx to cy)
                            }
                        }
                        cx += dx; cy += dy
                    }
                    val tmp = dx; dx = -dy; dy = tmp
                }
                layer++
            }
            out.reverse()
            return out
        }

        private fun gcd(a: Int, b: Int): Int {
            var x = abs(a); var y = abs(b)
            while (y != 0) { val t = x % y; x = y; y = t }
            return max(1, x)
        }
    }

    override fun createNodes(): List<NodeDefinition> = listOf(
        quirkyNode("Divide and Conquer Algorithm") {
            displayName = "Divide and Conquer Algorithm"
            category = "Steudio/Divide and Conquer"
            isOutputNode = true
            input("image", "IMAGE")
            intInput("tile_width", default = 1024, min = 64, max = 8192, step = 8)
            intInput("tile_height", default = 1024, min = 64, max = 8192, step = 8)
            comboInput("min_overlap", OVERLAP_DICT.keys.toList(), default = "1/32 Tile")
            floatInput("min_scale_factor", default = 3.0, min = 1.0, max = 8.0, step = 0.1)
            comboInput("tile_order", listOf("linear", "spiral"), default = "spiral")
            comboInput("scaling_method", listOf("nearest-exact", "bilinear", "area", "bicubic", "lanczos"), default = "bicubic")
            output("IMAGE", "IMAGE")
            output("dac_data", "DAC_DATA")
            output("ui", "STRING")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val tileW = inp.int("tile_width", 1024)
                val tileH = inp.int("tile_height", 1024)
                val ovFrac = OVERLAP_DICT[inp.string("min_overlap", "1/32 Tile")] ?: 0.03125
                val minScale = inp.double("min_scale_factor", 3.0)
                val spiral = inp.string("tile_order", "spiral") == "spiral"
                val method = inp.string("scaling_method", "bicubic").let { if (it == "lanczos") "bicubic" else it }

                val targetW = max(tileW, ((img.width * minScale).roundToInt() / 8) * 8)
                val targetH = max(tileH, ((img.height * minScale).roundToInt() / 8) * 8)
                val minOvX = (tileW * ovFrac).toInt()
                val minOvY = (tileH * ovFrac).toInt()
                val gridX = max(1, ceil((targetW - minOvX).toDouble() / max(1, tileW - minOvX)).toInt())
                val gridY = max(1, ceil((targetH - minOvY).toDouble() / max(1, tileH - minOvY)).toInt())
                val ovX = if (gridX > 1) ((gridX * tileW - targetW) / (gridX - 1)).coerceAtLeast(0) else 0
                val ovY = if (gridY > 1) ((gridY * tileH - targetH) / (gridY - 1)).coerceAtLeast(0) else 0
                val tiles = createTileCoordinates(targetW, targetH, tileW, tileH, ovX, ovY, gridX, gridY, spiral)

                val upscaled = untrackedScope {
                    tensorScope {
                        img.tensor.permute(0, 3, 1, 2).contiguous()
                            .interpolate2d(targetH.toLong(), targetW.toLong(), mode = method)
                            .clamp(0.0, 1.0)
                            .permute(0, 2, 3, 1).contiguous()
                            .detachFromScope()
                    }
                }
                val data = DacData(targetW, targetH, tileW, tileH, ovX, ovY, gridX, gridY, tiles)
                val summary = "Target: ${targetW}x${targetH} | Grid: ${gridX}x${gridY} (${tiles.size} tiles) | Overlap: ${ovX}x${ovY}"
                NodeResult(listOf(ImageBatch(upscaled), data, summary), ui = buildJsonObject { put("text", buildJsonArray { add(summary) }) })
            }
        },

        quirkyNode("Divide Image and Select Tile") {
            displayName = "Divide Image and Select Tile"
            category = "Steudio/Divide and Conquer"
            description = "tile_index 0 = All tiles (emitted as list for per-tile KSampler fan-out); 1..N = single tile #."
            input("image", "IMAGE")
            input("dac_data", "DAC_DATA")
            intInput("tile_index", default = 0, min = 0, max = 10000)
            output("tile", "IMAGE", isList = true)
            output("total_tiles", "INT")
            execute { inp ->
                val img = inp.require<ImageBatch>("image")
                val data = inp.require<DacData>("dac_data")
                val sel = inp.int("tile_index", 0)
                val selectedIndices = if (sel <= 0) {
                    data.tiles.indices.toList()
                } else {
                    listOf((sel - 1).coerceIn(0, (data.tiles.size - 1).coerceAtLeast(0)))
                }
                val tileList = selectedIndices.map { idx ->
                    val (tx, ty) = data.tiles[idx]
                    val xEnd = (tx + data.tileWidth).coerceAtMost(img.width).toLong()
                    val yEnd = (ty + data.tileHeight).coerceAtMost(img.height).toLong()
                    val crop = untrackedScope {
                        img.tensor.slice(1, ty.toLong(), yEnd).slice(2, tx.toLong(), xEnd).contiguous()
                    }
                    ImageBatch(crop)
                }
                NodeResult(listOf(tileList, data.tiles.size))
            }
        },

        quirkyNode("Combine Tiles") {
            displayName = "Combine Tiles"
            category = "Steudio/Divide and Conquer"
            inputIsList = true
            input("tiles", "IMAGE")
            input("dac_data", "DAC_DATA")
            intInput("feather", default = 32, min = 0, max = 512)
            output("IMAGE", "IMAGE")
            execute { inp ->
                val rawTiles = inp["tiles"]
                val tileBatches: List<ImageBatch> = when (rawTiles) {
                    is List<*> -> rawTiles.filterIsInstance<ImageBatch>()
                    is ImageBatch -> listOf(rawTiles)
                    else -> error("Combine Tiles expected IMAGE or List<IMAGE> for 'tiles'")
                }
                val rawData = inp["dac_data"]
                val data: DacData = when (rawData) {
                    is List<*> -> rawData.filterIsInstance<DacData>().firstOrNull()
                    is DacData -> rawData
                    else -> null
                } ?: error("Combine Tiles missing 'dac_data'")
                val rawFeather = inp["feather"]
                val featherVal = when (rawFeather) {
                    is List<*> -> (rawFeather.firstOrNull() as? Number)?.toInt() ?: 32
                    is Number -> rawFeather.toInt()
                    else -> 32
                }
                val feather = featherVal.coerceAtLeast(1)

                val w = data.imageWidth; val h = data.imageHeight
                val acc = FloatArray(w * h * 3)
                val wgt = FloatArray(w * h)
                var ti = 0
                for (batch in tileBatches) {
                    val srcArr = batch.tensor.float32().cpu().contiguous().toFloatArray()
                    val tH = batch.height; val tW = batch.width; val c = batch.channels
                    for (bi in 0 until batch.batchSize) {
                        if (ti >= data.tiles.size) break
                        val (tx, ty) = data.tiles[ti++]
                        val tileBase = bi * tH * tW * c
                        for (y in 0 until tH) {
                            val dy = ty + y
                            if (dy !in 0 until h) continue
                            val wy = min(1f, min((y + 1).toFloat(), (tH - y).toFloat()) / feather)
                            for (x in 0 until tW) {
                                val dx = tx + x
                                if (dx !in 0 until w) continue
                                val wx = min(1f, min((x + 1).toFloat(), (tW - x).toFloat()) / feather)
                                val alpha = (wx * wy).coerceAtLeast(1e-4f)
                                val dstPix = dy * w + dx
                                wgt[dstPix] += alpha
                                val s = tileBase + (y * tW + x) * c
                                val d = dstPix * 3
                                acc[d] += srcArr[s] * alpha
                                acc[d + 1] += srcArr[s + if (c > 1) 1 else 0] * alpha
                                acc[d + 2] += srcArr[s + if (c > 2) 2 else 0] * alpha
                            }
                        }
                    }
                }
                for (p in wgt.indices) {
                    val inv = if (wgt[p] > 1e-6f) 1f / wgt[p] else 0f
                    acc[p * 3] = (acc[p * 3] * inv).coerceIn(0f, 1f)
                    acc[p * 3 + 1] = (acc[p * 3 + 1] * inv).coerceIn(0f, 1f)
                    acc[p * 3 + 2] = (acc[p * 3 + 2] * inv).coerceIn(0f, 1f)
                }
                val out = untrackedScope { Tensor.fromFloatArray(acc, 1L, h.toLong(), w.toLong(), 3L) }
                NodeResult(listOf(ImageBatch(out)))
            }
        },

        quirkyNode("Ratio Calculator") {
            displayName = "Ratio Calculator"
            category = "Steudio/Utils"
            intInput("width", default = 1024, min = 1, max = 16384)
            intInput("height", default = 1024, min = 1, max = 16384)
            output("ratio_x", "INT")
            output("ratio_y", "INT")
            output("ratio_float", "FLOAT")
            output("ratio_str", "STRING")
            execute { inp ->
                val w = inp.int("width", 1024).coerceAtLeast(1)
                val h = inp.int("height", 1024).coerceAtLeast(1)
                val g = gcd(w, h)
                NodeResult(listOf(w / g, h / g, w.toDouble() / h.toDouble(), "${w / g}:${h / g}"))
            }
        },

        quirkyNode("Ratio to Size") {
            displayName = "Ratio to Size"
            category = "Steudio/Utils"
            floatInput("ratio_x", default = 16.0, min = 0.1, max = 100.0, step = 0.1)
            floatInput("ratio_y", default = 9.0, min = 0.1, max = 100.0, step = 0.1)
            intInput("megapixels_dim", default = 1024, min = 64, max = 8192, step = 8)
            intInput("divisible_by", default = 16, min = 1, max = 256)
            output("width", "INT")
            output("height", "INT")
            execute { inp ->
                val rx = inp.double("ratio_x", 16.0).coerceAtLeast(0.01)
                val ry = inp.double("ratio_y", 9.0).coerceAtLeast(0.01)
                val base = inp.int("megapixels_dim", 1024).toDouble()
                val div = inp.int("divisible_by", 16).coerceAtLeast(1)
                val area = base * base
                val w = ((sqrt(area * (rx / ry)) / div).roundToInt() * div).coerceAtLeast(div)
                val h = ((sqrt(area * (ry / rx)) / div).roundToInt() * div).coerceAtLeast(div)
                NodeResult(listOf(w, h))
            }
        },

        quirkyNode("Seed Shifter") {
            displayName = "Seed Shifter"
            category = "Steudio/Utils"
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            intInput("shift", default = 1, min = -1_000_000, max = 1_000_000)
            output("seed", "INT")
            execute { inp ->
                NodeResult(listOf((inp.long("seed", 0L) + inp.long("shift", 1L)).coerceAtLeast(0L)))
            }
        },

        quirkyNode("Sequence Generator") {
            displayName = "Sequence Generator"
            category = "Steudio/Utils"
            intInput("start", default = 0, min = -100000, max = 100000)
            intInput("count", default = 4, min = 1, max = 1024)
            intInput("step", default = 1, min = -10000, max = 10000)
            output("sequence", "STRING")
            output("end", "INT")
            execute { inp ->
                val start = inp.int("start", 0)
                val count = inp.int("count", 4)
                val step = inp.int("step", 1)
                val seq = List(count) { i -> start + i * step }
                NodeResult(listOf(seq.joinToString(", "), seq.lastOrNull() ?: start))
            }
        },

        quirkyNode("Simple Config") {
            displayName = "Simple Config"
            category = "Steudio/Utils"
            intInput("width", default = 1024, min = 64, max = 8192, step = 8)
            intInput("height", default = 1024, min = 64, max = 8192, step = 8)
            intInput("steps", default = 20, min = 1, max = 10000)
            floatInput("cfg", default = 5.0, min = 0.0, max = 100.0, step = 0.1)
            intInput("seed", default = 0, min = 0, max = Long.MAX_VALUE / 2, controlAfterGenerate = true)
            output("width", "INT")
            output("height", "INT")
            output("steps", "INT")
            output("cfg", "FLOAT")
            output("seed", "INT")
            execute { inp ->
                NodeResult(listOf(inp.int("width", 1024), inp.int("height", 1024), inp.int("steps", 20), inp.double("cfg", 5.0), inp.long("seed", 0L)))
            }
        },

        quirkyNode("Load Images into List") {
            displayName = "Load Images into List"
            category = "Steudio/Utils"
            stringInput("directory", default = "")
            intInput("limit", default = 0, min = 0, max = 10000)
            output("images", "IMAGE")
            output("count", "INT")
            execute { inp ->
                val dir = File(inp.string("directory").ifBlank { FolderPaths.inputDir.absolutePath })
                val limit = inp.int("limit", 0)
                val exts = setOf("png", "jpg", "jpeg", "webp", "bmp")
                val files = (dir.listFiles()?.filter { it.isFile && it.extension.lowercase() in exts }?.sortedBy { it.name } ?: emptyList())
                    .let { if (limit > 0) it.take(limit) else it }
                if (files.isEmpty()) error("No images found in '${dir.absolutePath}'")
                val first = ImageCodec.bufferedImageToTensor(ImageIO.read(files.first()))
                val th = first.height.toLong(); val tw = first.width.toLong()
                val list = mutableListOf(first.tensor)
                for (f in files.drop(1)) {
                    val b = ImageCodec.bufferedImageToTensor(ImageIO.read(f))
                    val t = if (b.height.toLong() == th && b.width.toLong() == tw) b.tensor else untrackedScope {
                        tensorScope {
                            b.tensor.permute(0, 3, 1, 2).contiguous().interpolate2d(th, tw, mode = "bilinear").permute(0, 2, 3, 1).contiguous().detachFromScope()
                        }.also { b.tensor.close() }
                    }
                    list.add(t)
                }
                val batch = untrackedScope { Tensor.cat(list, dim = 0) }
                list.forEach { it.close() }
                NodeResult(listOf(ImageBatch(batch), files.size))
            }
        },

        quirkyNode("Display UI") {
            displayName = "Display UI"
            category = "Steudio/Utils"
            isOutputNode = true
            input("text", "*")
            output("STRING", "STRING")
            execute { inp ->
                val s = inp["text"]?.toString() ?: ""
                NodeResult(listOf(s), ui = buildJsonObject { put("text", buildJsonArray { add(s) }) })
            }
        },
    )
}
