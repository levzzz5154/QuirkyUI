import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.tasks.KotlinCompile

plugins {
    kotlin("jvm") apply false
    kotlin("plugin.serialization") apply false
    kotlin("plugin.compose") apply false
    id("org.jetbrains.compose") apply false
}

val nativeBuildDir = layout.projectDirectory.dir("native/build")

val buildNative by tasks.registering(Exec::class) {
    group = "build"
    description = "Configures and builds libquirky_native.so (LibTorch + comfy-aimdo JNI bridge)"
    val nativeDir = layout.projectDirectory.dir("native").asFile
    val outDir = nativeBuildDir.asFile
    inputs.dir(nativeDir.resolve("src"))
    inputs.file(nativeDir.resolve("CMakeLists.txt"))
    outputs.file(outDir.resolve("libquirky_native.so"))
    doFirst {
        outDir.mkdirs()
    }
    commandLine(
        "bash", "-lc",
        """
        cmake -S "${nativeDir.absolutePath}" -B "${outDir.absolutePath}" -DCMAKE_BUILD_TYPE=Release && \
        cmake --build "${outDir.absolutePath}" -j$(nproc)
        """.trimIndent()
    )
}

subprojects {
    group = "ai.quirkyui"
    version = "0.1.0"

    apply(plugin = "org.jetbrains.kotlin.jvm")
    apply(plugin = "org.jetbrains.kotlin.plugin.serialization")

    tasks.withType<KotlinCompile>().configureEach {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_21)
            freeCompilerArgs.addAll(
                "-opt-in=kotlin.RequiresOptIn",
                "-opt-in=kotlinx.coroutines.ExperimentalCoroutinesApi",
                "-opt-in=kotlinx.serialization.ExperimentalSerializationApi",
            )
        }
    }

    tasks.withType<JavaCompile>().configureEach {
        sourceCompatibility = "21"
        targetCompatibility = "21"
    }

    tasks.withType<Test>().configureEach {
        useJUnitPlatform()
        maxHeapSize = "6g"
        val torchLibDir = System.getenv("QUIRKY_TORCH_LIB")
            ?: "/home/levzzz/miniconda3/envs/comfyui/lib/python3.12/site-packages/torch/lib"
        val aimdoDir = System.getenv("QUIRKY_AIMDO_DIR")
            ?: "/home/levzzz/miniconda3/envs/comfyui/lib/python3.12/site-packages/comfy_aimdo"
        systemProperty("quirky.native.dir", nativeBuildDir.asFile.absolutePath)
        systemProperty("quirky.torch.lib", torchLibDir)
        systemProperty("quirky.aimdo.dir", aimdoDir)
        environment("LD_LIBRARY_PATH", listOfNotNull(
            nativeBuildDir.asFile.absolutePath,
            torchLibDir,
            aimdoDir,
            System.getenv("LD_LIBRARY_PATH")
        ).joinToString(":"))
    }
}
