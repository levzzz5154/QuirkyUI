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
    val portableCuda = (project.findProperty("portableCuda")?.toString()?.equals("true", true) == true) ||
        System.getenv("QUIRKY_PORTABLE_CUDA") == "1"
    val portableFlag = if (portableCuda) "-DQUIRKY_PORTABLE_CUDA=ON" else ""
    inputs.dir(nativeDir.resolve("src"))
    inputs.file(nativeDir.resolve("CMakeLists.txt"))
    inputs.property("portableCuda", portableCuda)
    outputs.file(outDir.resolve("libquirky_native.so"))
    doFirst {
        outDir.mkdirs()
    }
    commandLine(
        "bash", "-lc",
        """
        cmake -S "${nativeDir.absolutePath}" -B "${outDir.absolutePath}" -DCMAKE_BUILD_TYPE=Release $portableFlag && \
        cmake --build "${outDir.absolutePath}" -j$(nproc)
        """.trimIndent()
    )
}

fun resolveSitePackageSubdir(explicitEnvVars: List<String>, subPath: String, markerFile: String): String? {
    for (envKey in explicitEnvVars) {
        val raw = System.getenv(envKey)?.takeIf { it.isNotBlank() } ?: continue
        val f = file(raw)
        if (f.resolve(markerFile).isFile) return f.absolutePath
        if (f.resolve("lib").resolve(markerFile).isFile) return f.resolve("lib").absolutePath
    }
    // Check bundled local runtime/ directory first
    val localRuntime = when (markerFile) {
        "libtorch.so" -> file("runtime/libtorch/lib")
        "aimdo.so" -> file("runtime/comfy_aimdo")
        else -> null
    }
    if (localRuntime != null && localRuntime.resolve(markerFile).isFile) return localRuntime.absolutePath
    val home = System.getProperty("user.home").orEmpty()
    val roots = buildList {
        System.getenv("CONDA_PREFIX")?.takeIf { it.isNotBlank() }?.let { add(file(it)) }
        for (base in listOf("miniconda3", "miniforge3", "mambaforge", "anaconda3")) {
            val envsDir = file("$home/$base/envs")
            if (envsDir.isDirectory) {
                envsDir.listFiles()?.filter { it.isDirectory }?.sortedBy { if (it.name.contains("comfy", true)) 0 else 1 }?.let { addAll(it) }
            }
        }
        add(file("$home/ComfyUI/venv"))
        add(file("$home/.venv"))
    }
    for (envRoot in roots) {
        val libDir = envRoot.resolve("lib")
        if (!libDir.isDirectory) continue
        val pyDirs = libDir.listFiles()?.filter { it.isDirectory && it.name.startsWith("python3.") } ?: continue
        for (py in pyDirs) {
            val cand = py.resolve("site-packages").resolve(subPath)
            if (cand.resolve(markerFile).isFile) return cand.absolutePath
        }
    }
    for (sysCand in listOf("$home/libtorch/lib", "/opt/libtorch/lib", "/usr/local/libtorch/lib", "/usr/local/lib")) {
        val f = file(sysCand)
        if (f.resolve(markerFile).isFile) return f.absolutePath
    }
    return null
}

val detectedTorchLibDir: String? by lazy {
    resolveSitePackageSubdir(listOf("QUIRKY_TORCH_LIB", "QUIRKY_TORCH_DIR", "LIBTORCH_HOME", "LIBTORCH"), "torch/lib", "libtorch.so")
}
val detectedAimdoDir: String? by lazy {
    resolveSitePackageSubdir(listOf("QUIRKY_AIMDO_DIR"), "comfy_aimdo", "aimdo.so")
}

subprojects {
    group = "ai.quirkyui"
    version = "0.4.0-alpha"

    apply(plugin = "org.jetbrains.kotlin.jvm")
    apply(plugin = "org.jetbrains.kotlin.plugin.serialization")

    tasks.withType<KotlinCompile>().configureEach {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_25)
            freeCompilerArgs.addAll(
                "-opt-in=kotlin.RequiresOptIn",
                "-opt-in=kotlinx.coroutines.ExperimentalCoroutinesApi",
                "-opt-in=kotlinx.serialization.ExperimentalSerializationApi",
            )
        }
    }

    tasks.withType<JavaCompile>().configureEach {
        options.release.set(25)
    }

    tasks.withType<Test>().configureEach {
        dependsOn(rootProject.tasks.named("buildNative"))
        useJUnitPlatform()
        maxHeapSize = "6g"
        jvmArgs("--enable-native-access=ALL-UNNAMED")
        val torchLibDir = detectedTorchLibDir
        val aimdoDir = detectedAimdoDir
        systemProperty("quirky.native.dir", nativeBuildDir.asFile.absolutePath)
        if (torchLibDir != null) systemProperty("quirky.torch.lib", torchLibDir)
        if (aimdoDir != null) systemProperty("quirky.aimdo.dir", aimdoDir)
        environment("LD_LIBRARY_PATH", listOfNotNull(
            nativeBuildDir.asFile.absolutePath,
            torchLibDir,
            aimdoDir,
            System.getenv("LD_LIBRARY_PATH")
        ).joinToString(":"))
    }
}
