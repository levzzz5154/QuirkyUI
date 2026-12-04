plugins {
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.compose")
}

dependencies {
    implementation(project(":quirky-torch"))
    implementation(project(":quirky-core"))
    implementation(project(":quirky-models"))
    implementation(project(":quirky-nodes"))
    implementation(project(":quirky-server"))
    implementation(project(":quirky-ui"))
    implementation(compose.desktop.currentOs)
    implementation("ch.qos.logback:logback-classic:1.5.18")
}

compose.desktop {
    application {
        mainClass = "ai.quirkyui.app.MainKt"
        jvmArgs("-Xmx3g")
    }
}

tasks.withType<JavaExec>().configureEach {
    if (name == "run" || name == "runRelease") {
        dependsOn(":buildNative", ":quirky-plugins:installPlugins")
        workingDir = rootProject.projectDir
        val nativeDir = rootProject.layout.projectDirectory.dir("native/build").asFile.absolutePath
        val torchLibDir = System.getenv("QUIRKY_TORCH_LIB")
            ?: "/home/levzzz/miniconda3/envs/comfyui/lib/python3.12/site-packages/torch/lib"
        val aimdoDir = System.getenv("QUIRKY_AIMDO_DIR")
            ?: "/home/levzzz/miniconda3/envs/comfyui/lib/python3.12/site-packages/comfy_aimdo"
        systemProperty("quirky.root.dir", rootProject.projectDir.absolutePath)
        systemProperty("quirky.custom_nodes.dir", rootProject.layout.projectDirectory.dir("custom_nodes").asFile.absolutePath)
        systemProperty("quirky.native.dir", nativeDir)
        systemProperty("quirky.torch.lib", torchLibDir)
        systemProperty("quirky.aimdo.dir", aimdoDir)
        environment("LD_LIBRARY_PATH", listOfNotNull(
            nativeDir,
            torchLibDir,
            aimdoDir,
            System.getenv("LD_LIBRARY_PATH")
        ).joinToString(":"))
    }
}
