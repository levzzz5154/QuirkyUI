plugins {
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.compose")
}

dependencies {
    implementation(project(":komfy-torch"))
    implementation(project(":komfy-core"))
    implementation(project(":komfy-models"))
    implementation(project(":komfy-nodes"))
    implementation(project(":komfy-server"))
    implementation(project(":komfy-ui"))
    implementation(compose.desktop.currentOs)
    implementation("ch.qos.logback:logback-classic:1.5.18")
}

compose.desktop {
    application {
        mainClass = "ai.komfyui.app.MainKt"
        jvmArgs("-Xmx3g")
    }
}

tasks.withType<JavaExec>().configureEach {
    if (name == "run" || name == "runRelease") {
        dependsOn(":buildNative", ":komfy-plugins:installPlugins")
        workingDir = rootProject.projectDir
        val nativeDir = rootProject.layout.projectDirectory.dir("native/build").asFile.absolutePath
        val torchLibDir = System.getenv("KOMFY_TORCH_LIB")
            ?: "/home/levzzz/miniconda3/envs/comfyui/lib/python3.12/site-packages/torch/lib"
        val aimdoDir = System.getenv("KOMFY_AIMDO_DIR")
            ?: "/home/levzzz/miniconda3/envs/comfyui/lib/python3.12/site-packages/comfy_aimdo"
        systemProperty("komfy.root.dir", rootProject.projectDir.absolutePath)
        systemProperty("komfy.custom_nodes.dir", rootProject.layout.projectDirectory.dir("custom_nodes").asFile.absolutePath)
        systemProperty("komfy.native.dir", nativeDir)
        systemProperty("komfy.torch.lib", torchLibDir)
        systemProperty("komfy.aimdo.dir", aimdoDir)
        environment("LD_LIBRARY_PATH", listOfNotNull(
            nativeDir,
            torchLibDir,
            aimdoDir,
            System.getenv("LD_LIBRARY_PATH")
        ).joinToString(":"))
    }
}
