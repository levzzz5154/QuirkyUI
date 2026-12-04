plugins {
    kotlin("jvm")
    kotlin("plugin.serialization")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.compose")
}

dependencies {
    implementation(project(":komfy-torch"))
    implementation(project(":komfy-core"))
    implementation(project(":komfy-models"))
    implementation(project(":komfy-nodes"))
    compileOnly(project(":komfy-ui"))
    compileOnly(compose.desktop.currentOs)
    compileOnly(compose.foundation)
    compileOnly(compose.material3)
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.1")
    implementation("org.slf4j:slf4j-api:2.0.17")

    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.12.2")
    testImplementation(project(":komfy-ui"))
    testImplementation(compose.desktop.currentOs)
    testRuntimeOnly("ch.qos.logback:logback-classic:1.5.18")
}

// Each legitimate ported pack is packaged into its own standalone KomfyPlugin JAR in custom_nodes/
val pluginPacks: Map<String, Pair<String, String>> = linkedMapOf(
    "microraptor" to ("ai/komfyui/plugins/microraptor/**" to "ai.komfyui.plugins.microraptor.MicroraptorPlugin"),
    "res4lyf" to ("ai/komfyui/plugins/res4lyf/**" to "ai.komfyui.plugins.res4lyf.Res4LyfPlugin"),
    "detail-daemon" to ("ai/komfyui/plugins/detaildaemon/**" to "ai.komfyui.plugins.detaildaemon.DetailDaemonPlugin"),
    "fdg-guidance" to ("ai/komfyui/plugins/fdg/**" to "ai.komfyui.plugins.fdg.FdgGuidancePlugin"),
    "blur-guidance" to ("ai/komfyui/plugins/blurguidance/**" to "ai.komfyui.plugins.blurguidance.BlurGuidancePlugin"),
    "sigmoid-scheduler" to ("ai/komfyui/plugins/sigmoid/**" to "ai.komfyui.plugins.sigmoid.SigmoidSchedulerPlugin"),
    "adaptive-sampler" to ("ai/komfyui/plugins/adaptive/**" to "ai.komfyui.plugins.adaptive.AdaptiveSamplerPlugin"),
    "hdr-nodes" to ("ai/komfyui/plugins/hdr/**" to "ai.komfyui.plugins.hdr.HdrNodesPlugin"),
    "moss-prompt-weight" to ("ai/komfyui/plugins/mosspromptweight/**" to "ai.komfyui.plugins.mosspromptweight.MossPromptWeightPlugin"),
    "cosmos-reference" to ("ai/komfyui/plugins/cosmosref/**" to "ai.komfyui.plugins.cosmosref.CosmosReferencePlugin"),
    "krea2-ostris-edit" to ("ai/komfyui/plugins/krea2edit/**" to "ai.komfyui.plugins.krea2edit.Krea2OstrisEditPlugin"),
    "vae-utils" to ("ai/komfyui/plugins/vaeutils/**" to "ai.komfyui.plugins.vaeutils.VaeUtilsPlugin"),
    "sampling-utils" to ("ai/komfyui/plugins/samplingutils/**" to "ai.komfyui.plugins.samplingutils.SamplingUtilsPlugin"),
    "steudio" to ("ai/komfyui/plugins/steudio/**" to "ai.komfyui.plugins.steudio.SteudioPlugin"),
    "rgthree" to ("ai/komfyui/plugins/rgthree/**" to "ai.komfyui.plugins.rgthree.RgthreePlugin"),
    "kjnodes" to ("ai/komfyui/plugins/kjnodes/**" to "ai.komfyui.plugins.kjnodes.KjNodesPlugin"),
    "was-node-suite" to ("ai/komfyui/plugins/was/**" to "ai.komfyui.plugins.was.WasNodeSuitePlugin"),
    "utils-collection" to ("ai/komfyui/plugins/utilscollection/**" to "ai.komfyui.plugins.utilscollection.UtilsCollectionPlugin"),
    "anima-lllite" to ("ai/komfyui/plugins/animalllite/**" to "ai.komfyui.plugins.animalllite.AnimaLLLitePlugin"),
)

// Optional frontend KomfyUiExtension SPI implementations packaged into the same plugin JAR
val pluginUiExtensions: Map<String, String> = mapOf(
    "rgthree" to "ai.komfyui.plugins.rgthree.RgthreeUiExtension",
)

val customNodesOutDir = rootProject.layout.projectDirectory.dir("custom_nodes")
val packTasks = mutableListOf<TaskProvider<Jar>>()

for ((packId, spec) in pluginPacks) {
    val (pkgPattern, pluginClass) = spec
    val uiExtClass = pluginUiExtensions[packId]
    val genServicesDir = layout.buildDirectory.dir("generated-services/$packId")
    val genTask = tasks.register("generateServices_$packId") {
        outputs.dir(genServicesDir)
        doLast {
            val f = genServicesDir.get().asFile.resolve("META-INF/services/ai.komfyui.nodes.scripting.KomfyPlugin")
            f.parentFile.mkdirs()
            f.writeText("$pluginClass\n")
            if (uiExtClass != null) {
                val uf = genServicesDir.get().asFile.resolve("META-INF/services/ai.komfyui.ui.ext.KomfyUiExtension")
                uf.writeText("$uiExtClass\n")
            }
        }
    }
    val jarTask = tasks.register<Jar>("pluginJar_$packId") {
        group = "plugins"
        description = "Builds custom_nodes/$packId.jar"
        dependsOn("classes", genTask)
        archiveFileName.set("$packId.jar")
        destinationDirectory.set(customNodesOutDir)
        from(sourceSets.main.get().output) {
            include(pkgPattern)
            include("ai/komfyui/plugins/common/**")
        }
        from(genServicesDir)
        onlyIf {
            val clsPath = pluginClass.replace('.', '/') + ".class"
            sourceSets.main.get().output.classesDirs.files.any { it.resolve(clsPath).isFile }
        }
    }
    packTasks.add(jarTask)
}

tasks.register("installPlugins") {
    group = "plugins"
    description = "Builds and installs all KomfyPlugin JARs into custom_nodes/"
    dependsOn(packTasks)
}

tasks.named<Test>("test") {
    dependsOn(":buildNative", "installPlugins")
    systemProperty("java.awt.headless", "true")
}
