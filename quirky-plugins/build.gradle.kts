plugins {
    kotlin("jvm")
    kotlin("plugin.serialization")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.compose")
}

dependencies {
    implementation(project(":quirky-torch"))
    implementation(project(":quirky-core"))
    implementation(project(":quirky-models"))
    implementation(project(":quirky-nodes"))
    compileOnly(project(":quirky-ui"))
    compileOnly(compose.desktop.currentOs)
    compileOnly(compose.foundation)
    compileOnly(compose.material3)
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.1")
    implementation("org.slf4j:slf4j-api:2.0.17")

    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.12.2")
    testImplementation(project(":quirky-ui"))
    testImplementation(compose.desktop.currentOs)
    testRuntimeOnly("ch.qos.logback:logback-classic:1.5.18")
}

// Each legitimate ported pack is packaged into its own standalone QuirkyPlugin JAR in custom_nodes/
val pluginPacks: Map<String, Pair<String, String>> = linkedMapOf(
    "microraptor" to ("ai/quirkyui/plugins/microraptor/**" to "ai.quirkyui.plugins.microraptor.MicroraptorPlugin"),
    "detail-daemon" to ("ai/quirkyui/plugins/detaildaemon/**" to "ai.quirkyui.plugins.detaildaemon.DetailDaemonPlugin"),
    "fdg-guidance" to ("ai/quirkyui/plugins/fdg/**" to "ai.quirkyui.plugins.fdg.FdgGuidancePlugin"),
    "blur-guidance" to ("ai/quirkyui/plugins/blurguidance/**" to "ai.quirkyui.plugins.blurguidance.BlurGuidancePlugin"),
    "sigmoid-scheduler" to ("ai/quirkyui/plugins/sigmoid/**" to "ai.quirkyui.plugins.sigmoid.SigmoidSchedulerPlugin"),
    "adaptive-sampler" to ("ai/quirkyui/plugins/adaptive/**" to "ai.quirkyui.plugins.adaptive.AdaptiveSamplerPlugin"),
    "hdr-nodes" to ("ai/quirkyui/plugins/hdr/**" to "ai.quirkyui.plugins.hdr.HdrNodesPlugin"),
    "moss-prompt-weight" to ("ai/quirkyui/plugins/mosspromptweight/**" to "ai.quirkyui.plugins.mosspromptweight.MossPromptWeightPlugin"),
    "cosmos-reference" to ("ai/quirkyui/plugins/cosmosref/**" to "ai.quirkyui.plugins.cosmosref.CosmosReferencePlugin"),
    "krea2-ostris-edit" to ("ai/quirkyui/plugins/krea2edit/**" to "ai.quirkyui.plugins.krea2edit.Krea2OstrisEditPlugin"),
    "vae-utils" to ("ai/quirkyui/plugins/vaeutils/**" to "ai.quirkyui.plugins.vaeutils.VaeUtilsPlugin"),
    "sampling-utils" to ("ai/quirkyui/plugins/samplingutils/**" to "ai.quirkyui.plugins.samplingutils.SamplingUtilsPlugin"),
    "steudio" to ("ai/quirkyui/plugins/steudio/**" to "ai.quirkyui.plugins.steudio.SteudioPlugin"),
    "rgthree" to ("ai/quirkyui/plugins/rgthree/**" to "ai.quirkyui.plugins.rgthree.RgthreePlugin"),
    "kjnodes" to ("ai/quirkyui/plugins/kjnodes/**" to "ai.quirkyui.plugins.kjnodes.KjNodesPlugin"),
    "was-node-suite" to ("ai/quirkyui/plugins/was/**" to "ai.quirkyui.plugins.was.WasNodeSuitePlugin"),
    "utils-collection" to ("ai/quirkyui/plugins/utilscollection/**" to "ai.quirkyui.plugins.utilscollection.UtilsCollectionPlugin"),
    "anima-lllite" to ("ai/quirkyui/plugins/animalllite/**" to "ai.quirkyui.plugins.animalllite.AnimaLLLitePlugin"),
    "probformer" to ("ai/quirkyui/plugins/probformer/**" to "ai.quirkyui.plugins.probformer.ProbFormerPlugin"),
)

// Optional frontend QuirkyUiExtension SPI implementations packaged into the same plugin JAR
val pluginUiExtensions: Map<String, String> = mapOf(
    "rgthree" to "ai.quirkyui.plugins.rgthree.RgthreeUiExtension",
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
            val f = genServicesDir.get().asFile.resolve("META-INF/services/ai.quirkyui.nodes.scripting.QuirkyPlugin")
            f.parentFile.mkdirs()
            f.writeText("$pluginClass\n")
            if (uiExtClass != null) {
                val uf = genServicesDir.get().asFile.resolve("META-INF/services/ai.quirkyui.ui.ext.QuirkyUiExtension")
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
            include("ai/quirkyui/plugins/common/**")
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
    description = "Builds and installs all QuirkyPlugin JARs into custom_nodes/"
    dependsOn(packTasks)
}

tasks.named<Test>("test") {
    dependsOn(":buildNative", "installPlugins")
    systemProperty("java.awt.headless", "true")
}
