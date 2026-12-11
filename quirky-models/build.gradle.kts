dependencies {
    api(project(":quirky-torch"))
    api(project(":quirky-core"))
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.1")
    implementation("org.yaml:snakeyaml:2.4")
    implementation("org.slf4j:slf4j-api:2.0.17")

    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.12.2")
    testRuntimeOnly("ch.qos.logback:logback-classic:1.5.18")
}

tasks.named("test") {
    dependsOn(":buildNative")
}
