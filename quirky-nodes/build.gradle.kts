dependencies {
    api(project(":quirky-core"))
    api(project(":quirky-models"))
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.1")
    implementation("org.jetbrains.kotlin:kotlin-scripting-common:2.3.21")
    implementation("org.jetbrains.kotlin:kotlin-scripting-jvm:2.3.21")
    implementation("org.jetbrains.kotlin:kotlin-scripting-jvm-host:2.3.21")
    implementation("org.jetbrains.kotlin:kotlin-scripting-dependencies:2.3.21")
    implementation("org.slf4j:slf4j-api:2.0.17")

    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.12.2")
    testRuntimeOnly("ch.qos.logback:logback-classic:1.5.18")
}
