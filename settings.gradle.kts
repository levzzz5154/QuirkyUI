pluginManagement {
    repositories {
        gradlePluginPortal()
        mavenCentral()
        google()
    }
    plugins {
        kotlin("jvm") version "2.3.21"
        kotlin("plugin.serialization") version "2.3.21"
        kotlin("plugin.compose") version "2.3.21"
        id("org.jetbrains.compose") version "1.8.2"
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.PREFER_PROJECT)
    repositories {
        mavenCentral()
        google()
        maven("https://maven.pkg.jetbrains.space/public/p/compose/dev")
    }
}

rootProject.name = "quirkyui"

include(
    ":quirky-torch",
    ":quirky-core",
    ":quirky-models",
    ":quirky-nodes",
    ":quirky-server",
    ":quirky-ui",
    ":quirky-app",
    ":quirky-plugins",
)
