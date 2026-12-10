import org.jetbrains.compose.desktop.application.dsl.TargetFormat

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

fun resolveRuntimeSubdir(explicitEnvVars: List<String>, subPath: String, markerFile: String): String? {
    for (envKey in explicitEnvVars) {
        val raw = System.getenv(envKey)?.takeIf { it.isNotBlank() } ?: continue
        val f = file(raw)
        if (f.resolve(markerFile).isFile) return f.absolutePath
        if (f.resolve("lib").resolve(markerFile).isFile) return f.resolve("lib").absolutePath
    }
    val localRuntime = when (markerFile) {
        "libtorch.so" -> rootProject.file("runtime/libtorch/lib")
        "aimdo.so" -> rootProject.file("runtime/comfy_aimdo")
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

compose.desktop {
    application {
        mainClass = "ai.quirkyui.app.MainKt"
        jvmArgs("-Xmx3g", "-XX:+UseCompactObjectHeaders", "--enable-native-access=ALL-UNNAMED")
        nativeDistributions {
            targetFormats(TargetFormat.Deb, TargetFormat.AppImage)
            packageName = "QuirkyUI"
            packageVersion = "0.3.0"
            description = "Native Kotlin + Compose/Skia + LibTorch desktop node graph for ComfyUI workflows"
            licenseFile.set(rootProject.file("LICENSE"))
        }
    }
}

val isWindowsHost = System.getProperty("os.name").lowercase().contains("win")

tasks.withType<JavaExec>().configureEach {
    if (name == "run" || name == "runRelease") {
        dependsOn(":buildNative", ":quirky-plugins:installPlugins")
        workingDir = rootProject.projectDir
        jvmArgs("-XX:+UseCompactObjectHeaders", "--enable-native-access=ALL-UNNAMED")
        val nativeDir = rootProject.layout.projectDirectory.dir("native/build").asFile.absolutePath
        val torchMarker = if (isWindowsHost) "torch.dll" else "libtorch.so"
        val aimdoMarker = if (isWindowsHost) "aimdo.dll" else "aimdo.so"
        val torchLibDir = resolveRuntimeSubdir(listOf("QUIRKY_TORCH_LIB", "QUIRKY_TORCH_DIR", "LIBTORCH_HOME", "LIBTORCH"), "torch/lib", torchMarker)
        val aimdoDir = resolveRuntimeSubdir(listOf("QUIRKY_AIMDO_DIR"), "comfy_aimdo", aimdoMarker)
        val kitchenDir = rootProject.file("runtime/comfy_kitchen").takeIf { it.isDirectory }?.absolutePath
        systemProperty("quirky.root.dir", rootProject.projectDir.absolutePath)
        systemProperty("quirky.custom_nodes.dir", rootProject.layout.projectDirectory.dir("custom_nodes").asFile.absolutePath)
        systemProperty("quirky.native.dir", nativeDir)
        if (torchLibDir != null) systemProperty("quirky.torch.lib", torchLibDir)
        if (aimdoDir != null) systemProperty("quirky.aimdo.dir", aimdoDir)
        environment("QUIRKY_ROOT_DIR", rootProject.projectDir.absolutePath)
        if (kitchenDir != null) environment("QUIRKY_KITCHEN_DIR", kitchenDir)
        if (isWindowsHost) {
            environment("PATH", listOfNotNull(
                nativeDir,
                torchLibDir,
                aimdoDir,
                System.getenv("PATH")
            ).joinToString(";"))
        } else {
            environment("LD_LIBRARY_PATH", listOfNotNull(
                nativeDir,
                torchLibDir,
                aimdoDir,
                System.getenv("LD_LIBRARY_PATH")
            ).joinToString(":"))
        }
    }
}

val runtimeFlavor: String = (project.findProperty("runtimeFlavor")?.toString()
    ?: System.getenv("QUIRKY_RUNTIME_FLAVOR")
    ?: "2.10.0+cu128").trim()
val flavorTag: String = runtimeFlavor.substringAfter('+', runtimeFlavor)
val distFolderName = "quirkyui-${project.version}-linux-x86_64-$flavorTag"

val includePlugins: Boolean = (project.findProperty("includePlugins")?.toString() ?: "true").toBoolean()

val stageLinuxDist by tasks.registering(Sync::class) {
    group = "distribution"
    description = "Stages Linux x86_64 QuirkyUI distribution with runtime installer & native rebuild script"
    dependsOn("jar", ":buildNative")
    if (includePlugins) dependsOn(":quirky-plugins:installPlugins")

    val stageDir = layout.buildDirectory.dir("distributions/$distFolderName")
    into(stageDir)

    from(tasks.named("jar")) { into("lib") }
    from(configurations.runtimeClasspath) { into("lib") }
    from(rootProject.layout.projectDirectory.file("native/build/libquirky_native.so")) { into("native") }
    from(rootProject.layout.projectDirectory.file("native/CMakeLists.txt")) { into("native") }
    from(rootProject.layout.projectDirectory.dir("native/src")) { into("native/src") }
    if (includePlugins) {
        from(rootProject.layout.projectDirectory.dir("custom_nodes")) {
            include("*.jar", "*.quirky.kts")
            into("custom_nodes")
        }
    }
    if (rootProject.file("assets/tokenizers").isDirectory) {
        from(rootProject.layout.projectDirectory.dir("assets/tokenizers")) {
            into("assets/tokenizers")
        }
    }
    from(rootProject.layout.projectDirectory.file("scripts/setup-runtime.sh")) {
        into("bin")
        filePermissions { unix("755") }
    }
    from(rootProject.layout.projectDirectory.file("scripts/rebuild-native.sh")) {
        into("bin")
        filePermissions { unix("755") }
    }
    from(rootProject.layout.projectDirectory.file("LICENSE"))
    from(rootProject.layout.projectDirectory.file("THIRD_PARTY_NOTICES.md"))
    from(rootProject.layout.projectDirectory.file("README.md"))

    doLast {
        val root = stageDir.get().asFile
        root.resolve("native/runtime_flavor.txt").writeText("$runtimeFlavor\n")

        val binDir = root.resolve("bin").apply { mkdirs() }
        val launcher = binDir.resolve("quirkyui")
        launcher.writeText(
            """
            #!/usr/bin/env bash
            set -euo pipefail
            APP_DIR="$(cd "$(dirname "${'$'}{BASH_SOURCE[0]}")/.." && pwd)"

            # Detect pure remote UI mode (--connect without --headless): no LibTorch needed!
            IS_CONNECT=0
            IS_HEADLESS=0
            for arg in "${'$'}@"; do
                [[ "${'$'}arg" == "--connect" ]] && IS_CONNECT=1
                [[ "${'$'}arg" == "--headless" ]] && IS_HEADLESS=1
            done

            TORCH_LIB=""
            AIMDO_DIR=""
            KITCHEN_DIR=""

            if [[ "${'$'}IS_CONNECT" -eq 0 || "${'$'}IS_HEADLESS" -eq 1 ]]; then
                # 1. Prioritize QuirkyUI's own installed runtime/ (ABI-matched via bin/setup-runtime.sh)
                if [[ -f "${'$'}APP_DIR/runtime/libtorch/lib/libtorch.so" ]]; then
                    TORCH_LIB="${'$'}APP_DIR/runtime/libtorch/lib"
                elif [[ -n "${'$'}{QUIRKY_TORCH_LIB:-}" && -f "${'$'}{QUIRKY_TORCH_LIB}/libtorch.so" ]]; then
                    TORCH_LIB="${'$'}{QUIRKY_TORCH_LIB}"
                elif [[ -n "${'$'}{QUIRKY_TORCH_DIR:-}" && -f "${'$'}{QUIRKY_TORCH_DIR}/lib/libtorch.so" ]]; then
                    TORCH_LIB="${'$'}{QUIRKY_TORCH_DIR}/lib"
                elif [[ -n "${'$'}{LIBTORCH_HOME:-}" && -f "${'$'}{LIBTORCH_HOME}/lib/libtorch.so" ]]; then
                    TORCH_LIB="${'$'}{LIBTORCH_HOME}/lib"
                fi
                if [[ -z "${'$'}TORCH_LIB" ]] && command -v python3 >/dev/null 2>&1; then
                    PY_TORCH="$(python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))' 2>/dev/null || true)"
                    [[ -n "${'$'}PY_TORCH" && -f "${'$'}PY_TORCH/libtorch.so" ]] && TORCH_LIB="${'$'}PY_TORCH"
                fi
                if [[ -z "${'$'}TORCH_LIB" ]]; then
                    for cand in "${'$'}HOME"/miniconda3/envs/*/lib/python*/site-packages/torch/lib \
                                "${'$'}HOME"/miniforge3/envs/*/lib/python*/site-packages/torch/lib \
                                "${'$'}HOME"/anaconda3/envs/*/lib/python*/site-packages/torch/lib \
                                "${'$'}HOME"/ComfyUI/venv/lib/python*/site-packages/torch/lib \
                                "${'$'}HOME"/libtorch/lib /opt/libtorch/lib /usr/local/libtorch/lib; do
                        if [[ -f "${'$'}cand/libtorch.so" ]]; then
                            TORCH_LIB="${'$'}cand"
                            break
                        fi
                    done
                fi

                if [[ -z "${'$'}TORCH_LIB" ]]; then
                    echo "QuirkyUI: LibTorch (libtorch.so) was not found." >&2
                    echo "" >&2
                    echo "  To install the matching LibTorch + comfy-aimdo + comfy-kitchen runtime:" >&2
                    echo "    ${'$'}APP_DIR/bin/setup-runtime.sh" >&2
                    echo "" >&2
                    echo "  Or run QuirkyUI as a native frontend for an existing ComfyUI server (no LibTorch needed):" >&2
                    echo "    ${'$'}APP_DIR/bin/quirkyui --connect http://127.0.0.1:8188" >&2
                    exit 1
                fi

                # 2. Discover comfy-aimdo (optional VBAR VRAM streaming)
                if [[ -f "${'$'}APP_DIR/runtime/comfy_aimdo/aimdo.so" ]]; then
                    AIMDO_DIR="${'$'}APP_DIR/runtime/comfy_aimdo"
                elif [[ -n "${'$'}{QUIRKY_AIMDO_DIR:-}" && -f "${'$'}{QUIRKY_AIMDO_DIR}/aimdo.so" ]]; then
                    AIMDO_DIR="${'$'}{QUIRKY_AIMDO_DIR}"
                else
                    CAND_AIMDO="$(cd "${'$'}TORCH_LIB/../.." 2>/dev/null && pwd)/comfy_aimdo"
                    [[ -f "${'$'}CAND_AIMDO/aimdo.so" ]] && AIMDO_DIR="${'$'}CAND_AIMDO"
                fi

                # 3. Discover comfy-kitchen (optional INT8 SageAttention kernel)
                if [[ -f "${'$'}APP_DIR/runtime/comfy_kitchen/backends/cuda/_C.abi3.so" ]]; then
                    KITCHEN_DIR="${'$'}APP_DIR/runtime/comfy_kitchen"
                elif [[ -n "${'$'}{QUIRKY_KITCHEN_DIR:-}" ]]; then
                    KITCHEN_DIR="${'$'}{QUIRKY_KITCHEN_DIR}"
                else
                    CAND_KITCHEN="$(cd "${'$'}TORCH_LIB/../.." 2>/dev/null && pwd)/comfy_kitchen"
                    [[ -f "${'$'}CAND_KITCHEN/backends/cuda/_C.abi3.so" ]] && KITCHEN_DIR="${'$'}CAND_KITCHEN"
                fi
            fi

            EXTRA_LD="${'$'}APP_DIR/native"
            [[ -n "${'$'}TORCH_LIB" ]] && EXTRA_LD="${'$'}EXTRA_LD:${'$'}TORCH_LIB"
            [[ -n "${'$'}AIMDO_DIR" ]] && EXTRA_LD="${'$'}EXTRA_LD:${'$'}AIMDO_DIR"
            export LD_LIBRARY_PATH="${'$'}EXTRA_LD:${'$'}{LD_LIBRARY_PATH:-}"
            export QUIRKY_ROOT_DIR="${'$'}APP_DIR"
            [[ -n "${'$'}TORCH_LIB" ]] && export QUIRKY_TORCH_LIB="${'$'}TORCH_LIB"
            [[ -n "${'$'}AIMDO_DIR" ]] && export QUIRKY_AIMDO_DIR="${'$'}AIMDO_DIR"
            [[ -n "${'$'}KITCHEN_DIR" ]] && export QUIRKY_KITCHEN_DIR="${'$'}KITCHEN_DIR"

            JVM_OPTS=("-Xmx3g" "-XX:+UseCompactObjectHeaders" "--enable-native-access=ALL-UNNAMED" "-Dquirky.root.dir=${'$'}APP_DIR" "-Dquirky.custom_nodes.dir=${'$'}APP_DIR/custom_nodes" "-Dquirky.native.dir=${'$'}APP_DIR/native")
            [[ -n "${'$'}TORCH_LIB" ]] && JVM_OPTS+=("-Dquirky.torch.lib=${'$'}TORCH_LIB")
            [[ -n "${'$'}AIMDO_DIR" ]] && JVM_OPTS+=("-Dquirky.aimdo.dir=${'$'}AIMDO_DIR")

            # Locate Java 25+ (or auto-download Eclipse Temurin 25 JRE into runtime/jre/)
            JAVA_BIN=""
            for cand in "${'$'}APP_DIR/runtime/jre/bin/java" "${'$'}{JAVA_HOME:+${'$'}JAVA_HOME/bin/java}" "$(command -v java 2>/dev/null || true)" "/usr/lib/jvm/java-25-openjdk/bin/java" "/usr/lib/jvm/java-25-openjdk-amd64/bin/java"; do
                [[ -n "${'$'}cand" && -x "${'$'}cand" ]] || continue
                JAVA_MAJ="$("${'$'}cand" -version 2>&1 | sed -nE 's/.*version "([0-9]+)(\.[0-9]+)?.*".*/\1/p' | head -n 1)"
                if [[ -n "${'$'}JAVA_MAJ" && "${'$'}JAVA_MAJ" -ge 25 ]]; then
                    JAVA_BIN="${'$'}cand"
                    break
                fi
            done
            if [[ -z "${'$'}JAVA_BIN" ]]; then
                if ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
                    echo "QuirkyUI: Java 25+ is required (install openjdk-25-jre or install curl + tar for auto-download)." >&2
                    exit 1
                fi
                echo "QuirkyUI: Java 25+ not found. Downloading Eclipse Temurin 25 JRE (~50 MB)..." >&2
                TMP_JRE="$(mktemp -d)"
                curl -fL --progress-bar "https://api.adoptium.net/v3/binary/latest/25/ga/linux/x64/jre/hotspot/normal/eclipse" -o "${'$'}TMP_JRE/jre25.tar.gz"
                rm -rf "${'$'}APP_DIR/runtime/jre"
                mkdir -p "${'$'}APP_DIR/runtime/jre"
                tar -xzf "${'$'}TMP_JRE/jre25.tar.gz" --strip-components=1 -C "${'$'}APP_DIR/runtime/jre"
                rm -rf "${'$'}TMP_JRE"
                JAVA_BIN="${'$'}APP_DIR/runtime/jre/bin/java"
                echo "QuirkyUI: Installed Java 25 JRE -> ${'$'}APP_DIR/runtime/jre" >&2
            fi

            exec "${'$'}JAVA_BIN" "${'$'}{JVM_OPTS[@]}" -cp "${'$'}APP_DIR/lib/*" ai.quirkyui.app.MainKt "${'$'}@"
            """.trimIndent() + "\n"
        )
        launcher.setExecutable(true)
    }
}

val packageLinuxTar = tasks.register<Tar>("packageLinuxTar") {
    group = "distribution"
    description = "Builds release archive quirky-app/build/distributions/quirkyui-<version>-linux-x86_64-<flavor>.tar.gz"
    dependsOn(stageLinuxDist)
    archiveBaseName.set("quirkyui")
    archiveVersion.set(project.version.toString())
    archiveClassifier.set("linux-x86_64-$flavorTag")
    archiveExtension.set("tar.gz")
    compression = Compression.GZIP
    destinationDirectory.set(layout.buildDirectory.dir("distributions"))
    from(layout.buildDirectory.dir("distributions")) {
        include("$distFolderName/**")
    }
}

val winDistFolderName = "quirkyui-${project.version}-windows-x86_64-$flavorTag"

val stageWindowsDist = tasks.register<Sync>("stageWindowsDist") {
    group = "distribution"
    description = "Stages Windows x86_64 QuirkyUI distribution with PowerShell runtime installer & quirkyui.bat launcher"
    dependsOn("jar", ":buildNative")
    if (includePlugins) dependsOn(":quirky-plugins:installPlugins")

    val stageDir = layout.buildDirectory.dir("distributions/$winDistFolderName")
    into(stageDir)

    from(tasks.named("jar")) { into("lib") }
    from(configurations.runtimeClasspath) { into("lib") }
    from(rootProject.layout.projectDirectory.file("native/build/quirky_native.dll")) { into("native") }
    from(rootProject.layout.projectDirectory.file("native/CMakeLists.txt")) { into("native") }
    from(rootProject.layout.projectDirectory.dir("native/src")) { into("native/src") }
    if (includePlugins) {
        from(rootProject.layout.projectDirectory.dir("custom_nodes")) {
            include("*.jar", "*.quirky.kts")
            into("custom_nodes")
        }
    }
    if (rootProject.file("assets/tokenizers").isDirectory) {
        from(rootProject.layout.projectDirectory.dir("assets/tokenizers")) {
            into("assets/tokenizers")
        }
    }
    from(rootProject.layout.projectDirectory.file("scripts/setup-runtime.ps1")) { into("bin") }
    from(rootProject.layout.projectDirectory.file("LICENSE"))
    from(rootProject.layout.projectDirectory.file("THIRD_PARTY_NOTICES.md"))
    from(rootProject.layout.projectDirectory.file("README.md"))

    doLast {
        val root = stageDir.get().asFile
        root.resolve("native/runtime_flavor.txt").writeText("$runtimeFlavor\n")

        val binDir = root.resolve("bin").apply { mkdirs() }
        val launcher = binDir.resolve("quirkyui.bat")
        launcher.writeText(
            """
            @echo off
            setlocal EnableDelayedExpansion
            for %%I in ("%~dp0..") do set "APP_DIR=%%~fI"

            set "IS_CONNECT=0"
            set "IS_HEADLESS=0"
            for %%A in (%*) do (
                if "%%~A"=="--connect" set "IS_CONNECT=1"
                if "%%~A"=="--headless" set "IS_HEADLESS=1"
            )

            set "TORCH_LIB="
            if "!IS_CONNECT!"=="0" goto :find_torch
            if "!IS_HEADLESS!"=="1" goto :find_torch
            goto :after_torch

            :find_torch
            if exist "%APP_DIR%\runtime\libtorch\lib\torch.dll" set "TORCH_LIB=%APP_DIR%\runtime\libtorch\lib"
            if not defined TORCH_LIB if defined QUIRKY_TORCH_LIB if exist "%QUIRKY_TORCH_LIB%\torch.dll" set "TORCH_LIB=%QUIRKY_TORCH_LIB%"
            if not defined TORCH_LIB if defined QUIRKY_TORCH_DIR if exist "%QUIRKY_TORCH_DIR%\lib\torch.dll" set "TORCH_LIB=%QUIRKY_TORCH_DIR%\lib"
            if not defined TORCH_LIB if defined LIBTORCH_HOME if exist "%LIBTORCH_HOME%\lib\torch.dll" set "TORCH_LIB=%LIBTORCH_HOME%\lib"
            if not defined TORCH_LIB (
                echo QuirkyUI: LibTorch ^(torch.dll^) was not found. 1>&2
                echo. 1>&2
                echo   To install the matching Windows LibTorch + Java 25 runtime: 1>&2
                echo     powershell -ExecutionPolicy Bypass -File "%APP_DIR%\bin\setup-runtime.ps1" 1>&2
                echo. 1>&2
                echo   Or run QuirkyUI as a native frontend for an existing ComfyUI server ^(no LibTorch needed^): 1>&2
                echo     "%APP_DIR%\bin\quirkyui.bat" --connect http://127.0.0.1:8188 1>&2
                exit /b 1
            )

            :after_torch
            set "PATH=%APP_DIR%\native;!TORCH_LIB!;%PATH%"
            set "QUIRKY_ROOT_DIR=%APP_DIR%"
            if defined TORCH_LIB set "QUIRKY_TORCH_LIB=!TORCH_LIB!"

            set "JAVA_BIN="
            if exist "%APP_DIR%\runtime\jre\bin\java.exe" set "JAVA_BIN=%APP_DIR%\runtime\jre\bin\java.exe"
            if not defined JAVA_BIN if defined JAVA_HOME if exist "%JAVA_HOME%\bin\java.exe" set "JAVA_BIN=%JAVA_HOME%\bin\java.exe"
            if not defined JAVA_BIN (
                for /f "delims=" %%J in ('where java 2^>nul') do (
                    if not defined JAVA_BIN set "JAVA_BIN=%%J"
                )
            )
            if not defined JAVA_BIN (
                echo QuirkyUI: Java 25+ not found. Run setup-runtime.ps1 to install Eclipse Temurin 25 JRE: 1>&2
                echo   powershell -ExecutionPolicy Bypass -File "%APP_DIR%\bin\setup-runtime.ps1" 1>&2
                exit /b 1
            )

            set "TORCH_PROP="
            if defined TORCH_LIB set "TORCH_PROP=-Dquirky.torch.lib=!TORCH_LIB!"

            "!JAVA_BIN!" -Xmx3g -XX:+UseCompactObjectHeaders --enable-native-access=ALL-UNNAMED "-Dquirky.root.dir=%APP_DIR%" "-Dquirky.custom_nodes.dir=%APP_DIR%\custom_nodes" "-Dquirky.native.dir=%APP_DIR%\native" !TORCH_PROP! -cp "%APP_DIR%\lib\*" ai.quirkyui.app.MainKt %*
            """.trimIndent().replace("\n", "\r\n") + "\r\n"
        )
    }
}

val packageWindowsZip = tasks.register<Zip>("packageWindowsZip") {
    group = "distribution"
    description = "Builds release archive quirky-app/build/distributions/quirkyui-<version>-windows-x86_64-<flavor>.zip"
    dependsOn(stageWindowsDist)
    archiveBaseName.set("quirkyui")
    archiveVersion.set(project.version.toString())
    archiveClassifier.set("windows-x86_64-$flavorTag")
    archiveExtension.set("zip")
    destinationDirectory.set(layout.buildDirectory.dir("distributions"))
    from(layout.buildDirectory.dir("distributions")) {
        include("$winDistFolderName/**")
    }
}
