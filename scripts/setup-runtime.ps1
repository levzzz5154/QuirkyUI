<#
.SYNOPSIS
Installs the QuirkyUI Windows x64 runtime (Java 25 JRE + official LibTorch) into ./runtime/.

.EXAMPLE
.\bin\setup-runtime.ps1
.\bin\setup-runtime.ps1 -Flavor cpu
.\bin\setup-runtime.ps1 -Flavor 2.10.0+cu128 -Force
#>
param(
    [string]$Flavor = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AppDir = Split-Path -Parent $ScriptDir
$RuntimeDir = Join-Path $AppDir "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

function Get-JavaMajor([string]$JavaExe) {
    if (-not $JavaExe -or -not (Test-Path $JavaExe)) { return 0 }
    try {
        $out = & $JavaExe -version 2>&1 | Select-Object -First 1
        if ($out -match 'version "(\d+)') {
            return [int]$Matches[1]
        }
    } catch {}
    return 0
}

function Find-Java25 {
    $candidates = @(
        (Join-Path $RuntimeDir "jre\bin\java.exe")
    )
    if ($env:JAVA_HOME) { $candidates += (Join-Path $env:JAVA_HOME "bin\java.exe") }
    $cmd = Get-Command java -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }

    foreach ($c in $candidates) {
        if ((Get-JavaMajor $c) -ge 25) { return $c }
    }
    return $null
}

# 1. Determine LibTorch flavor
if (-not $Flavor) {
    $flavorFile = Join-Path $AppDir "native\runtime_flavor.txt"
    if (Test-Path $flavorFile) {
        $Flavor = (Get-Content $flavorFile -Raw).Trim()
    }
}
if (-not $Flavor) {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $Flavor = "2.10.0+cu128"
    } else {
        $Flavor = "2.10.0+cpu"
    }
}
switch ($Flavor) {
    "cu128" { $Flavor = "2.10.0+cu128" }
    "cu126" { $Flavor = "2.7.1+cu126" }
    "cpu"   { $Flavor = "2.10.0+cpu" }
}

Write-Host "============================================================"
Write-Host "  QuirkyUI Windows Runtime Setup"
Write-Host "  Target directory : $RuntimeDir"
Write-Host "  LibTorch flavor  : $Flavor"
Write-Host "============================================================"

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("quirkyui-setup-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    # 1. Ensure Java 25+ JRE
    $JavaBin = Find-Java25
    if ($JavaBin -and -not $Force) {
        Write-Host "[1/2] Java 25+ already available: $JavaBin"
    } else {
        $JreUrl = "https://api.adoptium.net/v3/binary/latest/25/ga/windows/x64/jre/hotspot/normal/eclipse"
        $JreZip = Join-Path $TmpDir "jre25.zip"
        Write-Host "[1/2] Downloading Eclipse Temurin 25 JRE for Windows x64..."
        Invoke-WebRequest -Uri $JreUrl -OutFile $JreZip -UseBasicParsing
        $JreExtract = Join-Path $TmpDir "jre_extract"
        Expand-Archive -Path $JreZip -DestinationPath $JreExtract -Force
        $JreDest = Join-Path $RuntimeDir "jre"
        if (Test-Path $JreDest) { Remove-Item -Recurse -Force $JreDest }
        $Inner = Get-ChildItem -Path $JreExtract -Directory | Select-Object -First 1
        Move-Item -Path $Inner.FullName -Destination $JreDest
        $JavaBin = Join-Path $JreDest "bin\java.exe"
        Write-Host "      Installed Java 25 JRE -> $JreDest"
    }

    # 2. Install LibTorch
    $TorchDll = Join-Path $RuntimeDir "libtorch\lib\torch.dll"
    if ((Test-Path $TorchDll) -and -not $Force) {
        Write-Host "[2/2] LibTorch already installed at $RuntimeDir\libtorch (use -Force to reinstall)"
    } else {
        $parts = $Flavor.Split("+")
        $ver = $parts[0]
        $tag = $parts[1]
        $TorchUrl = "https://download.pytorch.org/libtorch/$tag/libtorch-win-shared-with-deps-$ver%2B$tag.zip"
        $TorchZip = Join-Path $TmpDir "libtorch.zip"
        Write-Host "[2/2] Downloading official Windows LibTorch ($Flavor)..."
        Write-Host "      $TorchUrl"
        Invoke-WebRequest -Uri $TorchUrl -OutFile $TorchZip -UseBasicParsing
        $TorchDest = Join-Path $RuntimeDir "libtorch"
        if (Test-Path $TorchDest) { Remove-Item -Recurse -Force $TorchDest }
        Write-Host "      Extracting LibTorch to $TorchDest ..."
        Expand-Archive -Path $TorchZip -DestinationPath $RuntimeDir -Force
        Set-Content -Path (Join-Path $TorchDest ".quirky_flavor") -Value $Flavor
        Write-Host "      Installed LibTorch -> $TorchDest"
    }
} finally {
    if (Test-Path $TmpDir) { Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue }
}

Write-Host ""
Write-Host "Setup complete! Launch QuirkyUI with:"
Write-Host "  $AppDir\bin\quirkyui.bat"
