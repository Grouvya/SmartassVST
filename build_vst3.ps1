<#
.SYNOPSIS
    Builds AI AutoPan (Electronic Mix Engine) VST3, Standalone app, and Windows .exe Installer.
.DESCRIPTION
    Requires Visual Studio 2022 Build Tools (Desktop development with C++) and Inno Setup 6.
    Install Build Tools once from an Administrator PowerShell:
      winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
#>
param(
    [switch]$InstallToSystemVST3,
    [switch]$InstallDemoToSystemVST3,
    [switch]$SkipInstaller,
    [string]$SignCertThumbprint = "",
    [string]$SignPfxPath = "",
    [string]$SignPfxPassword = "",
    [string]$TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = 'Stop'
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

$projDir = $PSScriptRoot
$buildDir = Join-Path $projDir "build_msvc"
$cmakeText = Get-Content (Join-Path $projDir "CMakeLists.txt") -Raw
if ($cmakeText -notmatch '(?m)^project\(AIAutoPanVST\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?)(?=\s|\))') {
    throw "Could not read the project version from CMakeLists.txt."
}
$appVersion = $Matches[1]

$cacheFile = Join-Path $buildDir "CMakeCache.txt"
if (Test-Path $cacheFile) {
    $cacheText = Get-Content $cacheFile -Raw
    $expectedSrc = ($projDir -replace '\\', '/')
    if ($cacheText -notmatch [regex]::Escape("AIAutoPanVST_SOURCE_DIR:STATIC=$expectedSrc")) {
        throw "The build_msvc cache belongs to another source directory. Use a clean build directory after preserving or removing the existing build_msvc yourself."
    }
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    Write-Error "Visual Studio 2022 Build Tools (C++ workload) not found. Install it from an Admin PowerShell:`n  winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override `"--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`""
    exit 1
}

$cmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
if ($cmakeCommand) {
    $cmakeExe = $cmakeCommand.Source
} else {
    $vsInstallPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or -not $vsInstallPath) {
        throw "Visual Studio C++ Build Tools installation was not found."
    }
    $cmakeExe = Join-Path $vsInstallPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (-not (Test-Path -LiteralPath $cmakeExe -PathType Leaf)) {
        throw "CMake was not found on PATH or in Visual Studio Build Tools."
    }
}

$iscc = $null
if (-not $SkipInstaller) {
    $isccCommand = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($isccCommand) {
        $iscc = $isccCommand.Source
    } else {
        $isccCandidates = @(
            "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
            "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
            "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
        )
        $iscc = $isccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    }
    if (-not $iscc) {
        throw "Inno Setup 6 (ISCC.exe) was not found. Install it before building the installers."
    }
}

Write-Host "1/4 Configuring Smartass VST (Full) with Visual Studio 2022..." -ForegroundColor Cyan
& $cmakeExe -S $projDir -B $buildDir -G "Visual Studio 17 2022" -A x64 -DSMARTASS_BUILD_DEMO_TARGET=OFF
if ($LASTEXITCODE -ne 0) {
    throw "CMake configuration failed with exit code $LASTEXITCODE."
}

Write-Host "2/4 Building Release Full + Demo VST3, Standalone, and Electronic AI Tests..." -ForegroundColor Cyan
& $cmakeExe --build $buildDir --config Release --parallel
if ($LASTEXITCODE -ne 0) {
    Write-Error "Build failed with exit code $LASTEXITCODE!"
    exit $LASTEXITCODE
}

$testExe = Join-Path $buildDir "Release\AIAutoPanTests.exe"
if (Test-Path $testExe) {
    Write-Host "`n3/4 Running Electronic AI Classifier & Multi-Track Solver Tests..." -ForegroundColor Cyan
    & $testExe
    if ($LASTEXITCODE -ne 0) {
        Write-Error "AI Solver Tests failed with exit code $LASTEXITCODE!"
        exit $LASTEXITCODE
    }
}

$telemetryTestExe = Join-Path $buildDir "Release\AutoMixTelemetryTests.exe"
if (-not (Test-Path -LiteralPath $telemetryTestExe -PathType Leaf)) {
    throw "AutoMix telemetry and transport tests are missing: $telemetryTestExe"
}
Write-Host "`nRunning AutoMix telemetry and transport tests..." -ForegroundColor Cyan
& $telemetryTestExe
if ($LASTEXITCODE -ne 0) {
    throw "AutoMix telemetry and transport tests failed with exit code $LASTEXITCODE."
}

foreach ($extraTest in @("InputFuzzTests.exe", "MixIntelligenceTests.exe", "GoldenMixTests.exe")) {
    $extraTestExe = Join-Path $buildDir "Release\$extraTest"
    if (Test-Path -LiteralPath $extraTestExe -PathType Leaf) {
        Write-Host "`nRunning $extraTest..." -ForegroundColor Cyan
        & $extraTestExe
        if ($LASTEXITCODE -ne 0) {
            throw "$extraTest failed with exit code $LASTEXITCODE."
        }
    }
}

$vst3Path = Join-Path $buildDir "AIAutoPanVST_artefacts\Release\VST3\Smartass VST.vst3"
$standalonePath = Join-Path $buildDir "AIAutoPanVST_artefacts\Release\Standalone\Smartass VST.exe"
$demoVst3Path = Join-Path $buildDir "AIAutoPanVSTDemo_artefacts\Release\VST3\Smartass VST Demo.vst3"
$demoStandalonePath = Join-Path $buildDir "AIAutoPanVSTDemo_artefacts\Release\Standalone\Smartass VST Demo.exe"
$keygenPath = Join-Path $buildDir "Release\SmartassKeygen.exe"
$keygenGuiPath = Join-Path $buildDir "Release\SmartassKeygenGUI.exe"

$hostedTestExe = Join-Path $buildDir "Release\HostedVst3Tests.exe"
if ((Test-Path -LiteralPath $hostedTestExe -PathType Leaf) -and (Test-Path $vst3Path)) {
    Write-Host "`nRunning HostedVst3Tests (Full + Demo)..." -ForegroundColor Cyan
    & $hostedTestExe $vst3Path
    if ($LASTEXITCODE -ne 0) {
        throw "HostedVst3Tests (Full) failed with exit code $LASTEXITCODE."
    }
    if (Test-Path $demoVst3Path) {
        & $hostedTestExe $demoVst3Path
        if ($LASTEXITCODE -ne 0) {
            throw "HostedVst3Tests (Demo) failed with exit code $LASTEXITCODE."
        }
    }
}

# Optional external Tracktion pluginval check if installed on system PATH
$pluginval = Get-Command "pluginval.exe" -ErrorAction SilentlyContinue
if ($pluginval -and (Test-Path $vst3Path)) {
    Write-Host "`nRunning external pluginval strictness validation..." -ForegroundColor Cyan
    & $pluginval.Source --strictness-level 5 --validate-in-process $vst3Path
    if ($LASTEXITCODE -ne 0) {
        Write-Error "pluginval validation failed with exit code $LASTEXITCODE!"
        exit $LASTEXITCODE
    }
}

Write-Host "`nBuild artifacts ready:" -ForegroundColor Green
Write-Host "  Full VST3 Plugin : $vst3Path"
Write-Host "  Full Standalone  : $standalonePath"
Write-Host "  Demo VST3 Plugin : $demoVst3Path"
Write-Host "  Demo Standalone  : $demoStandalonePath"
Write-Host "  Private Keygen CLI : $keygenPath"
Write-Host "  Private Keygen GUI : $keygenGuiPath"

function Invoke-AuthenticodeSign {
    param([string[]]$FilesToSign)
    if ([string]::IsNullOrWhiteSpace($SignCertThumbprint) -and [string]::IsNullOrWhiteSpace($SignPfxPath)) {
        return
    }
    $signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $signtool) {
        Write-Warning "signtool.exe not found in Windows 10/11 SDK; skipping Authenticode signing."
        return
    }
    foreach ($f in $FilesToSign) {
        if (-not (Test-Path $f)) { continue }
        Write-Host "Authenticode signing: $f" -ForegroundColor Cyan
        if (-not [string]::IsNullOrWhiteSpace($SignPfxPath)) {
            $argsList = @("sign", "/fd", "SHA256", "/tr", $TimestampUrl, "/td", "SHA256", "/f", $SignPfxPath)
            if (-not [string]::IsNullOrWhiteSpace($SignPfxPassword)) { $argsList += @("/p", $SignPfxPassword) }
            $argsList += $f
            & $signtool.FullName @argsList
        } else {
            & $signtool.FullName sign /fd SHA256 /tr $TimestampUrl /td SHA256 /sha1 $SignCertThumbprint $f
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Authenticode signing failed for $f (exit code $LASTEXITCODE)"
            exit $LASTEXITCODE
        }
    }
}

if (-not $SkipInstaller) {
    $releaseBinaries = @(
        (Join-Path $vst3Path "Contents\x86_64-win\Smartass VST.vst3"),
        $standalonePath
    )
    foreach ($binary in $releaseBinaries) {
        if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) {
            throw "Required release binary is missing: $binary"
        }
        $binaryVersion = (Get-Item -LiteralPath $binary).VersionInfo.FileVersion
        $matchesPaddedVersion = $appVersion.Split('.').Length -eq 3 -and $binaryVersion -eq "$appVersion.0"
        if ($binaryVersion -ne $appVersion -and -not $matchesPaddedVersion) {
            throw "Release binary version '$binaryVersion' does not match project version '$appVersion': $binary"
        }
    }

}

Invoke-AuthenticodeSign @(
    (Join-Path $vst3Path "Contents\x86_64-win\Smartass VST.vst3"),
    $standalonePath
)

if (-not $SkipInstaller) {
    Write-Host "`n4/4 Building Windows EXE Installer (Full) with Inno Setup..." -ForegroundColor Cyan
    $issFull = Join-Path $projDir "Installer\AIAutoPanSetup.iss"
    & $iscc "/DMyAppVersion=$appVersion" $issFull
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Full Installer compilation failed with exit code $LASTEXITCODE!"
        exit $LASTEXITCODE
    }
    Invoke-AuthenticodeSign @(
        (Join-Path $projDir "dist\SmartassVST_Setup_v$appVersion.exe")
    )
    Write-Host "`nInstallers created in: $(Join-Path $projDir 'dist')" -ForegroundColor Green
}

if ($InstallToSystemVST3 -and (Test-Path $vst3Path)) {
    $dest = "C:\Program Files\Common Files\VST3\Smartass VST.vst3"
    Write-Host "`nCopying Full VST3 to $dest ..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Copy-Item -Path (Join-Path $vst3Path "*") -Destination $dest -Recurse -Force
    Write-Host "Installed Full VST3 to system VST3 folder!" -ForegroundColor Green
}

if ($InstallDemoToSystemVST3 -and (Test-Path $demoVst3Path)) {
    $demoDest = "C:\Program Files\Common Files\VST3\Smartass VST Demo.vst3"
    Write-Host "`nCopying 14-Day Demo VST3 to $demoDest ..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $demoDest | Out-Null
    Copy-Item -Path (Join-Path $demoVst3Path "*") -Destination $demoDest -Recurse -Force
    Write-Host "Installed 14-Day Demo VST3 to system VST3 folder!" -ForegroundColor Green
}
