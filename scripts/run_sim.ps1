param(
    [string]$IsaacRoot = 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64',
    [switch]$Headless,
    [switch]$PerceptionOnly,
    [switch]$KeepOpen,
    [switch]$RecordVideo
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath "$IsaacRoot/python.bat")) { throw "Isaac Sim runtime missing: $IsaacRoot" }
$versionText = Get-Content -LiteralPath "$IsaacRoot/VERSION" -Raw
if ($versionText -notmatch '^6\.0\.1') { throw "Expected Isaac Sim 6.0.1, found $versionText" }
& python "$projectRoot/scripts/start_sdk_service.py"
if ($LASTEXITCODE -ne 0) { throw 'WSL SDK service is unavailable' }
# Isolate Isaac's NumPy from packages in the Windows user site.
$previousNoUserSite = $env:PYTHONNOUSERSITE
try {
    $env:PYTHONNOUSERSITE = '1'
    $simArguments = @('-s', "$projectRoot/scripts/run_isaac.py")
    if ($Headless) { $simArguments += '--headless' }
    if ($PerceptionOnly) { $simArguments += '--perception-only' }
    if ($KeepOpen) { $simArguments += '--keep-open' }
    if ($RecordVideo) { $simArguments += '--record-video' }
    & "$IsaacRoot/python.bat" @simArguments
    if ($LASTEXITCODE -ne 0) { throw "Simulation failed with exit code $LASTEXITCODE" }
} finally {
    $env:PYTHONNOUSERSITE = $previousNoUserSite
}
