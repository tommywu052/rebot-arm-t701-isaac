$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$archive = Join-Path $projectRoot 'external/cumotion-standalone/cumotion-1.1.0-cuda13.0-windows-x86_64.zip'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $archive) | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -Uri 'https://github.com/nvidia-isaac/cumotion/releases/download/v1.1.0/cumotion-1.1.0-cuda13.0-windows-x86_64.zip' -OutFile $archive
}
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne '777c39c6006203aa94807c2358fddf04bf04b23d0c029b24a66e0432fe5a6183') {
    throw 'cuMotion release archive hash mismatch'
}
$destination = Join-Path $projectRoot 'external/cumotion-standalone/v1.1.0'
if (-not (Test-Path -LiteralPath $destination)) { Expand-Archive -LiteralPath $archive -DestinationPath $destination }
$taskPython = Join-Path $projectRoot 'outputs/envs/cumotion/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { python -m venv outputs/envs/cumotion }
& $taskPython -m pip install 'external/cumotion-standalone/v1.1.0/cumotion-1.1.0-cuda13.0-windows-x86_64/python_wheels/cumotion-1.1.0-cp312-cp312-win_amd64.whl' pyyaml trimesh scipy
if ($LASTEXITCODE -ne 0) { throw 'cuMotion dependency installation failed' }
& $taskPython scripts/prepare_cumotion.py
if ($LASTEXITCODE -ne 0) { throw 'T701 cuMotion assets failed validation' }
