param([Parameter(Mandatory=$true)][uint32]$Seed,
      [Parameter(Mandatory=$true)][string]$OutputDirectory,
      [uint32]$ObstacleCount = 3)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$trialOutput=Join-Path $projectRoot $OutputDirectory
New-Item -ItemType Directory -Force -Path $trialOutput | Out-Null
$env:PYTHONNOUSERSITE='1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s "$PSScriptRoot/run_dual_isaac.py" --headless --planner direct --planning-pipeline cumotion --seed $Seed --obstacle-count $ObstacleCount --trial-label "DIRECT cuMotion | seed $Seed" --output $trialOutput *> "$trialOutput/isaac.log"
exit $LASTEXITCODE
