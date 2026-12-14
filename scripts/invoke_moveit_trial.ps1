param([Parameter(Mandatory=$true)][uint32]$Seed,
      [Parameter(Mandatory=$true)][string]$OutputDirectory,
      [string]$PlannerPipeline = 'ompl',
      [uint32]$ObstacleCount = 0)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$trialOutput = Join-Path $projectRoot $OutputDirectory
New-Item -ItemType Directory -Force -Path $trialOutput | Out-Null
$env:PYTHONNOUSERSITE = '1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s "$PSScriptRoot/run_dual_isaac.py" --headless --planner moveit --planning-pipeline $PlannerPipeline --seed $Seed --obstacle-count $ObstacleCount --trial-label "MoveIt $PlannerPipeline | seed $Seed | obstacles $ObstacleCount" --output $trialOutput *> "$trialOutput/isaac.log"
exit $LASTEXITCODE
