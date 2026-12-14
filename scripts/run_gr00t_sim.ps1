param(
    [string]$Output = 'H:/nvidia/t701-gr00t',
    [string]$IsaacRoot = 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64',
    [ValidateSet('Collect', 'Expert', 'Policy')][string]$Mode = 'Collect',
    [int]$Episodes,
    [int]$PolicyPort = 18707,
    [ValidateSet('enforce', 'observe')][string]$PolicyCollisionGuard = 'enforce'
)
$ErrorActionPreference = 'Stop'
if (-not $Episodes) { $Episodes = if ($Mode -eq 'Collect') { 100 } else { 20 } }
if ($Episodes -lt 1) { throw 'Episodes must be positive' }
$python = (Get-Command python).Source
$runtime = Join-Path $IsaacRoot 'python.bat'
if (-not (Test-Path -LiteralPath $runtime)) { throw "Missing Isaac Sim runtime $runtime" }
& $python "$PSScriptRoot/start_sdk_service.py"
if ($LASTEXITCODE) { throw "SDK startup failed [$LASTEXITCODE]" }
$seed = if ($Mode -eq 'Collect') { 20261208 } else { 20361208 }
$name = $Mode.ToLowerInvariant()
$runDir = Join-Path $Output $name
$dataset = Join-Path $Output 'lerobot-t701'
$null = New-Item -ItemType Directory -Force -Path $Output
$previousNoUserSite = $env:PYTHONNOUSERSITE
try {
    $env:PYTHONNOUSERSITE = '1'
    & $runtime -s "$PSScriptRoot/run_dual_isaac.py" --headless --planner direct --planning-pipeline cumotion --gr00t-mode $name --seed $seed --episodes $Episodes --output $runDir --policy-port $PolicyPort --policy-collision-guard $PolicyCollisionGuard
    if ($LASTEXITCODE) { throw "Isaac Sim failed [$LASTEXITCODE]" }
} finally {
    $env:PYTHONNOUSERSITE = $previousNoUserSite
}
if ($Mode -eq 'Collect' -and -not (Test-Path -LiteralPath $dataset)) {
    & $python "$PSScriptRoot/export_gr00t_dataset.py" $runDir $dataset --expected-episodes $Episodes
    if ($LASTEXITCODE) { throw "LeRobot export failed [$LASTEXITCODE]" }
}
