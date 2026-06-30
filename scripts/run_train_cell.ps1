# Train one (config, seed) cell on the local machine.
# This is the script a group member runs after being assigned a cell from
# docs/training_assignments.md.
#
# Usage:
#     pwsh scripts/run_train_cell.ps1 -Config C2 -Seed 1
#     pwsh scripts/run_train_cell.ps1 -Config C3 -Seed 0 -Device cuda:0
#     pwsh scripts/run_train_cell.ps1 -Config C2 -Seed 1 -Resume       # resume from last.pt
#     pwsh scripts/run_train_cell.ps1 -Config C3 -Seed 0 -Prerestored  # fast path
#       (requires `python -m src.data.precompute_mprnet` to have been run first)
#
# The script:
#   1. Verifies LPR_DATA_ROOT is reachable.
#   2. Sets CUBLAS_WORKSPACE_CONFIG=:4096:8 (required for determinism with cuBLAS).
#   3. Snapshots the cell config (config + git SHA + pip freeze) into runs/.
#   4. Calls src.train.train_yolo, which produces runs/{config}_seed{seed}/.
#
# When training finishes, zip the entire runs/{config}_seed{seed}/ directory
# and upload it back to the project lead.

param(
    [Parameter(Mandatory=$true)] [ValidateSet("C1","C2","C3","C4")] [string]$Config,
    [Parameter(Mandatory=$true)] [ValidateSet(0,1,2)] [int]$Seed,
    [string]$Device,
    [int]$Epochs,
    [int]$Batch,
    [string]$MprnetWeights,
    [switch]$Resume,
    [switch]$Prerestored
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."

# Determinism cuBLAS workspace
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"

# Sanity-check data root is reachable
$dataRoot = if ($env:LPR_DATA_ROOT) { $env:LPR_DATA_ROOT } else { "$PSScriptRoot\..\data" }
$resolvedRoot = (Resolve-Path -ErrorAction SilentlyContinue $dataRoot)
if (-not $resolvedRoot) {
    Write-Error "LPR_DATA_ROOT '$dataRoot' is unreachable. Edit your .env file to point at the data folder."
    exit 1
}
Write-Host "[run-cell] config=$Config seed=$Seed data_root=$resolvedRoot"

$pyArgs = @("--config", $Config, "--seed", $Seed)
if ($Device)         { $pyArgs += "--device";         $pyArgs += $Device }
if ($Epochs)         { $pyArgs += "--epochs";         $pyArgs += $Epochs }
if ($Batch)          { $pyArgs += "--batch";          $pyArgs += $Batch }
if ($MprnetWeights)  { $pyArgs += "--mprnet-weights"; $pyArgs += $MprnetWeights }
if ($Resume)         { $pyArgs += "--resume" }
if ($Prerestored)    { $pyArgs += "--prerestored" }

python -m src.train.train_yolo @pyArgs

if ($LASTEXITCODE -ne 0) {
    Write-Error "[run-cell] training failed with exit $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "[run-cell] DONE. Zip the runs directory and upload it back:"
Write-Host "    Compress-Archive -Path runs/${Config}_seed${Seed} -DestinationPath ${Config}_seed${Seed}.zip"
