# Train LPRNet on the labeled plate-crop dataset (one seed at a time).
# Same shape as run_train_cell.ps1 but for LPRNet instead of YOLO.
#
# Usage:
#     pwsh scripts/run_lprnet_cell.ps1 -Seed 0
#     pwsh scripts/run_lprnet_cell.ps1 -Seed 1 -Device cuda:0

param(
    [Parameter(Mandatory=$true)] [ValidateSet(0,1,2)] [int]$Seed,
    [string]$Device,
    [int]$Epochs,
    [int]$Batch
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."

$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"

$pyArgs = @("--seed", $Seed)
if ($Device) { $pyArgs += "--device"; $pyArgs += $Device }
if ($Epochs) { $pyArgs += "--epochs"; $pyArgs += $Epochs }
if ($Batch)  { $pyArgs += "--batch";  $pyArgs += $Batch }

python -m src.train.train_lprnet @pyArgs

if ($LASTEXITCODE -ne 0) {
    Write-Error "[run-lprnet] training failed with exit $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "[run-lprnet] DONE. Zip and upload runs/lprnet_seed${Seed}/."
