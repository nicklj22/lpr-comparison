# Run end-to-end eval for ALL of seed 1 (C1-C4, all 6 subsets) on THIS machine.
#
#   pwsh scripts/run_eval_seed1.ps1 -Device cuda:0
#
# Uses the ALREADY-finetuned recognizers at runs/lprnet_ft_C{N}_seed1/weights/best.pt
# and does NOT re-finetune. (run_cell_pipeline.ps1 always re-runs finetune in its
# step 2, even with -SkipTrain — that would OVERWRITE the seed-1 finetune weights we
# just produced. Use THIS script for eval-only.)
#
# Writes results/cells/C{N}_seed1_{subset}.csv (+ summary.json). C3/C4 run MPRNet
# live and are the long ones; -TileBatch 8 is safe on 8 GB (output-inert).
param(
    [string]$Device = "cuda:0",
    [int]$TileBatch = 8,
    [string[]]$Configs = @("C1","C2","C3","C4")
)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:PYTHONUTF8 = "1"

foreach ($C in $Configs) {
    $det = "runs/${C}_seed1/weights/best.pt"
    $lpr = "runs/lprnet_ft_${C}_seed1/weights/best.pt"
    if (-not (Test-Path $det)) { Write-Error "missing detector $det"; exit 1 }
    if (-not (Test-Path $lpr)) { Write-Error "missing recognizer $lpr"; exit 1 }
    Write-Host "======================================================================"
    Write-Host "[eval] ${C}_seed1  device=$Device  tile_batch=$TileBatch"
    Write-Host "======================================================================"
    python -m src.eval.e2e_eval `
        --config $C --seed 1 `
        --detector $det --lprnet $lpr `
        --device $Device --tile-batch $TileBatch
    if ($LASTEXITCODE -ne 0) { Write-Error "[eval] $C failed ($LASTEXITCODE)"; exit $LASTEXITCODE }
}

Write-Host ""
Write-Host "[eval] DONE seed1. Results: results/cells/C*_seed1_*.csv"
