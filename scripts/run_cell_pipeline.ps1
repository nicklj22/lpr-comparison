# Run the FULL pipeline for one (config, seed) cell with a single command:
#   detector training  ->  per-config LPRNet finetune  ->  e2e eval
#
# Use this when you want to "fire one command and wait for the final result" for
# a cell. Each stage still runs as its own process; this just chains them so you
# don't have to babysit the handoffs.
#
# Usage:
#   pwsh scripts/run_cell_pipeline.ps1 -Config C3 -Seed 0 -Device cuda:0 -Prerestored
#   pwsh scripts/run_cell_pipeline.ps1 -Config C2 -Seed 1 -Device cuda:0
#   pwsh scripts/run_cell_pipeline.ps1 -Config C3 -Seed 0 -SkipTrain   # detector already trained
#   (-TileBatch defaults to 8 — required for C3/C4 on the 8 GB GPU; inert for C1/C2)
#
# Prereqs:
#   - Base LPRNet trained: runs/lprnet_seed<Seed>/weights/best.pt
#     (override with -BaseLprnet if you trained a single shared base, e.g. seed0)
#   - C3/C4: data/processed_mprestored/ present (precompute) OR
#     checkpoints/mprnet_deblur.pth present (live MPRNet fallback).
#
# Outputs:
#   runs/<Config>_seed<Seed>/                     detector
#   runs/lprnet_ft_<Config>_seed<Seed>/           fine-tuned recognizer
#   results/cells/<Config>_seed<Seed>_<subset>.csv  eval (all 6 subsets)

param(
    [Parameter(Mandatory=$true)] [ValidateSet("C1","C2","C3","C4")] [string]$Config,
    [Parameter(Mandatory=$true)] [ValidateSet(0,1,2)] [int]$Seed,
    [string]$Device,
    [string]$BaseLprnet,
    [string]$MprnetWeights,
    [int]$Epochs,
    [int]$Batch,
    # MPRNet tiles per GPU batch for the finetune + eval stages (C3/C4 only;
    # inert for C1/C2). Default 8: the e2e_eval/finetune default of 16
    # margin-OOMs on large full-res images on an 8 GB GPU. Output-inert —
    # tiles are feathered after independent forwards.
    [int]$TileBatch = 8,
    [switch]$Prerestored,
    [switch]$SkipTrain
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
# Force UTF-8 stdout so the scripts' non-ASCII log chars (e.g. the → in finetune)
# don't crash with UnicodeEncodeError when output is redirected/captured on Windows
# (cp1252 fallback can't encode them).
$env:PYTHONUTF8 = "1"

$detWeights = "runs/${Config}_seed${Seed}/weights/best.pt"
if (-not $BaseLprnet) { $BaseLprnet = "runs/lprnet_seed${Seed}/weights/best.pt" }
$ftWeights  = "runs/lprnet_ft_${Config}_seed${Seed}/weights/best.pt"

Write-Host "========================================================================"
Write-Host "[pipeline] cell=${Config}_seed${Seed}  device=$Device"
Write-Host "[pipeline]   detector  -> $detWeights"
Write-Host "[pipeline]   base lpr  -> $BaseLprnet"
Write-Host "[pipeline]   ft lpr    -> $ftWeights"
Write-Host "========================================================================"

# ── 1. Detector training ────────────────────────────────────────────────────
if ($SkipTrain) {
    Write-Host "[pipeline] (1/3) -SkipTrain set; using existing $detWeights"
    if (-not (Test-Path $detWeights)) {
        Write-Error "[pipeline] $detWeights not found but -SkipTrain set. Remove -SkipTrain to train it."
        exit 1
    }
} else {
    Write-Host "[pipeline] (1/3) training detector ${Config}_seed${Seed} ..."
    $trainArgs = @("-Config", $Config, "-Seed", $Seed)
    if ($Device)        { $trainArgs += "-Device";        $trainArgs += $Device }
    if ($Epochs)        { $trainArgs += "-Epochs";        $trainArgs += $Epochs }
    if ($Batch)         { $trainArgs += "-Batch";         $trainArgs += $Batch }
    if ($MprnetWeights) { $trainArgs += "-MprnetWeights"; $trainArgs += $MprnetWeights }
    if ($Prerestored)   { $trainArgs += "-Prerestored" }
    & "$PSScriptRoot\run_train_cell.ps1" @trainArgs
    if ($LASTEXITCODE -ne 0) { Write-Error "[pipeline] detector training failed ($LASTEXITCODE)"; exit $LASTEXITCODE }
}

# ── 2. Per-config LPRNet finetune ───────────────────────────────────────────
if (-not (Test-Path $BaseLprnet)) {
    Write-Error "[pipeline] base LPRNet $BaseLprnet not found. Train it first: pwsh scripts/run_lprnet_cell.ps1 -Seed $Seed"
    exit 1
}
Write-Host "[pipeline] (2/3) fine-tuning LPRNet on ${Config}_seed${Seed} detector crops ..."
$ftArgs = @(
    "--base-lprnet", $BaseLprnet,
    "--detector-config", $Config,
    "--detector-seed", $Seed,
    "--detector-weights", $detWeights,
    "--seed", $Seed
)
if ($Device)        { $ftArgs += "--device";         $ftArgs += $Device }
if ($MprnetWeights) { $ftArgs += "--mprnet-weights"; $ftArgs += $MprnetWeights }
$ftArgs += "--tile-batch"; $ftArgs += $TileBatch
python -m src.train.finetune_lprnet_on_det @ftArgs
if ($LASTEXITCODE -ne 0) { Write-Error "[pipeline] finetune failed ($LASTEXITCODE)"; exit $LASTEXITCODE }

# ── 3. End-to-end eval (all 6 subsets) ──────────────────────────────────────
Write-Host "[pipeline] (3/3) running e2e eval ${Config}_seed${Seed} (6 subsets) ..."
$evalArgs = @(
    "--config", $Config,
    "--seed", $Seed,
    "--detector", $detWeights,
    "--lprnet", $ftWeights
)
if ($Device)        { $evalArgs += "--device";         $evalArgs += $Device }
if ($MprnetWeights) { $evalArgs += "--mprnet-weights"; $evalArgs += $MprnetWeights }
$evalArgs += "--tile-batch"; $evalArgs += $TileBatch
python -m src.eval.e2e_eval @evalArgs
if ($LASTEXITCODE -ne 0) { Write-Error "[pipeline] eval failed ($LASTEXITCODE)"; exit $LASTEXITCODE }

Write-Host ""
Write-Host "[pipeline] DONE ${Config}_seed${Seed}. Results: results/cells/${Config}_seed${Seed}_*.csv"
