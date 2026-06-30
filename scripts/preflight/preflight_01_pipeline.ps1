# Preflight 1 — end-to-end pipeline sanity.
# Trains C1 with seed=0 for 30 epochs. Pass criterion: clean-test mAP@0.5 > 0.85.
# If this fails, the pipeline has a bug; do NOT launch the matrix.
#
# Expected runtime: ~1.5h on RTX 4060.
#
# Run from repo root:
#     pwsh scripts/preflight/preflight_01_pipeline.ps1
# After it finishes, inspect runs/C1_seed0/results.json and the
# train/val/test mAP curves under runs/C1_seed0/results.png.

param(
    [string]$Device = $null,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\..\.."

$args = @("--config", "C1", "--seed", "0", "--epochs", "30")
if ($Device) { $args += "--device"; $args += $Device }
if ($Resume) { $args += "--resume" }

if ($Resume) {
    Write-Host "[preflight-01] resuming C1 seed=0 from runs/C1_seed0/weights/last.pt..."
} else {
    Write-Host "[preflight-01] training C1 seed=0 for 30 epochs..."
}
python -m src.train.train_yolo @args

Write-Host ""
Write-Host "[preflight-01] DONE. Inspect runs/C1_seed0/results.json:"
Write-Host "    PASS if mAP@0.5 (clean-test) > 0.85"
Write-Host "    FAIL → DO NOT LAUNCH MATRIX. drop lr0 to 0.005, warmup to 5, retry."
