# Preflight 3 — LPRNet trains to CER < 0.10 on clean GT crops.
# If this fails, the LPRNet data is the bottleneck — adding restoration won't fix it.
#
# Expected runtime: ~45min on RTX 4060. Reads data/lpr_crops/ (must be built first).
#
# Run from repo root:
#     pwsh scripts/preflight/preflight_03_lprnet_alone.ps1
# After it finishes, look at runs/lprnet_seed0/log.csv last row:
#     val_cer < 0.10  → PASS
#     val_cer >= 0.10 → labels are too noisy or too few. Re-do verify pass.

param(
    [string]$Device = $null
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\..\.."

$args = @("--seed", "0")
if ($Device) { $args += "--device"; $args += $Device }

Write-Host "[preflight-03] training LPRNet seed=0 (full epochs from configs/lprnet.yaml)..."
python -m src.train.train_lprnet @args

Write-Host ""
Write-Host "[preflight-03] DONE. Inspect runs/lprnet_seed0/log.csv:"
Write-Host "    PASS if last val_cer < 0.10"
Write-Host "    FAIL → re-do labels: more verified samples or more aggressive augmentation."
