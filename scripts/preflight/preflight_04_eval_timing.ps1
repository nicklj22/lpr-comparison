# Preflight 4 — time one full evaluation pass for C3.
# Multiply by 72 to project total eval time. If unaffordable, drop seeds
# (e.g., 3 seeds for C1/C3 only, 1 seed for C2).
#
# Requires: a trained C3 detector, base LPRNet, MPRNet weights.
#
# Run from repo root:
#     pwsh scripts/preflight/preflight_04_eval_timing.ps1 -DetectorWeights runs/C3_seed0/weights/best.pt -LprnetWeights runs/lprnet_seed0/weights/best.pt
#
# This calls src.eval.e2e_eval (Phase 11) on the clean subset only and reports
# total wall-clock; multiply by 6 (subsets) × 12 (configs × seeds) = 72.

param(
    [Parameter(Mandatory=$true)] [string]$DetectorWeights,
    [Parameter(Mandatory=$true)] [string]$LprnetWeights,
    [string]$Subset = "clean",
    [string]$Device = $null
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\..\.."

$args = @(
    "--config", "C3",
    "--seed", "0",
    "--detector", $DetectorWeights,
    "--lprnet", $LprnetWeights,
    "--subsets", $Subset,
    "--report-timing"
)
if ($Device) { $args += "--device"; $args += $Device }

$sw = [System.Diagnostics.Stopwatch]::StartNew()
python -m src.eval.e2e_eval @args
$sw.Stop()
$secs = $sw.Elapsed.TotalSeconds

Write-Host ""
Write-Host "[preflight-04] one C3 eval pass (subset=$Subset): $secs sec"
$total = $secs * 72
$hours = [math]::Round($total / 3600.0, 2)
Write-Host "[preflight-04] projected 72-cell total: $hours hr"
Write-Host "[preflight-04] If > available budget: drop C2 to 1 seed (saves ~17h)"
Write-Host "[preflight-04]                      or 100 epochs + patience=30 (~30% saving)"
