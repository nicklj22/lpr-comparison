# Quick one-shot training status. Prints a short snapshot and exits immediately
# (no streaming, minimal output) so it won't lag the machine.
#
# Usage:   .\scripts\status.ps1
#          .\scripts\status.ps1 -Cells C3_seed1,C3_seed2
param(
    [string[]]$Cells = @("C3_seed1","C3_seed2")
)

$ErrorActionPreference = "SilentlyContinue"
Set-Location "$PSScriptRoot\.."

Write-Host ("=" * 56)
Write-Host (" TRAINING STATUS  {0}" -f (Get-Date -Format "HH:mm:ss"))
Write-Host ("=" * 56)

foreach ($cell in $Cells) {
    $csv = "runs/$cell/results.csv"
    if (Test-Path $csv) {
        $rows  = Get-Content $csv
        $n     = $rows.Count - 1
        $last  = $rows[-1] -split ','
        # cols: 0=epoch ... 5=precision 6=recall 7=mAP50 8=mAP50-95 ... 12=lr
        $map50 = [math]::Round([double]$last[7], 4)
        $map95 = [math]::Round([double]$last[8], 4)
        $box   = [math]::Round([double]$last[2], 3)
        $dfl   = [math]::Round([double]$last[4], 3)
        $elapsedMin = [math]::Round([double]$last[1] / 60, 0)
        $secPerEp   = if ($n -gt 0) { [double]$last[1] / $n } else { 0 }
        $etaMin     = [math]::Round(($secPerEp * (150 - $n)) / 60, 0)
        Write-Host ""
        Write-Host ("  {0}:  epoch {1}/150" -f $cell, $n) -ForegroundColor Cyan
        Write-Host ("     mAP50={0}  mAP50-95={1}  box={2}  dfl={3}" -f $map50, $map95, $box, $dfl)
        Write-Host ("     elapsed {0} min   ETA ~{1} min left" -f $elapsedMin, $etaMin)
    } else {
        Write-Host ""
        Write-Host ("  {0}:  not started yet" -f $cell) -ForegroundColor DarkGray
    }
}

# GPU snapshot (single sample)
Write-Host ""
$gpu = (nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits) -split ',' | ForEach-Object { $_.Trim() }
Write-Host ("  GPU: {0}C   util {1}%   mem {2}/{3} MiB" -f $gpu[0], $gpu[1], $gpu[2], $gpu[3]) -ForegroundColor Yellow

# Is a training process alive?
$alive = (Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.CPU -gt 300 }).Count -gt 0
if ($alive) { Write-Host "  training process: ACTIVE" -ForegroundColor Green }
else        { Write-Host "  training process: none detected" -ForegroundColor Red }
Write-Host ("=" * 56)
