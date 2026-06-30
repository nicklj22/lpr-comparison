# Poll nvidia-smi and append GPU utilization/temp/clocks/power/memory to a CSV.
#
# Usage:
#   .\scripts\gpu_monitor.ps1                                  # default: 5s interval, logs/gpu_monitor.csv
#   .\scripts\gpu_monitor.ps1 -IntervalSec 10                  # custom interval
#   .\scripts\gpu_monitor.ps1 -OutFile logs\C4_seed0_gpu.csv   # custom output (per-cell logs)
#
# Run this in a SEPARATE PowerShell window alongside training. Ctrl+C to stop.
# Output is overwritten on each invocation — rename or move the previous log
# if you want to keep it.
#
# Columns:
#   timestamp_local      ISO-ish local time
#   gpu_util_pct         compute util (% of SMs busy)
#   mem_util_pct         memory bandwidth util (NOT same as memory used)
#   mem_used_MiB         currently-allocated VRAM
#   mem_total_MiB        physical VRAM
#   temp_C               GPU core temperature (°C)
#   power_W              instantaneous board power draw
#   sm_clock_MHz         streaming-multiprocessor clock
#   gfx_clock_MHz        graphics clock
#   mem_clock_MHz        memory clock (GDDR6)
#   fan_pct              fan speed (laptops: may report 0 if BIOS-controlled)

param(
    [int]$IntervalSec = 5,
    [string]$OutFile  = "logs\gpu_monitor.csv"
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."

$dir = Split-Path -Parent $OutFile
if ($dir -and -not (Test-Path $dir)) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
}

$header = "timestamp_local,gpu_util_pct,mem_util_pct,mem_used_MiB,mem_total_MiB,temp_C,power_W,sm_clock_MHz,gfx_clock_MHz,mem_clock_MHz,fan_pct"
Set-Content -Path $OutFile -Value $header -Encoding UTF8

$query = "utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.current.sm,clocks.current.graphics,clocks.current.memory,fan.speed"

Write-Host "[gpu-monitor] interval=$IntervalSec sec  out=$OutFile  (Ctrl+C to stop)"

while ($true) {
    $ts  = Get-Date -Format "yyyy-MM-ddTHH:mm:ss"
    $row = (& nvidia-smi --query-gpu=$query --format=csv,noheader,nounits).Trim() -replace ', ', ','
    Add-Content -Path $OutFile -Value "$ts,$row" -Encoding UTF8
    Start-Sleep -Seconds $IntervalSec
}
