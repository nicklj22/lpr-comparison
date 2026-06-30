# Average GPU temperature over a window. Runs quietly (one dot per tick) and
# prints avg/min/max at the end. Defaults: 5 min window, 5 s tick (60 samples).
#
# Usage:   .\scripts\gputemp.ps1
#          .\scripts\gputemp.ps1 -Minutes 2 -TickSec 5
param(
    [double]$Minutes = 5,
    [int]$TickSec = 5
)

$ticks = [int]([math]::Floor(($Minutes * 60) / $TickSec))
$temps = New-Object System.Collections.ArrayList
$utils = New-Object System.Collections.ArrayList

Write-Host ("Sampling GPU temp for {0} min ({1} ticks @ {2}s). One dot per sample." -f $Minutes, $ticks, $TickSec)
for ($i = 0; $i -lt $ticks; $i++) {
    $g = (nvidia-smi --query-gpu=temperature.gpu,utilization.gpu --format=csv,noheader,nounits) -split ',' | ForEach-Object { $_.Trim() }
    [void]$temps.Add([int]$g[0])
    [void]$utils.Add([int]$g[1])
    Write-Host -NoNewline "."
    if ($i -lt $ticks - 1) { Start-Sleep -Seconds $TickSec }
}
Write-Host ""

$tAvg = [math]::Round(($temps | Measure-Object -Average).Average, 1)
$tMin = ($temps | Measure-Object -Minimum).Minimum
$tMax = ($temps | Measure-Object -Maximum).Maximum
$uAvg = [math]::Round(($utils | Measure-Object -Average).Average, 1)

Write-Host ("TEMP  avg={0}C  min={1}C  max={2}C   (over {3} samples)" -f $tAvg, $tMin, $tMax, $temps.Count) -ForegroundColor Yellow
Write-Host ("UTIL  avg={0}%" -f $uAvg)
