# One-shot watchdog for the running C3_seed0 e2e_eval (PID-targeted).
# Goal (per user 2026-06-08): the user powers the device off ~5 h from launch.
# Let the eval complete as many WHOLE subsets as fit, then stop it cleanly at a
# subset boundary so nothing is left grinding a subset that can't finish in time.
#
# Each subset writes its own CSV with open("w") and is flushed on close, so a
# CSV with >= 1232 lines (header + 1231) == that subset is fully done & safe.
# Resume later with:  python -m src.eval.e2e_eval ... --subsets <unfinished ones>
#
# Stop policy:
#   - After each subset completes, measure how long it took. If the remaining
#     time before the deadline is less than (that duration + margin), stop now
#     (don't start a subset that can't finish).
#   - Hard cutoff at the deadline regardless.
#   - If the eval finishes/dies on its own, just exit.

$ErrorActionPreference = "SilentlyContinue"
$root     = "C:\Programming\LPR FINAl"
$results  = Join-Path $root "results\cells"
$prefix   = "C3_seed0"
$evalPid  = 34876
$subsets  = "clean","motion_blur","low_light","rain_haze","low_res","compression"
$marginSec = 300
$log      = Join-Path $root "logs\watchdog_C3_seed0.log"

$start    = Get-Date
# User powers the device off ~08:40 local; stop cleanly a few minutes before.
$deadline = (Get-Date).Date.AddHours(8).AddMinutes(35)   # today 08:35

function CompleteCount {
    $c = 0
    foreach ($s in $subsets) {
        $f = Join-Path $results "${prefix}_${s}.csv"
        if (Test-Path $f) {
            $n = (Get-Content $f | Measure-Object -Line).Lines
            if ($n -ge 1232) { $c++ }
        }
    }
    return $c
}
function WLog($m) { "$((Get-Date).ToString('HH:mm:ss')) $m" | Out-File -Append -Encoding utf8 $log }

$prev     = CompleteCount
$lastDone = Get-Date
WLog "watchdog start; deadline=$($deadline.ToString('HH:mm:ss')); initial_complete=$prev; evalPid=$evalPid"

while ($true) {
    $proc = Get-Process -Id $evalPid -ErrorAction SilentlyContinue
    if (-not $proc) { WLog "eval PID $evalPid gone (finished or died); watchdog exit"; break }

    $now = Get-Date
    $cur = CompleteCount
    if ($cur -gt $prev) {
        $est = ($now - $lastDone).TotalSeconds
        $lastDone = $now
        $prev = $cur
        $remaining = ($deadline - $now).TotalSeconds
        WLog "subset completed; total_done=$cur; last_subset_secs=$([int]$est); remaining_secs=$([int]$remaining)"
        if ($remaining -lt ($est + $marginSec)) {
            WLog "remaining < last_subset+margin -> stopping eval cleanly after $cur subsets"
            Stop-Process -Id $evalPid -Force
            WLog "eval stopped at $cur completed subsets"
            break
        } else {
            WLog "enough time for another subset -> continue"
        }
    }

    if ($now -ge $deadline) {
        WLog "hard cutoff reached; stopping eval (completed=$cur)"
        Stop-Process -Id $evalPid -Force
        break
    }
    Start-Sleep -Seconds 90
}
WLog "watchdog done."
