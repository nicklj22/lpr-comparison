$ErrorActionPreference = "Continue"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:PYTHONUTF8 = "1"

Write-Host "LATENCY RUN STARTED $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

$cfgs = @(
    @{ c = "C1"; tb = $null },
    @{ c = "C2"; tb = $null },
    @{ c = "C3"; tb = 8 },
    @{ c = "C4"; tb = 8 }
)

foreach ($cfg in $cfgs) {
    $c = $cfg.c
    $det = "runs/${c}_seed0/weights/best.pt"
    $lpr = "runs/lprnet_ft_${c}_seed0/weights/best.pt"
    Write-Host "=== $c START $(Get-Date -Format 'HH:mm:ss') ==="
    if ($null -ne $cfg.tb) {
        python -m src.eval.latency --config $c --detector $det --lprnet $lpr --device cuda:0 --tile-batch $cfg.tb
    } else {
        python -m src.eval.latency --config $c --detector $det --lprnet $lpr --device cuda:0
    }
    Write-Host "=== $c EXIT $LASTEXITCODE $(Get-Date -Format 'HH:mm:ss') ==="
}

Write-Host "LATENCY RUN FINISHED $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
