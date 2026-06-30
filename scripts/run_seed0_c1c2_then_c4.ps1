# One-shot seed-0 orchestration in priority order: the FAST cells first
# (C1 = no restoration, C2 = IAE-M only — minutes each), then the SLOW C4
# (live full-res MPRNet, ~hours) last. Detectors for all three are already
# trained; base LPRNet at runs/lprnet_seed0. C4's per-config finetune is
# already done, so C4 is eval-only. Halts on the first failure so a broken
# C1/C2 never burns the long C4 run. (Created 2026-06-09, reorder decision.)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:PYTHONUTF8 = "1"
$dev  = "cuda:0"
$base = "runs/lprnet_seed0/weights/best.pt"

function Invoke-Cell([string]$cfg, [bool]$ftNeeded) {
    $det = "runs/${cfg}_seed0/weights/best.pt"
    $ft  = "runs/lprnet_ft_${cfg}_seed0/weights/best.pt"
    if ($ftNeeded) {
        Write-Host "=== [orch] ${cfg}_seed0 FINETUNE ==="
        python -m src.train.finetune_lprnet_on_det --base-lprnet $base --detector-config $cfg --detector-seed 0 --detector-weights $det --seed 0 --device $dev
        if ($LASTEXITCODE -ne 0) { Write-Host "[orch] ${cfg} FINETUNE FAILED ($LASTEXITCODE)"; exit 1 }
    } else {
        Write-Host "=== [orch] ${cfg}_seed0 finetune SKIPPED (already present) ==="
    }
    Write-Host "=== [orch] ${cfg}_seed0 EVAL ==="
    python -m src.eval.e2e_eval --config $cfg --seed 0 --detector $det --lprnet $ft --device $dev
    if ($LASTEXITCODE -ne 0) { Write-Host "[orch] ${cfg} EVAL FAILED ($LASTEXITCODE)"; exit 1 }
    Write-Host "=== [orch] ${cfg}_seed0 CELL DONE ==="
}

Invoke-Cell "C1" $true
Invoke-Cell "C2" $true
Invoke-Cell "C4" $false   # finetune already done -> eval only
Write-Host "=== [orch] ALL SEED0 CELLS DONE: C1s0, C2s0, C4s0 ==="
