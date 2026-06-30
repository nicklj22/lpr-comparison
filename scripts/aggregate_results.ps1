# Aggregate detector training results across all 12 cells into one CSV.
# Reads runs/{config}_seed{seed}/results.json and writes results/matrix_12.csv.
#
# Run after collecting all uploaded runs/ directories from group members.

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."

Write-Host "[aggregate] scanning runs/ for completed cells..."
python -m src.coordinator.run_matrix

# After detector matrix is complete and per-cell evals are done, build the
# final 72-cell matrix from results/cells/.
$cellsDir = "results\cells"
if (Test-Path $cellsDir) {
    Write-Host ""
    Write-Host "[aggregate] running stats and pareto..."
    python -m src.eval.stats
    python -m src.eval.pareto
    Write-Host "[aggregate] outputs in results/stats/ and results/figures/"
} else {
    Write-Host "[aggregate] no per-cell eval results yet (results/cells/ missing)"
    Write-Host "[aggregate] run e2e_eval.py for each completed (config, seed) cell"
}
