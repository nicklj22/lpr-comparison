"""Status aggregator for the 4×3 detector training matrix (NOT a runner).

Individual cells are trained via `scripts/run_train_cell.ps1`, which produces a
`runs/{config}_seed{seed}/` directory. This script just scans `runs/` to report
what's done, what's missing, and what's broken.

Outputs:
    results/matrix_status.csv     one row per (config, seed) cell, status,
                                  weights present?, results.json present?,
                                  best mAP@0.5, run wall-clock if available.
    stdout summary table

Usage:
    python -m src.coordinator.run_matrix
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.utils.paths import REPO_ROOT


RUNS_ROOT = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"
CONFIGS = ("C1", "C2", "C3", "C4")
SEEDS = (0, 1, 2)


def cell_status(run_dir: Path) -> dict:
    info = {
        "run_dir": str(run_dir),
        "exists": run_dir.exists(),
        "weights_present": False,
        "results_json_present": False,
        "best_map50": None,
        "completed_epochs": None,
        "snapshot_present": False,
    }
    if not run_dir.exists():
        return info

    weights = list(run_dir.glob("**/best.pt"))
    info["weights_present"] = len(weights) > 0

    results_json = run_dir / "results.json"
    info["results_json_present"] = results_json.exists()
    if results_json.exists():
        try:
            data = json.loads(results_json.read_text(encoding="utf-8"))
            info["completed_epochs"] = data.get("epochs_run")
            metrics = data.get("metrics") or {}
            info["best_map50"] = metrics.get("metrics/mAP50(B)") or metrics.get("mAP50") or None
        except Exception as exc:
            info["error"] = f"results.json parse: {exc}"

    info["snapshot_present"] = (run_dir / "snapshot_config.yaml").exists()
    return info


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for cfg in CONFIGS:
        for seed in SEEDS:
            run_dir = RUNS_ROOT / f"{cfg}_seed{seed}"
            row = {"config": cfg, "seed": seed}
            row.update(cell_status(run_dir))
            rows.append(row)

    out_csv = RESULTS_DIR / "matrix_status.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        if rows:
            fieldnames = list(rows[0].keys())
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    print(f"\n{'cell':<10s}{'exists':<8s}{'wts':<5s}{'json':<5s}{'snap':<5s}{'epochs':<8s}{'mAP50':>8s}")
    print("-" * 50)
    n_done = 0
    for r in rows:
        cell = f"{r['config']}_s{r['seed']}"
        ex = "Y" if r["exists"] else "."
        wt = "Y" if r["weights_present"] else "."
        js = "Y" if r["results_json_present"] else "."
        sn = "Y" if r["snapshot_present"] else "."
        ep = str(r.get("completed_epochs") or "-")
        mp = f"{r['best_map50']:.3f}" if r.get("best_map50") else "-"
        print(f"{cell:<10s}{ex:<8s}{wt:<5s}{js:<5s}{sn:<5s}{ep:<8s}{mp:>8s}")
        if r["weights_present"] and r["results_json_present"]:
            n_done += 1
    print(f"\n[matrix] {n_done}/12 cells complete (weights + results.json present)")
    print(f"[matrix] wrote {out_csv}")


if __name__ == "__main__":
    main()
