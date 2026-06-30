"""Accuracy-vs-latency Pareto plot (RQ4).

Reads the per-subset CSVs results/cells/{config}_seed{seed}_{subset}.csv
(accuracy = correct / n_with_gt, same source as stats.py) and emits one point
per (config, seed) — total mean latency on x, plate-accuracy (averaged over
subsets) on y. Markers per config; means + 95% CI shown on top.

Identifies the Pareto frontier (no other config dominates on BOTH axes).

Outputs:
    results/figures/pareto.png
    results/figures/pareto.csv      raw points, sortable

Usage:
    python -m src.eval.pareto
    python -m src.eval.pareto --subsets motion_blur low_light  # subset-specific
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.utils.paths import REPO_ROOT


CELLS_DIR = REPO_ROOT / "results" / "cells"
LATENCY_DIR = REPO_ROOT / "results" / "latency"
FIG_DIR = REPO_ROOT / "results" / "figures"
ALL_SUBSETS = ("clean", "motion_blur", "low_light", "rain_haze", "low_res", "compression")


def load_latency_map() -> dict[str, float]:
    """config → mean total latency (ms) from the dedicated latency harness
    (`results/latency/latency_{config}.json`). Latency is config-determined, so
    this one value is applied to all seed-points of the config. Preferred over
    e2e_eval's per-cell timings, which are CUDA-unsynced unless --report-timing
    was passed and are not warmup-stabilized (see latency.py docstring)."""
    out: dict[str, float] = {}
    for path in sorted(LATENCY_DIR.glob("latency_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = data.get("config")
        tot = data.get("total_ms", {}).get("mean")
        if cfg and tot is not None:
            out[cfg] = float(tot)
    return out


def _discover_cells() -> list[tuple[str, int]]:
    """(config, seed) pairs present as per-subset CSVs under results/cells/."""
    cells: set[tuple[str, int]] = set()
    for p in CELLS_DIR.glob("*_seed*_*.csv"):
        m = re.match(r"(C\d)_seed(\d+)_.+\.csv$", p.name)
        if m:
            cells.add((m.group(1), int(m.group(2))))
    return sorted(cells)


def _subset_stats_from_csv(config: str, seed: int, subset: str) -> tuple[float, float] | None:
    """(accuracy, approx_total_ms) from a per-subset CSV, or None if absent/no-GT.

    accuracy = correct / n_with_gt — the SAME denominator and source stats.py
    uses, so the Pareto y-axis and the significance tests can never disagree
    (previously pareto read summary.json, which e2e_eval overwrites per
    invocation and which can drift from the CSV by eval fp-noise). approx_total_ms
    is the eval-approx latency fallback (mean det+rest+rec from the CSV ms cols),
    used only when the dedicated latency harness json is missing for this config.
    """
    path = CELLS_DIR / f"{config}_seed{seed}_{subset}.csv"
    if not path.exists():
        return None
    n_gt = corr = n_rows = 0
    ms_sum = 0.0
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            n_rows += 1
            try:
                ms_sum += float(row["det_ms"]) + float(row["restorer_ms"]) + float(row["recognizer_ms"])
            except (KeyError, ValueError):
                pass
            if row["gt_str"]:
                n_gt += 1
                if row["plate_correct"] == "1":
                    corr += 1
    if n_gt == 0:
        return None
    return corr / n_gt, (ms_sum / n_rows if n_rows else 0.0)


def load_points(subsets: tuple[str, ...], latency_map: dict[str, float]) -> list[dict]:
    """One row per (config, seed): accuracy averaged over subsets (y), latency
    (x) from the harness when available else the eval-approx fallback. Accuracy
    is recomputed from the per-subset CSVs (single source of truth with
    stats.py), not summary.json."""
    points: list[dict] = []
    for config, seed in _discover_cells():
        accs: list[float] = []
        approx_ms: list[float] = []
        for s in subsets:
            st = _subset_stats_from_csv(config, seed, s)
            if st is not None:
                accs.append(st[0])
                approx_ms.append(st[1])
        if not accs:
            continue
        if config in latency_map:
            latency = latency_map[config]
            lat_src = "harness"
        else:
            latency = float(np.mean(approx_ms)) if approx_ms else 0.0
            lat_src = "eval-approx"
        points.append(
            {
                "config": config,
                "seed": seed,
                "n_subsets": len(accs),
                "accuracy": float(np.mean(accs)),
                "latency_ms": latency,
                "lat_src": lat_src,
            }
        )
    return points


def pareto_mask(points: list[dict]) -> list[bool]:
    """A point is Pareto-optimal iff no OTHER point has both higher accuracy
    AND lower (or equal) latency.
    """
    n = len(points)
    mask = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (
                points[j]["accuracy"] >= points[i]["accuracy"]
                and points[j]["latency_ms"] <= points[i]["latency_ms"]
                and (
                    points[j]["accuracy"] > points[i]["accuracy"]
                    or points[j]["latency_ms"] < points[i]["latency_ms"]
                )
            ):
                mask[i] = False
                break
    return mask


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--subsets", nargs="+", default=list(ALL_SUBSETS))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    latency_map = load_latency_map()
    if not latency_map:
        print(
            "[pareto] WARN no results/latency/latency_*.json found — falling back to "
            "e2e_eval per-cell timings for the x-axis. These are CUDA-unsynced unless "
            "eval ran with --report-timing and are not warmup-stabilized. Run "
            "`python -m src.eval.latency --config <C> ...` per config for a clean axis."
        )
    points = load_points(tuple(args.subsets), latency_map)
    if not points:
        raise SystemExit(f"no per-subset cell CSVs ({{config}}_seed{{seed}}_{{subset}}.csv) found under {CELLS_DIR}")
    if any(p["lat_src"] == "eval-approx" for p in points):
        missing = sorted({p["config"] for p in points if p["lat_src"] == "eval-approx"})
        print(f"[pareto] NOTE latency for {missing} is eval-approx (no harness json)")

    mask = pareto_mask(points)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = FIG_DIR / "pareto.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "seed", "accuracy", "latency_ms", "lat_src", "pareto"])
        for p, m in zip(points, mask):
            w.writerow([p["config"], p["seed"], f"{p['accuracy']:.4f}",
                        f"{p['latency_ms']:.2f}", p["lat_src"], int(m)])
    print(f"[pareto] wrote {csv_path}")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"C1": "#888", "C2": "#1f77b4", "C3": "#ff7f0e", "C4": "#2ca02c"}
    for p, on_frontier in zip(points, mask):
        ax.scatter(
            p["latency_ms"], p["accuracy"],
            c=colors.get(p["config"], "k"),
            edgecolor=("black" if on_frontier else "none"),
            linewidths=1.5,
            s=110, label=p["config"], alpha=0.85, zorder=3 if on_frontier else 2,
        )
    # De-duplicate legend entries
    h, l = ax.get_legend_handles_labels()
    by_label = dict(zip(l, h))
    ax.legend(by_label.values(), by_label.keys(), loc="lower right")

    ax.set_xlabel("mean total latency (ms / image)")
    ax.set_ylabel("plate accuracy (subset-averaged)")
    ax.set_title("Accuracy vs latency — bold edge = Pareto-optimal")
    ax.grid(alpha=0.3)

    fig_path = FIG_DIR / "pareto.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"[pareto] wrote {fig_path}")


if __name__ == "__main__":
    main()
