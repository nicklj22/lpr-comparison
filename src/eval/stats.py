"""Statistical comparison of (config, seed) cells per subset.

Tests:
    * McNemar's test on per-image plate-correct binary
    * Paired bootstrap (10,000 resamples) for plate-accuracy CIs
    * Wilcoxon signed-rank on per-image CER

Compares (C1, C2), (C1, C3), (C3, C4), (C1, C4) per subset.

Reads per-image CSVs from results/cells/{config}_seed{seed}_{subset}.csv and
joins on `img_id` so paired tests are well-defined.

Output schema (results/stats/stats_{subset}.csv): one row per (pair, seed)
PLUS, when ≥2 seeds have data, one `seed=pooled` row per pair.

Pseudo-replication guard: the same test image evaluated
under 3 seeds yields 3 CORRELATED outcomes. Naively stacking (img, seed) rows
and treating them as independent inflates n by 3x → anticonservative p-values
and too-narrow CIs. Therefore:
    * per-seed rows — exact McNemar + plain paired bootstrap + Wilcoxon, all
      valid (each image appears exactly once within a seed);
    * pooled row    — accuracy diff CI from a CLUSTER bootstrap (images are
      resampled; every seed-replicate of a chosen image moves together) and
      Wilcoxon on per-image CER averaged across seeds (one pair per image).
      The McNemar columns are intentionally blank in pooled rows: the exact
      binomial test has no valid form on seed-replicated pairs — cite the
      per-seed McNemar p-values plus the pooled cluster-bootstrap CI instead.
The pooled cluster-bootstrap CI half-width is the σ for the RQ3 gate.

Usage:
    python -m src.eval.stats --pairs C1-C2 C1-C3 C3-C4 C1-C4 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from src.utils.paths import REPO_ROOT


CELLS_DIR = REPO_ROOT / "results" / "cells"
STATS_DIR = REPO_ROOT / "results" / "stats"
ALL_SUBSETS = ("clean", "motion_blur", "low_light", "rain_haze", "low_res", "compression")
N_BOOTSTRAP = 10_000


def cer(pred: str, gt: str) -> float:
    if not gt:
        return float(bool(pred))
    n, m = len(pred), len(gt)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if pred[i - 1] == gt[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
            else:
                dp[i, j] = 1 + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m]) / m


def load_cell(config: str, seed: int, subset: str) -> dict[str, dict]:
    path = CELLS_DIR / f"{config}_seed{seed}_{subset}.csv"
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row["gt_str"]:
                continue  # only paired comparisons on imgs with GT plate strings
            out[row["img_id"]] = {
                "plate_correct": row["plate_correct"] == "1",
                "pred_str": row["pred_str"],
                "gt_str": row["gt_str"],
                "cer": cer(row["pred_str"], row["gt_str"]),
            }
    return out


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> tuple[float, float]:
    """Returns (statistic, two-sided p-value via binomial test).

    a_correct, b_correct: bool arrays of equal length, paired.
    """
    n01 = int(((~a_correct) & b_correct).sum())  # a wrong, b right
    n10 = int((a_correct & (~b_correct)).sum())  # a right, b wrong
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0
    # Binomial sign test
    k = min(n01, n10)
    # Exact tail prob — Pr[X <= k | n, p=0.5]
    log_p_tail = -float("inf")
    for i in range(k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
        log_p_tail = np.logaddexp(log_p_tail, log_term)
    p = min(1.0, 2.0 * math.exp(log_p_tail))
    statistic = (abs(n01 - n10) - 1) ** 2 / max(n, 1)  # continuity-corrected χ²
    return statistic, p


def paired_bootstrap_acc_diff(
    a_correct: np.ndarray, b_correct: np.ndarray, n_resample: int = N_BOOTSTRAP, seed: int = 42
) -> dict[str, float]:
    """Resample image indices with replacement; report mean diff and 95% CI for (acc_a - acc_b)."""
    n = len(a_correct)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resample, dtype=np.float64)
    for i in range(n_resample):
        idx = rng.integers(0, n, size=n)
        diffs[i] = a_correct[idx].mean() - b_correct[idx].mean()
    return {
        "diff_mean": float(diffs.mean()),
        "diff_lo": float(np.percentile(diffs, 2.5)),
        "diff_hi": float(np.percentile(diffs, 97.5)),
        "diff_std": float(diffs.std()),
    }


def cluster_bootstrap_acc_diff(
    a_sum: np.ndarray, b_sum: np.ndarray, cnt: np.ndarray,
    n_resample: int = N_BOOTSTRAP, seed: int = 42,
) -> dict[str, float]:
    """Cluster (by-image) paired bootstrap for seed-pooled data.

    a_sum[i]/b_sum[i] = number of correct outcomes for image i summed over its
    seed-replicates; cnt[i] = number of replicates. Images (clusters) are
    resampled with replacement and every replicate of a chosen image moves
    together, so the within-image seed correlation is preserved in the CI —
    unlike resampling stacked (img, seed) rows independently.
    """
    n = len(cnt)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resample, dtype=np.float64)
    for i in range(n_resample):
        idx = rng.integers(0, n, size=n)
        c = cnt[idx].sum()
        diffs[i] = (a_sum[idx].sum() - b_sum[idx].sum()) / c
    return {
        "diff_mean": float(diffs.mean()),
        "diff_lo": float(np.percentile(diffs, 2.5)),
        "diff_hi": float(np.percentile(diffs, 97.5)),
        "diff_std": float(diffs.std()),
    }


def parse_pairs(spec: list[str]) -> list[tuple[str, str]]:
    out = []
    for s in spec:
        a, b = s.split("-")
        out.append((a, b))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # C1-C4 included by default: aggregate_results.ps1 runs this script with
    # defaults, and omitting it there would clobber stats CSVs minus those rows.
    p.add_argument("--pairs", nargs="+", default=["C1-C2", "C1-C3", "C3-C4", "C1-C4"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--subsets", nargs="+", default=list(ALL_SUBSETS))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    pairs = parse_pairs(args.pairs)

    for subset in args.subsets:
        out_path = STATS_DIR / f"stats_{subset}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "subset", "pair", "seed", "n_paired",
                    "acc_a", "acc_b", "diff_mean", "diff_lo", "diff_hi", "diff_std",
                    "mcnemar_stat", "mcnemar_p",
                    "wilcoxon_cer_stat", "wilcoxon_cer_p",
                    "mean_cer_a", "mean_cer_b",
                ]
            )

            for a, b in pairs:
                # Per-seed paired arrays, keyed by img_id within each seed.
                per_seed: dict[int, dict] = {}
                for seed in args.seeds:
                    cells_a = load_cell(a, seed, subset)
                    cells_b = load_cell(b, seed, subset)
                    common = sorted(set(cells_a) & set(cells_b))
                    if not common:
                        continue
                    per_seed[seed] = {
                        "imgs": common,
                        "a_corr": np.array([cells_a[i]["plate_correct"] for i in common]),
                        "b_corr": np.array([cells_b[i]["plate_correct"] for i in common]),
                        "a_cer": np.array([cells_a[i]["cer"] for i in common]),
                        "b_cer": np.array([cells_b[i]["cer"] for i in common]),
                    }

                if not per_seed:
                    print(f"[stats] {subset}/{a}-{b}: no paired data; skipping")
                    continue

                # ── per-seed rows: each image appears once → all tests valid ──
                for seed, d in per_seed.items():
                    a_corr, b_corr = d["a_corr"], d["b_corr"]
                    a_cer, b_cer = d["a_cer"], d["b_cer"]
                    mc_stat, mc_p = mcnemar(a_corr, b_corr)
                    bs = paired_bootstrap_acc_diff(a_corr, b_corr)
                    # Wilcoxon: signed-rank on paired CER differences. SciPy
                    # refuses if all diffs are zero — guard with a check.
                    if np.all(a_cer == b_cer):
                        wc_stat, wc_p = 0.0, 1.0
                    else:
                        res = wilcoxon(a_cer, b_cer, zero_method="wilcox", alternative="two-sided")
                        wc_stat, wc_p = float(res.statistic), float(res.pvalue)
                    w.writerow(
                        [
                            subset, f"{a}-{b}", seed, len(a_corr),
                            f"{a_corr.mean():.4f}", f"{b_corr.mean():.4f}",
                            f"{bs['diff_mean']:.4f}", f"{bs['diff_lo']:.4f}",
                            f"{bs['diff_hi']:.4f}", f"{bs['diff_std']:.4f}",
                            f"{mc_stat:.4f}", f"{mc_p:.6g}",
                            f"{wc_stat:.4f}", f"{wc_p:.6g}",
                            f"{a_cer.mean():.4f}", f"{b_cer.mean():.4f}",
                        ]
                    )
                    print(
                        f"[stats] {subset:11s} {a}-{b} seed{seed}: n={len(a_corr)} "
                        f"acc_diff={bs['diff_mean']:+.3f} [{bs['diff_lo']:+.3f}, {bs['diff_hi']:+.3f}] "
                        f"mcnemar p={mc_p:.4f} wilcoxon p={wc_p:.4f}"
                    )

                # ── pooled row: cluster bootstrap by image; McNemar blank
                #    (no valid exact form on seed-replicated pairs) ──────────
                if len(per_seed) >= 2:
                    a_sum_d: dict[str, float] = {}
                    b_sum_d: dict[str, float] = {}
                    cnt_d: dict[str, int] = {}
                    a_cer_d: dict[str, list[float]] = {}
                    b_cer_d: dict[str, list[float]] = {}
                    for d in per_seed.values():
                        for k, img in enumerate(d["imgs"]):
                            a_sum_d[img] = a_sum_d.get(img, 0.0) + float(d["a_corr"][k])
                            b_sum_d[img] = b_sum_d.get(img, 0.0) + float(d["b_corr"][k])
                            cnt_d[img] = cnt_d.get(img, 0) + 1
                            a_cer_d.setdefault(img, []).append(float(d["a_cer"][k]))
                            b_cer_d.setdefault(img, []).append(float(d["b_cer"][k]))
                    imgs_all = sorted(cnt_d)
                    a_sum = np.array([a_sum_d[i] for i in imgs_all])
                    b_sum = np.array([b_sum_d[i] for i in imgs_all])
                    cnt = np.array([cnt_d[i] for i in imgs_all])
                    n_rows = int(cnt.sum())
                    acc_a = float(a_sum.sum() / n_rows)
                    acc_b = float(b_sum.sum() / n_rows)
                    bs = cluster_bootstrap_acc_diff(a_sum, b_sum, cnt)
                    # Wilcoxon on per-image CER averaged across seeds → one
                    # independent pair per image.
                    a_cer_img = np.array([np.mean(a_cer_d[i]) for i in imgs_all])
                    b_cer_img = np.array([np.mean(b_cer_d[i]) for i in imgs_all])
                    if np.all(a_cer_img == b_cer_img):
                        wc_stat, wc_p = 0.0, 1.0
                    else:
                        res = wilcoxon(a_cer_img, b_cer_img, zero_method="wilcox", alternative="two-sided")
                        wc_stat, wc_p = float(res.statistic), float(res.pvalue)
                    w.writerow(
                        [
                            subset, f"{a}-{b}", "pooled", n_rows,
                            f"{acc_a:.4f}", f"{acc_b:.4f}",
                            f"{bs['diff_mean']:.4f}", f"{bs['diff_lo']:.4f}",
                            f"{bs['diff_hi']:.4f}", f"{bs['diff_std']:.4f}",
                            "", "",
                            f"{wc_stat:.4f}", f"{wc_p:.6g}",
                            f"{a_cer_img.mean():.4f}", f"{b_cer_img.mean():.4f}",
                        ]
                    )
                    print(
                        f"[stats] {subset:11s} {a}-{b} pooled: n_imgs={len(imgs_all)} x {len(per_seed)} seeds  "
                        f"acc_diff={bs['diff_mean']:+.3f} [{bs['diff_lo']:+.3f}, {bs['diff_hi']:+.3f}] "
                        f"(cluster bootstrap) wilcoxon p={wc_p:.4f}"
                    )
        print(f"[stats] wrote {out_path}")


if __name__ == "__main__":
    main()
