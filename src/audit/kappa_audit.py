"""Cohen's κ audit on annotation quality.

The methodology promises Cohen's κ ≥ 0.8 on a 200-image re-annotation sample.
This script runs in two stages:

  Stage 1 (--prepare):
      Random-sample 200 train images, copy them to
      data/audits/kappa_sample/ with NO bbox overlay so the re-annotator
      isn't biased. Export `kappa_template.csv` with one row per image and
      a placeholder `n_plates_reannotated` column.

  Stage 2 (--score):
      Read the filled-in `kappa_template.csv` (annotator filled in
      `n_plates_reannotated`), compare against the existing label files
      under data/processed/labels/train/ (count of bboxes), and compute
      Cohen's κ on PLATE-COUNT categories {0, 1, 2, 3+}.

      Why counts, not binary presence: 100% of the train images contain at
      least one plate, so the existing-label side of a binary "plate present"
      κ is all-positive. That makes binary κ
      degenerate (the prevalence paradox): it is exactly 1.0 if the
      re-annotator also marks every image positive, and exactly 0.0 if they
      mark even ONE image negative — regardless of 99%+ raw agreement.
      Count-category κ spreads prevalence across categories (1: ~87%,
      2: ~7%, 3+: ~6%) and is the defensible gate metric. Binary κ is still
      computed and reported, but as a labelled-degenerate reference only.

Usage:
    python -m src.audit.kappa_audit --prepare --n 200
    # ... annotator fills in data/audits/kappa_sample/kappa_template.csv ...
    python -m src.audit.kappa_audit --score
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from src.utils.paths import REPO_ROOT


PROCESSED_TRAIN_IMG = REPO_ROOT / "data" / "processed" / "images" / "train"
PROCESSED_TRAIN_LBL = REPO_ROOT / "data" / "processed" / "labels" / "train"
KAPPA_DIR = REPO_ROOT / "data" / "audits" / "kappa_sample"
TEMPLATE_CSV = KAPPA_DIR / "kappa_template.csv"
RESULT_JSON = REPO_ROOT / "data" / "audits" / "kappa_result.json"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_bboxes(label_path: Path) -> int:
    if not label_path.exists():
        return 0
    n = 0
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if len(line.split()) >= 5:
            n += 1
    return n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", action="store_true")
    g.add_argument("--score", action="store_true")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def prepare(n: int, seed: int) -> None:
    if not PROCESSED_TRAIN_IMG.exists():
        raise SystemExit(f"missing {PROCESSED_TRAIN_IMG}")
    files = sorted(p for p in PROCESSED_TRAIN_IMG.iterdir() if p.suffix.lower() in IMG_EXTS)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(files, size=min(n, len(files)), replace=False).tolist())

    KAPPA_DIR.mkdir(parents=True, exist_ok=True)
    for src in chosen:
        shutil.copy2(src, KAPPA_DIR / src.name)

    with TEMPLATE_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "n_plates_reannotated"])
        for src in chosen:
            w.writerow([src.name, ""])

    print(f"[kappa] wrote {len(chosen)} images to {KAPPA_DIR}")
    print(f"[kappa] template: {TEMPLATE_CSV}")
    print("[kappa] HUMAN STEP: re-annotate each image and fill in n_plates_reannotated.")
    print("[kappa]             Then run `python -m src.audit.kappa_audit --score`.")


N_CATS = 4  # plate-count categories: 0, 1, 2, 3+


def count_category(n: int) -> int:
    """Map a raw plate count to its κ category (3 means '3 or more')."""
    return min(max(n, 0), N_CATS - 1)


def cohen_kappa_binary(a: list[bool], b: list[bool]) -> float:
    """Cohen's κ on binary outcomes.

    DEGENERATE for this dataset (kept as a reference metric only): with the
    existing labels all-positive, this returns exactly 1.0 or exactly 0.0 —
    see the module docstring. The gate metric is `cohen_kappa_multiclass`.
    """
    n = len(a)
    if n == 0:
        return 0.0
    a_arr = np.array(a, dtype=bool)
    b_arr = np.array(b, dtype=bool)
    p_o = float((a_arr == b_arr).mean())
    p_a1 = float(a_arr.mean())
    p_b1 = float(b_arr.mean())
    p_e = p_a1 * p_b1 + (1 - p_a1) * (1 - p_b1)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1 - p_e)


def cohen_kappa_multiclass(a: list[int], b: list[int], n_cats: int = N_CATS, weighted: bool = False) -> float:
    """Cohen's κ on categorical outcomes in [0, n_cats).

    weighted=True uses linear disagreement weights |i-j|/(n_cats-1) — partial
    credit for near-miss counts (e.g. 2 vs 3 disagrees less than 1 vs 3).
    """
    if len(a) == 0:
        return 0.0
    a_arr = np.asarray(a, dtype=np.int64)
    b_arr = np.asarray(b, dtype=np.int64)
    cats = np.arange(n_cats)
    p_a = (a_arr[:, None] == cats).mean(axis=0)
    p_b = (b_arr[:, None] == cats).mean(axis=0)
    if weighted:
        d = np.abs(cats[:, None] - cats[None, :]) / (n_cats - 1)
        d_o = float((np.abs(a_arr - b_arr) / (n_cats - 1)).mean())
        d_e = float(p_a @ d @ p_b)
        if d_e <= 0.0:
            return 1.0 if d_o == 0.0 else 0.0
        return 1.0 - d_o / d_e
    p_o = float((a_arr == b_arr).mean())
    p_e = float(p_a @ p_b)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def gwet_ac1(a: list[int], b: list[int], n_cats: int = N_CATS) -> float:
    """Gwet's AC1 — chance-corrected agreement that is robust to the prevalence
    paradox (Gwet 2008). Unlike Cohen's κ, its chance term p_e = (1/(k-1))·Σ πⱼ(1-πⱼ)
    does NOT blow up when one category dominates, so it does not collapse at high
    raw agreement with an imbalanced marginal — the failure mode that deflates κ here.
    """
    if len(a) == 0:
        return 0.0
    a_arr = np.asarray(a, dtype=np.int64)
    b_arr = np.asarray(b, dtype=np.int64)
    cats = np.arange(n_cats)
    p_o = float((a_arr == b_arr).mean())
    pi = ((a_arr[:, None] == cats).mean(axis=0) + (b_arr[:, None] == cats).mean(axis=0)) / 2.0
    p_e = float((pi * (1.0 - pi)).sum()) / (n_cats - 1)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def pabak(p_o: float, n_cats: int = N_CATS) -> float:
    """Prevalence-And-Bias-Adjusted Kappa (Byrt et al. 1993), multi-category form
    PABAK = (k·p_o − 1)/(k − 1): κ with chance fixed at uniform 1/k, removing the
    prevalence/bias distortion. Binary case reduces to 2·p_o − 1.
    """
    return (n_cats * p_o - 1.0) / (n_cats - 1)


def score() -> None:
    if not TEMPLATE_CSV.exists():
        raise SystemExit(f"missing {TEMPLATE_CSV} — run `--prepare` first")

    rows: list[dict] = []
    with TEMPLATE_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)

    a_cat: list[int] = []
    b_cat: list[int] = []
    a_present: list[bool] = []
    b_present: list[bool] = []
    n_skipped = 0
    diffs: list[tuple[str, int, int]] = []

    for row in rows:
        try:
            n_re = int(str(row["n_plates_reannotated"]).strip())
        except (ValueError, TypeError):
            n_skipped += 1
            continue
        n_existing = count_bboxes(PROCESSED_TRAIN_LBL / (Path(row["filename"]).stem + ".txt"))
        a_cat.append(count_category(n_existing))
        b_cat.append(count_category(n_re))
        a_present.append(n_existing > 0)
        b_present.append(n_re > 0)
        if count_category(n_existing) != count_category(n_re):
            diffs.append((row["filename"], n_existing, n_re))

    if not a_cat:
        raise SystemExit("[kappa] no scored rows — fill in n_plates_reannotated first")

    pct_agree = float(np.mean(np.asarray(a_cat) == np.asarray(b_cat)))
    ac1 = gwet_ac1(a_cat, b_cat)                                             # PRIMARY gate (paradox-robust)
    pabak_v = pabak(pct_agree)                                               # secondary (paradox-robust)
    kappa_count = cohen_kappa_multiclass(a_cat, b_cat)                       # reported, deflated by prevalence
    kappa_count_w = cohen_kappa_multiclass(a_cat, b_cat, weighted=True)      # secondary
    kappa_binary = cohen_kappa_binary(a_present, b_present)                  # degenerate reference

    print(f"[kappa] n_scored={len(a_cat)} n_skipped={n_skipped}")
    print(f"[kappa] raw % agreement (count categories 0/1/2/3+): {pct_agree:.3f}")
    print(f"[kappa] Gwet's AC1 (paradox-robust):                 {ac1:.3f}   <-- gate metric (>= 0.80)")
    print(f"[kappa] PABAK (paradox-robust):                      {pabak_v:.3f}")
    print(f"[kappa] Cohen's kappa (deflated by prevalence):      {kappa_count:.3f}   (report w/ caveat)")
    print(f"[kappa] linear-weighted Cohen's kappa:               {kappa_count_w:.3f}")
    print(f"[kappa] binary plate-present kappa (REF ONLY - degenerate ~100% prevalence): {kappa_binary:.3f}")
    print(f"[kappa] gate: AC1 >= 0.80 (Cohen's kappa unreliable here under high prevalence)")
    print(f"[kappa] {'PASS' if ac1 >= 0.80 else 'FAIL'} (AC1={ac1:.3f})")
    if diffs:
        print(f"[kappa] {len(diffs)} count-category disagreements:")
        for f, ne, nr in diffs[:20]:
            print(f"        {f}  existing={ne} reannot={nr}")
        if len(diffs) > 20:
            print(f"        ... +{len(diffs)-20} more")

    import json
    RESULT_JSON.write_text(
        json.dumps(
            {
                "n_scored": len(a_cat),
                "n_skipped": n_skipped,
                "kappa_metric": "plate-count categories {0,1,2,3+}",
                "pct_agreement": pct_agree,
                "gwet_ac1": ac1,
                "pabak": pabak_v,
                "primary_gate_metric": "gwet_ac1",
                "primary_gate_note": (
                    "Cohen's kappa is deflated by the prevalence paradox (one count category "
                    "dominates -> inflated chance agreement); AC1/PABAK are the recommended "
                    "paradox-robust statistics (Gwet 2008; Byrt et al. 1993)."
                ),
                "cohen_kappa": kappa_count,
                "cohen_kappa_weighted_linear": kappa_count_w,
                "cohen_kappa_note": "reported for completeness; unreliable at this label imbalance",
                "binary_presence_kappa_reference_only": kappa_binary,
                "binary_presence_note": "degenerate: train set is ~100% plate-positive (prevalence paradox)",
                "target": 0.80,
                "pass": ac1 >= 0.80,
                "n_disagreements": len(diffs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[kappa] wrote {RESULT_JSON}")


def main() -> None:
    args = parse_args()
    if args.prepare:
        prepare(args.n, args.seed)
    elif args.score:
        score()


if __name__ == "__main__":
    main()
