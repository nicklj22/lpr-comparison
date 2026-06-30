"""Audit ds30 for horizontal-flip contamination using trained LPRNet as discriminator.

For each ds30 row in data/lpr_crops/labels.csv, run LPRNet inference on the
original resized crop AND on cv2.flip(img, 1). Whichever has lower CER vs the
filename-derived label is the correct orientation. Verdicts:

  ok          CER(orig) <= CER(flip) + 0.2  AND CER(orig) < 0.5
  flipped     CER(flip)  < CER(orig) - 0.2  AND CER(flip) < 0.3
  unreadable  min(CER(orig), CER(flip)) > 0.5

Differential threshold of 0.2 avoids false-flip calls on borderline crops
(model val_cer is ~0.27 globally, so individual-row CER varies).

Actions when --apply:
  flipped     rewrite data/lpr_crops/images/<file> AND data/lpr_crops/resized/<file>
              with cv2.flip(img, 1) (so subsequent build_dataset.py rebuilds stay
              correct), and append a manifest entry to runs/lprnet_seed0/ds30_unflipped.csv
  unreadable  upsert data/lpr_crops/verify_overrides.csv with empty corrected_label
              (drops the row from training, same precedent as ds26 contamination)
  ok          no change

After --apply, the next `python -m src.lprnet_data.build_dataset` picks up the
fixes (flipped images get re-resized cleanly; unreadable rows are dropped).

Usage:
  python -m scripts.audit_ds30_flips                # dry-run, writes audit CSV only
  python -m scripts.audit_ds30_flips --apply        # apply unflip + drop actions
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.lprnet import INPUT_H, INPUT_W, LPRNet
from src.utils.paths import REPO_ROOT


LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
IMAGES_DIR = LPR_CROPS / "images"
RESIZED_DIR = LPR_CROPS / "resized"
LABELS_CSV = LPR_CROPS / "labels.csv"
OVERRIDES_CSV = LPR_CROPS / "verify_overrides.csv"
RUN_DIR = REPO_ROOT / "runs" / "lprnet_seed0"
WEIGHTS = RUN_DIR / "weights" / "best.pt"
AUDIT_CSV = RUN_DIR / "ds30_flip_audit.csv"
UNFLIP_MANIFEST = RUN_DIR / "ds30_unflipped.csv"

OK_DIFF = 0.2          # min differential for confident flip call
FLIP_CER_MAX = 0.3     # flipped orientation must read well
UNREADABLE_THRESH = 0.5


def cer(pred: str, gt: str) -> float:
    n, m = len(pred), len(gt)
    if m == 0:
        return float(n > 0)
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


def to_tensor(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr.shape[:2] != (INPUT_H, INPUT_W):
        img_bgr = cv2.resize(img_bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)


def classify(cer_orig: float, cer_flip: float) -> str:
    if min(cer_orig, cer_flip) > UNREADABLE_THRESH:
        return "unreadable"
    if cer_flip < cer_orig - OK_DIFF and cer_flip < FLIP_CER_MAX:
        return "flipped"
    return "ok"


def load_overrides() -> dict[str, str]:
    if not OVERRIDES_CSV.exists():
        return {}
    with OVERRIDES_CSV.open(encoding="utf-8") as fh:
        return {r["filename"]: r.get("corrected_label", "") for r in csv.DictReader(fh) if r.get("filename")}


def save_overrides(d: dict[str, str]) -> None:
    tmp = OVERRIDES_CSV.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "corrected_label"])
        for fn in sorted(d.keys()):
            w.writerow([fn, d[fn]])
    tmp.replace(OVERRIDES_CSV)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually unflip files + write overrides")
    args = ap.parse_args()

    if not WEIGHTS.exists():
        raise SystemExit(f"missing {WEIGHTS}")

    with LABELS_CSV.open(encoding="utf-8") as fh:
        all_rows = [r for r in csv.DictReader(fh) if r["source"] == "ds30"]
    print(f"[ds30-audit] ds30 rows: {len(all_rows)}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = LPRNet().to(device)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    model.eval()

    BATCH = 64
    audit_rows: list[dict] = []
    with torch.no_grad():
        for i in range(0, len(all_rows), BATCH):
            chunk = all_rows[i : i + BATCH]
            origs, flips, labels, fnames = [], [], [], []
            for r in chunk:
                src = IMAGES_DIR / r["filename"]
                img = cv2.imread(str(src))
                if img is None:
                    src2 = RESIZED_DIR / r["filename"]
                    img = cv2.imread(str(src2))
                if img is None:
                    continue
                origs.append(to_tensor(img))
                flips.append(to_tensor(cv2.flip(img, 1)))
                labels.append(r["label"])
                fnames.append(r["filename"])
            if not origs:
                continue
            t_orig = torch.from_numpy(np.stack(origs)).to(device)
            t_flip = torch.from_numpy(np.stack(flips)).to(device)
            preds_orig = LPRNet.greedy_decode(model(t_orig))
            preds_flip = LPRNet.greedy_decode(model(t_flip))
            for fn, gt, po, pf in zip(fnames, labels, preds_orig, preds_flip):
                co, cf = cer(po, gt), cer(pf, gt)
                audit_rows.append({
                    "filename": fn,
                    "label": gt,
                    "pred_orig": po,
                    "pred_flip": pf,
                    "cer_orig": f"{co:.4f}",
                    "cer_flip": f"{cf:.4f}",
                    "verdict": classify(co, cf),
                })

    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)
    print(f"[ds30-audit] wrote {AUDIT_CSV}")

    counts = Counter(r["verdict"] for r in audit_rows)
    n = len(audit_rows)
    print(f"\n[ds30-audit] verdicts ({n} rows):")
    for k in ("ok", "flipped", "unreadable"):
        c = counts.get(k, 0)
        print(f"  {k:<12} {c:>4}  ({100*c/n:>5.1f}%)")

    if not args.apply:
        print("\n[ds30-audit] dry-run only. Re-run with --apply to unflip + drop.")
        return

    overrides = load_overrides()
    n_unflipped = 0
    n_dropped = 0
    unflip_manifest: list[dict] = []
    for r in audit_rows:
        fn = r["filename"]
        if r["verdict"] == "flipped":
            for sub in (IMAGES_DIR, RESIZED_DIR):
                p = sub / fn
                if not p.exists():
                    continue
                img = cv2.imread(str(p))
                if img is None:
                    continue
                cv2.imwrite(str(p), cv2.flip(img, 1))
            unflip_manifest.append({
                "filename": fn,
                "label": r["label"],
                "cer_orig": r["cer_orig"],
                "cer_flip": r["cer_flip"],
            })
            n_unflipped += 1
        elif r["verdict"] == "unreadable":
            overrides[fn] = ""  # empty corrected_label = drop
            n_dropped += 1

    save_overrides(overrides)
    if unflip_manifest:
        with UNFLIP_MANIFEST.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(unflip_manifest[0].keys()))
            w.writeheader()
            w.writerows(unflip_manifest)
        print(f"[ds30-audit] wrote {UNFLIP_MANIFEST}")

    print(f"\n[ds30-audit] applied: unflipped {n_unflipped} files, dropped {n_dropped} via overrides")
    print("[ds30-audit] now re-run: python -m src.lprnet_data.build_dataset")


if __name__ == "__main__":
    main()
