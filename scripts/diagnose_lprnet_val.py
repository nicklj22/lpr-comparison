"""Per-sample diagnostic on the LPRNet val split.

Loads runs/lprnet_seed0/weights/best.pt, predicts on every val crop, and writes
runs/lprnet_seed0/val_diagnostic.csv with one row per sample. Then prints:
  * mean CER and exact-match rate per source
  * mean CER per parse_method (filename / labelfile / manual)
  * 30 worst mispredictions for human spot-check

Use this to decide whether the val_cer floor is real (model genuinely wrong)
or fictional (model right, GT wrong).
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.lprnet import IDX_TO_CHAR, INPUT_H, INPUT_W, LPRNet
from src.utils.paths import REPO_ROOT


LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
LABELS_CSV = LPR_CROPS / "labels.csv"
VAL_TXT = LPR_CROPS / "lprnet_val.txt"
RESIZED_DIR = LPR_CROPS / "resized"
RUN_DIR = REPO_ROOT / "runs" / "lprnet_seed0"
WEIGHTS = RUN_DIR / "weights" / "best.pt"
OUT_CSV = RUN_DIR / "val_diagnostic.csv"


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


def load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"unreadable {path}")
    if img.shape[:2] != (INPUT_H, INPUT_W):
        img = cv2.resize(img, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return (img.astype(np.float32) / 255.0).transpose(2, 0, 1)


def main() -> None:
    if not WEIGHTS.exists():
        raise SystemExit(f"missing {WEIGHTS}")

    with LABELS_CSV.open(encoding="utf-8") as fh:
        meta = {r["filename"]: r for r in csv.DictReader(fh)}

    val_files = [
        ln.strip()
        for ln in VAL_TXT.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = LPRNet().to(device)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    model.eval()
    print(f"[diag] device={device} val_n={len(val_files)} weights={WEIGHTS.name}")

    rows: list[dict] = []
    img_root = RESIZED_DIR if RESIZED_DIR.exists() else (LPR_CROPS / "images")
    BATCH = 64
    with torch.no_grad():
        for i in range(0, len(val_files), BATCH):
            chunk = val_files[i : i + BATCH]
            tensors = torch.from_numpy(
                np.stack([load_image(img_root / fn) for fn in chunk])
            ).to(device)
            log_probs = model(tensors)
            preds_raw = LPRNet.greedy_decode(log_probs)
            for fn, pred in zip(chunk, preds_raw):
                m = meta[fn]
                gt = m["label"]
                c = cer(pred, gt)
                rows.append(
                    {
                        "filename": fn,
                        "source": m["source"],
                        "parse_method": m["parse_method"],
                        "verified": m["verified"],
                        "gt": gt,
                        "pred": pred,
                        "cer": f"{c:.4f}",
                        "exact": "1" if pred == gt else "0",
                    }
                )

    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "filename", "source", "parse_method", "verified",
                "gt", "pred", "cer", "exact",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"[diag] wrote {OUT_CSV}")

    def summarize(group_key: str) -> None:
        from collections import defaultdict
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            buckets[r[group_key]].append(r)
        print(f"\n[diag] by {group_key}:")
        print(f"  {'group':<14} {'n':>5}  {'mean_cer':>10}  {'exact_rate':>11}")
        for k in sorted(buckets):
            sub = buckets[k]
            mc = sum(float(r["cer"]) for r in sub) / len(sub)
            er = sum(int(r["exact"]) for r in sub) / len(sub)
            print(f"  {k:<14} {len(sub):>5}  {mc:>10.4f}  {er:>11.4f}")

    summarize("source")
    summarize("parse_method")

    print("\n[diag] 30 worst mispredictions (high CER, sorted desc):")
    print(f"  {'src':<6} {'method':<10} {'gt':<10} {'pred':<10} {'cer':>6}  filename")
    worst = sorted(rows, key=lambda r: -float(r["cer"]))[:30]
    for r in worst:
        print(
            f"  {r['source']:<6} {r['parse_method']:<10} "
            f"{r['gt']:<10} {r['pred']:<10} {float(r['cer']):>6.3f}  {r['filename']}"
        )


if __name__ == "__main__":
    main()
