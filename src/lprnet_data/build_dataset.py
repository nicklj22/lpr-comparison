"""Consolidate ds30 + ds31 + OCR + manual overrides into a final LPRNet dataset.

Reads:
    data/lpr_crops/labels_ds30.csv         filename-parsed (verified=true)
    data/lpr_crops/labels_ds31.csv         labelfile-parsed (verified=true)
    data/lpr_crops/labels_ocr.csv          OCR proposals (verified=false)
    data/lpr_crops/verify_overrides.csv    manual corrections + deletions

Override semantics (manual verify):
    * row in overrides with non-empty corrected_label → replace label, mark verified=true,
      parse_method=manual.
    * row in overrides with empty corrected_label → DROP from final dataset (rejected).
    * filename in OCR but not in overrides → kept as-is with verified=false (use only
      if --include-unverified is passed; default skips them).

Writes:
    data/lpr_crops/labels.csv              MASTER label file with columns:
        filename, label, source, parse_method, verified
    data/lpr_crops/lprnet_train.txt        train split (90% by hash mod 10 != 9)
    data/lpr_crops/lprnet_val.txt          val split (10% by hash mod 10 == 9)
    data/lpr_crops/resized/{filename}      crops resized to (94, 24) (W=94, H=24)

Train/val split for LPRNet is independent of the detector split — only enforces
no leakage by source (no detector-test images ever appear here).

Run with:
    python -m src.lprnet_data.build_dataset
    python -m src.lprnet_data.build_dataset --include-unverified
    python -m src.lprnet_data.build_dataset --skip-resize    # skip resize step
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import cv2
from tqdm import tqdm

from src.utils.paths import REPO_ROOT


LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
IMG_DIR = LPR_CROPS / "images"
RESIZED_DIR = LPR_CROPS / "resized"
LABELS_DS30 = LPR_CROPS / "labels_ds30.csv"
LABELS_DS31 = LPR_CROPS / "labels_ds31.csv"
LABELS_OCR = LPR_CROPS / "labels_ocr.csv"
OVERRIDES = LPR_CROPS / "verify_overrides.csv"

LABELS_MASTER = LPR_CROPS / "labels.csv"
TRAIN_TXT = LPR_CROPS / "lprnet_train.txt"
VAL_TXT = LPR_CROPS / "lprnet_val.txt"

LPRNET_W = 94
LPRNET_H = 24
TNKB_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$")
VAL_BUCKET = 9   # hash mod 10 == 9 → val (~10%)


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_overrides(path: Path) -> dict[str, str]:
    """filename → corrected_label (empty string means DROP)."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["filename"]] = row.get("corrected_label", "").strip().upper()
    return out


def split_bucket(filename: str) -> int:
    h = hashlib.sha1(filename.encode("utf-8")).hexdigest()
    return int(h[:4], 16) % 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--include-unverified",
        action="store_true",
        help="include OCR rows that were never manually checked",
    )
    p.add_argument("--skip-resize", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    overrides = load_overrides(OVERRIDES)
    if overrides:
        print(f"[build] {len(overrides)} manual overrides loaded")

    rows: list[dict] = []
    seen: set[str] = set()
    sources_seen: dict[str, int] = {}

    # 1. clean sources first (highest priority, never overridden by ocr)
    for path in (LABELS_DS30, LABELS_DS31):
        for r in load_csv(path):
            if r["filename"] in seen:
                continue
            override = overrides.get(r["filename"])
            if override == "":
                continue  # explicit drop
            label = override or r["label"]
            if not TNKB_RE.match(label):
                continue
            rows.append(
                {
                    "filename": r["filename"],
                    "label": label,
                    "source": r["source"],
                    "parse_method": "manual" if override else r["parse_method"],
                    "verified": "true",
                }
            )
            seen.add(r["filename"])
            sources_seen[r["source"]] = sources_seen.get(r["source"], 0) + 1

    # 2. OCR rows (only verified or include-unverified)
    n_unverified_skipped = 0
    n_dropped = 0
    for r in load_csv(LABELS_OCR):
        if r["filename"] in seen:
            continue
        override = overrides.get(r["filename"])
        if override == "":
            n_dropped += 1
            continue
        if override:
            label = override
            verified = "true"
            method = "manual"
        elif r.get("verified") == "true":
            # Self-verified row (e.g. filename-derived via promote_ds27_filenames).
            label = r["label"]
            verified = "true"
            method = r["parse_method"]
        else:
            if not args.include_unverified:
                n_unverified_skipped += 1
                continue
            label = r["label"]
            verified = r["verified"]
            method = r["parse_method"]
        if not TNKB_RE.match(label):
            continue
        rows.append(
            {
                "filename": r["filename"],
                "label": label,
                "source": r["source"],
                "parse_method": method,
                "verified": verified,
            }
        )
        seen.add(r["filename"])
        sources_seen[r["source"]] = sources_seen.get(r["source"], 0) + 1

    # Write master CSV
    rows.sort(key=lambda r: r["filename"])
    with LABELS_MASTER.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["filename", "label", "source", "parse_method", "verified"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # Write train/val splits
    train_rows = [r for r in rows if split_bucket(r["filename"]) != VAL_BUCKET]
    val_rows = [r for r in rows if split_bucket(r["filename"]) == VAL_BUCKET]
    TRAIN_TXT.write_text("\n".join(r["filename"] for r in train_rows) + "\n", encoding="utf-8")
    VAL_TXT.write_text("\n".join(r["filename"] for r in val_rows) + "\n", encoding="utf-8")

    # Resize step (writes (94, 24) JPGs into resized/)
    if not args.skip_resize:
        RESIZED_DIR.mkdir(parents=True, exist_ok=True)
        for r in tqdm(rows, desc="resize  ", ncols=80):
            src = IMG_DIR / r["filename"]
            dst = RESIZED_DIR / r["filename"]
            if dst.exists():
                continue
            img = cv2.imread(str(src))
            if img is None:
                print(f"[build] WARN unreadable {src}")
                continue
            resized = cv2.resize(img, (LPRNET_W, LPRNET_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), resized)

    print(f"\n[build] master labels  : {len(rows)} rows")
    for s, n in sorted(sources_seen.items()):
        print(f"[build]   {s}: {n}")
    if n_unverified_skipped:
        print(f"[build] skipped {n_unverified_skipped} unverified OCR rows (--include-unverified to keep)")
    if n_dropped:
        print(f"[build] dropped {n_dropped} rows via override deletion")
    print(f"[build] train/val      : {len(train_rows)} / {len(val_rows)}")
    print(f"[build] wrote {LABELS_MASTER}")
    print(f"[build] wrote {TRAIN_TXT} {VAL_TXT}")
    if not args.skip_resize:
        print(f"[build] resized crops at {RESIZED_DIR}")
    if len(rows) < 5000:
        print(f"\n[build] WARN only {len(rows)} verified labels — target is >= 5000")
        print("[build]      consider running OCR with more sources or accepting unverified rows")


if __name__ == "__main__":
    main()
