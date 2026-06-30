"""Extract plate crops + ground-truth strings from ds31 (Kaggle LMDB extract).

ds31 images are ALREADY plate crops (typical aspect ~3-4:1, e.g., 1296x361).
Each `images/{stem}.jpg` has a corresponding `labels/{stem}.txt` whose first
line is the plate string with optional spaces, e.g.:

    D 5568 UB    →   D5568UB
    EA 1439 H    →   EA1439H

Contributes ~1280 verified labels toward the ≥ 5K target.

Validation: stripped string must match TNKB regex `^[A-Z]{1,2}\\d{1,4}[A-Z]{1,3}$`.

Outputs:
    data/lpr_crops/images/ds31__{stem}.jpg     copies of original images
    data/lpr_crops/labels_ds31.csv             with rows: filename,label,source,parse_method,verified

Run with:
    python -m src.data.parse_ds31_labels
"""
from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

from tqdm import tqdm

from src.utils.paths import REPO_ROOT


DS31_ROOT = REPO_ROOT / "dataset" / "raw_data" / "kaggle" / "ds31_extracted"
DS31_IMG_DIR = DS31_ROOT / "images"
DS31_LBL_DIR = DS31_ROOT / "labels"
LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
OUT_IMG_DIR = LPR_CROPS / "images"
OUT_LABELS_CSV = LPR_CROPS / "labels_ds31.csv"

TNKB_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$")
# Match `<area> <number> <series>` optionally followed by `<mm> <yy>` registration date.
PARTS_RE = re.compile(
    r"^([A-Z]{1,2})\s+(\d{1,4})\s+([A-Z]{1,3})(?:\s+\d{1,2}\s+\d{2,4})?\s*$"
)


def normalize(raw: str) -> str | None:
    """`D 5568 UB` → `D5568UB`; also strips `<mm> <yy>` suffix.

    Returns None if it doesn't match TNKB.
    """
    s = raw.strip().upper()
    # Try the parts-with-optional-date pattern first
    m = PARTS_RE.match(s)
    if m:
        plate = f"{m.group(1)}{m.group(2)}{m.group(3)}"
        if TNKB_RE.match(plate):
            return plate
    # Fallback: just strip whitespace
    flat = re.sub(r"\s+", "", s)
    if TNKB_RE.match(flat):
        return flat
    return None


def main() -> None:
    if not DS31_IMG_DIR.exists():
        raise SystemExit(f"missing {DS31_IMG_DIR}")
    if not DS31_LBL_DIR.exists():
        raise SystemExit(f"missing {DS31_LBL_DIR}")

    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    n_total = 0
    n_no_label = 0
    n_bad_label = 0

    files = sorted(p for p in DS31_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for src in tqdm(files, desc="ds31      ", ncols=80):
        n_total += 1
        lbl_path = DS31_LBL_DIR / (src.stem + ".txt")
        if not lbl_path.exists():
            n_no_label += 1
            continue
        raw = lbl_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        if not raw:
            n_no_label += 1
            continue
        plate = normalize(raw[0])
        if plate is None:
            n_bad_label += 1
            continue
        out_name = f"ds31__{src.name}"
        out_path = OUT_IMG_DIR / out_name
        if not out_path.exists():
            shutil.copy2(src, out_path)
        rows.append(
            {
                "filename": out_name,
                "label": plate,
                "source": "ds31",
                "parse_method": "labelfile",
                "verified": "true",
            }
        )

    OUT_LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_LABELS_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["filename", "label", "source", "parse_method", "verified"]
        )
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["filename"]))

    print(f"\n[ds31] total seen        : {n_total}")
    print(f"[ds31] missing label file: {n_no_label}")
    print(f"[ds31] bad label format  : {n_bad_label}")
    print(f"[ds31] ground-truth labels: {len(rows)}")
    print(f"[ds31] wrote {OUT_LABELS_CSV}")


if __name__ == "__main__":
    main()
