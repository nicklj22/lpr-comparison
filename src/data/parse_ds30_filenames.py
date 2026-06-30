"""Extract plate crops + ground-truth strings from ds30 (Roboflow alphanumeric).

ds30 images are ALREADY plate crops (typical aspect ~2.5-3:1, e.g., 738x273).
Filenames encode the plate string:

    1-E-3977-QM-09-19_jpeg.rf.10457fcdf5ec63d6e5feb9346ded4274.jpg
    └─┬─┘ │ └─┬─┘ └┬┘  └┬┘ └┬┘                                    │
      idx area num series month year                              ext

    plate = f"{area}{num}{series}"  → "E3977QM"

ds30's bbox labels are CHARACTER-level (37 classes 0-9, A-Z, v) — NOT plate-region
boxes — so we use the whole image as the plate crop.

Target ≥ 5K verified plate crops; ds30 alone yields ~500 high-confidence
crops; ds31 + OCR fill the rest.

Validation: parsed plate must match TNKB regex `^[A-Z]{1,2}\\d{1,4}[A-Z]{1,3}$`.
Files with non-conforming filenames (e.g., date-stamp style
`20171212_124357_jpg.rf.*.jpg`) are skipped — those need OCR.

Outputs:
    data/lpr_crops/images/ds30__{stem}.jpg     copies of original images
    data/lpr_crops/labels_ds30.csv             with rows: filename,label,source,parse_method,verified

Run with:
    python -m src.data.parse_ds30_filenames
"""
from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

from tqdm import tqdm

from src.utils.paths import REPO_ROOT


DS30_ROOT = REPO_ROOT / "dataset" / "raw_data" / "roboflow" / "ds30"
DS30_SPLITS = ("train", "valid", "test")
LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
OUT_IMG_DIR = LPR_CROPS / "images"
OUT_LABELS_CSV = LPR_CROPS / "labels_ds30.csv"

# Match `<idx>-<area>-<num>-<series>-<mm>-<yy>_<ext>.rf.<hash>.<ext>`
FILENAME_RE = re.compile(
    r"^(?P<idx>\d+)-(?P<area>[A-Z]+)-(?P<num>\d+)-(?P<series>[A-Z]+)-(?P<mm>\d+)-(?P<yy>\d+)"
    r"_(?:jpe?g|png)\.rf\.[0-9a-f]+\.(?:jpe?g|png)$",
    re.IGNORECASE,
)
TNKB_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$")


def parse_plate(filename: str) -> str | None:
    m = FILENAME_RE.match(filename)
    if not m:
        return None
    plate = f"{m['area'].upper()}{m['num']}{m['series'].upper()}"
    if not TNKB_RE.match(plate):
        return None
    return plate


def main() -> None:
    if not DS30_ROOT.exists():
        raise SystemExit(f"missing {DS30_ROOT}")

    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    n_total = 0
    n_skipped_regex = 0
    n_skipped_tnkb = 0

    for split in DS30_SPLITS:
        img_dir = DS30_ROOT / split / "images"
        if not img_dir.exists():
            print(f"[ds30] WARN missing {img_dir}")
            continue
        files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for src in tqdm(files, desc=f"ds30/{split:5s}", ncols=80):
            n_total += 1
            plate = parse_plate(src.name)
            if plate is None:
                m = FILENAME_RE.match(src.name)
                if m is None:
                    n_skipped_regex += 1
                else:
                    n_skipped_tnkb += 1
                continue
            out_name = f"ds30__{src.name}"
            out_path = OUT_IMG_DIR / out_name
            if not out_path.exists():
                shutil.copy2(src, out_path)
            rows.append(
                {
                    "filename": out_name,
                    "label": plate,
                    "source": "ds30",
                    "parse_method": "filename",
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

    print(f"\n[ds30] total seen     : {n_total}")
    print(f"[ds30] skipped (no regex match) : {n_skipped_regex}")
    print(f"[ds30] skipped (failed TNKB)    : {n_skipped_tnkb}")
    print(f"[ds30] ground-truth labels      : {len(rows)}")
    print(f"[ds30] wrote {OUT_LABELS_CSV}")
    print(f"[ds30] crops at {OUT_IMG_DIR}")


if __name__ == "__main__":
    main()
