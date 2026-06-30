"""Promote ds27 OCR rows whose filenames encode the plate string.

ds27 has multiple filename conventions. The original `ocr_label.py` fast-path
catches the ds30-style `<idx>-<area>-<num>-<series>-<mm>-<yy>` pattern (~554
rows). It misses the simpler bare-plate convention `<PLATE>_<ext>.rf.<hash>.<ext>`
(e.g. `ds27__A1036HZ_PNG.rf.<hash>.jpg`), which produces ~434 additional rows.

Sample manual audit on those 434:
- 67.7% had OCR labels matching the filename plate (good — confirmed).
- 32.3% had OCR labels disagreeing with the filename (e.g. AB3230X read as X3230AB
  due to plate angle / OCR ordering errors). Filename is authoritative.

This script reads `labels_ocr.csv`, detects ds27 OCR rows matching the bare-plate
pattern, replaces their label with the parsed plate string, sets
`parse_method=filename` and `verified=true`, and writes the file back. Idempotent.

Run with:
    python -m src.lprnet_data.promote_ds27_filenames
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

from src.utils.paths import REPO_ROOT


LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
LABELS_OCR_CSV = LPR_CROPS / "labels_ocr.csv"

SOURCE_PREFIX_RE = re.compile(r"^ds\d{2}__")
# Bare-plate at start of stem: 1-2 area letters, 1-4 digits, 1-3 series letters,
# followed by `_` (separator before `_PNG.rf.<hash>...` or similar).
BARE_PLATE_RE = re.compile(r"^([A-Z]{1,2})[-_ ]?(\d{1,4})[-_ ]?([A-Z]{1,3})_")
TNKB_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$")


def parse_bare_plate(filename: str) -> str | None:
    stem_no_src = SOURCE_PREFIX_RE.sub("", filename)
    m = BARE_PLATE_RE.match(stem_no_src)
    if not m:
        return None
    plate = f"{m.group(1)}{m.group(2)}{m.group(3)}".upper()
    if not TNKB_RE.match(plate):
        return None
    return plate


def main() -> None:
    if not LABELS_OCR_CSV.exists():
        raise SystemExit(f"missing {LABELS_OCR_CSV}")

    with LABELS_OCR_CSV.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    n_promoted = 0
    n_label_changed = 0
    n_already_filename = 0

    for r in rows:
        if r["source"] != "ds27":
            continue
        if r["parse_method"] == "filename":
            n_already_filename += 1
            continue
        plate = parse_bare_plate(r["filename"])
        if plate is None:
            continue
        if r["label"] != plate:
            n_label_changed += 1
        r["label"] = plate
        r["parse_method"] = "filename"
        r["verified"] = "true"
        n_promoted += 1

    fieldnames = ["filename", "label", "source", "parse_method", "verified"]
    with LABELS_OCR_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    sys.stdout.reconfigure(encoding="utf-8")
    print(f"[promote ds27] rows promoted ocr -> filename: {n_promoted}")
    print(f"[promote ds27]   of which label corrected   : {n_label_changed}")
    print(f"[promote ds27] ds27 already-filename rows   : {n_already_filename}")


if __name__ == "__main__":
    main()
