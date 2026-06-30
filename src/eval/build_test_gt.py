"""Build the TEST-set ground-truth answer key for end-to-end evaluation.

The LPRNet training labels (`data/lpr_crops/labels.csv`) were built from
train+val ONLY, deliberately keeping test plate strings out of recognizer
training (leakage prevention). Consequence: `e2e_eval` has NO
ground-truth plate strings for the test split — every `gt_str` comes back ""
and `plate_accuracy` is silently 0 for every one of the 72 cells. This script
fills that gap.

It builds a SEPARATE answer key for the 1231 test images:
    data/lpr_crops/labels_test.csv          filename,label,source,parse_method,verified
    data/lpr_crops/test_crops/{filename}    cropped plate region for human review

`labels_test.csv` is kept OUT of `build_dataset.py` so it can NEVER feed LPRNet
training. Only `e2e_eval` reads it (plus `verify_test_overrides.csv` from the
verify server's --test mode). The join key is the full test-image filename, so
it lines up 1:1 with what e2e_eval iterates in `data/degraded_test/*/images/`.

Per image (clean test subset = identity transform, best OCR quality):
  1. source from filename prefix (`dsNN__`).
  2. largest GT bbox -> crop with a small margin.
  3. filename fast-path: ds30-style dated, then ds27-style bare-plate.
  4. else EasyOCR + TNKB-substring extract (verified=false; needs review).
  5. else empty label (a worklist row for manual annotation).

EVERY test image gets a row (even OCR failures, with label="") so the verify
UI shows a complete 1231-image worklist.

Run (data-prep — assistant may run this; it is NOT training/eval):
    python -m src.eval.build_test_gt --limit 20   # smoke
    python -m src.eval.build_test_gt              # full 1231
    python -m src.eval.build_test_gt --no-gpu     # CPU EasyOCR

Then verify in the browser (same UI as the training labels):
    python -m src.lprnet_data.verify_helper --test
    python scripts/verify_server.py --test
    open http://127.0.0.1:8765/verify_test_index.html
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
from tqdm import tqdm

from src.data.parse_ds30_filenames import parse_plate
from src.lprnet_data.ocr_label import (
    CROP_MARGIN_FRAC,
    IMG_EXTS,
    crop_with_margin,
    extract_tnkb,
    largest_bbox,
    ocr_to_plate,
)
from src.lprnet_data.promote_ds27_filenames import parse_bare_plate
from src.utils.paths import REPO_ROOT


# Clean (identity) test subset gives the cleanest crops for OCR; its filenames
# and labels match every other subset and data/processed/images/test exactly.
CLEAN_IMG_DIR = REPO_ROOT / "data" / "degraded_test" / "clean" / "images"
CLEAN_LBL_DIR = REPO_ROOT / "data" / "degraded_test" / "clean" / "labels"
LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
TEST_CROPS_DIR = LPR_CROPS / "test_crops"
OUT_LABELS_CSV = LPR_CROPS / "labels_test.csv"

SOURCE_PREFIX_RE = re.compile(r"^(ds\d{2})__")


def source_of(filename: str) -> str:
    m = SOURCE_PREFIX_RE.match(filename)
    return m.group(1) if m else "unknown"


def label_from_filename(filename: str) -> str | None:
    """Try both deterministic filename conventions before OCR.

    ds30-style dated `<idx>-<area>-<num>-<series>-<mm>-<yy>` (after stripping the
    `dsNN__` source prefix), then ds27-style bare-plate `<PLATE>_<ext>`.
    """
    stem_no_src = SOURCE_PREFIX_RE.sub("", filename)
    plate = parse_plate(stem_no_src)
    if plate is not None:
        return plate
    return parse_bare_plate(filename)  # handles the dsNN__ prefix itself


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--no-gpu", action="store_true", help="force CPU EasyOCR")
    p.add_argument("--limit", type=int, default=None, help="cap images for smoke test")
    p.add_argument(
        "--no-ocr",
        action="store_true",
        help="filename fast-paths only; leave the rest empty (skip EasyOCR load)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not CLEAN_IMG_DIR.exists():
        raise SystemExit(f"missing {CLEAN_IMG_DIR} — generate the degraded test set first")

    files = sorted(p for p in CLEAN_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit is not None:
        files = files[: args.limit]
    print(f"[test-gt] {len(files)} test images from {CLEAN_IMG_DIR}")

    reader = None
    if not args.no_ocr:
        print("[test-gt] loading EasyOCR reader (downloads model on first run)...")
        import easyocr  # heavy import — defer until needed

        reader = easyocr.Reader(["en"], gpu=not args.no_gpu, verbose=False)

    TEST_CROPS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    n_filename = 0
    n_ocr_pass = 0
    n_ocr_fail = 0
    n_no_bbox = 0
    n_unreadable = 0

    for src in tqdm(files, desc="test-gt", ncols=80):
        name = src.name
        source = source_of(name)

        img = cv2.imread(str(src))
        if img is None:
            n_unreadable += 1
            continue
        H, W = img.shape[:2]

        bbox = largest_bbox(CLEAN_LBL_DIR / (src.stem + ".txt"), W, H)
        if bbox is None:
            n_no_bbox += 1
            crop = img  # no GT box (shouldn't happen on test) — crop whole frame
        else:
            crop = crop_with_margin(img, bbox, CROP_MARGIN_FRAC)
        if crop.size == 0:
            crop = img

        # Save the review crop under the SAME name as the test image so the CSV
        # filename, the HTML <img>, and e2e_eval's src.name all line up.
        cv2.imwrite(str(TEST_CROPS_DIR / name), crop)

        plate = label_from_filename(name)
        if plate is not None:
            label, method, verified = plate, "filename", "true"
            n_filename += 1
        elif reader is not None:
            joined = ocr_to_plate(reader, crop)
            extracted = extract_tnkb(joined)
            if extracted is not None:
                label, method, verified = extracted, "ocr", "false"
                n_ocr_pass += 1
            else:
                label, method, verified = "", "ocr", "false"
                n_ocr_fail += 1
        else:
            label, method, verified = "", "none", "false"
            n_ocr_fail += 1

        rows.append(
            {
                "filename": name,
                "label": label,
                "source": source,
                "parse_method": method,
                "verified": verified,
            }
        )

    with OUT_LABELS_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["filename", "label", "source", "parse_method", "verified"]
        )
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["filename"]))

    n_with_label = sum(1 for r in rows if r["label"])
    print(f"\n[test-gt] images processed   : {len(rows)}")
    print(f"[test-gt] filename-derived    : {n_filename}  (verified=true)")
    print(f"[test-gt] OCR passed TNKB     : {n_ocr_pass}  (verified=false, review)")
    print(f"[test-gt] OCR failed / empty  : {n_ocr_fail}  (label='', annotate)")
    print(f"[test-gt] missing GT bbox     : {n_no_bbox}")
    print(f"[test-gt] unreadable images   : {n_unreadable}")
    print(f"[test-gt] rows WITH a label   : {n_with_label} / {len(rows)}")
    print(f"[test-gt] wrote {OUT_LABELS_CSV}")
    print(f"[test-gt] crops at {TEST_CROPS_DIR}")
    print()
    print("[test-gt] NEXT — verify in the browser:")
    print("[test-gt]   python -m src.lprnet_data.verify_helper --test")
    print("[test-gt]   python scripts/verify_server.py --test")
    print("[test-gt]   open http://127.0.0.1:8765/verify_test_index.html")


if __name__ == "__main__":
    main()
