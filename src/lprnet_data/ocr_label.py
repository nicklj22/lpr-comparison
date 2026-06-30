"""Auto-label plate crops from ds25-ds29 (train+val only) using EasyOCR.

ds25-ds29 are full vehicle images (640x640 after Roboflow preprocessing) with
YOLO bbox labels marking the plate region. Filenames do NOT encode plate strings
(except a few in ds27, which OCR will read like any other image).

Pipeline per image:
  1. Read YOLO label, take the largest bbox (highest confidence plate region).
  2. Crop the plate region with a small margin (default 0.04 of bbox dim).
  3. Run EasyOCR with allowlist = digits + uppercase letters.
  4. Concatenate detected texts, strip non-alphanumerics, uppercase.
  5. Filter against TNKB regex `^[A-Z]{1,2}\\d{1,4}[A-Z]{1,3}$`.
  6. If pass: row with verified=false (needs manual review later).
     If fail: row with empty label, needs_verify=true (manual annotation queue).

Critical (leakage): we ONLY iterate train + val. The detector test
split is NEVER used as LPRNet training data — that would leak test plate strings
into LPRNet weights and inflate end-to-end metrics.

Outputs:
    data/lpr_crops/images/{source}__{stem}.jpg     plate crops (NOT resized — final
                                                   resize happens in build_dataset)
    data/lpr_crops/labels_ocr.csv                  filename,label,source,parse_method,verified

Run with:
    python -m src.lprnet_data.ocr_label
    python -m src.lprnet_data.ocr_label --no-gpu      # CPU mode
    python -m src.lprnet_data.ocr_label --limit 100   # smoke test
    python -m src.lprnet_data.ocr_label --splits train  # train only
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.data.parse_ds30_filenames import FILENAME_RE, parse_plate
from src.utils.paths import REPO_ROOT


PROCESSED = REPO_ROOT / "data" / "processed"
SOURCE_PREFIX_RE = re.compile(r"^ds\d{2}__")
LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
OUT_IMG_DIR = LPR_CROPS / "images"
OUT_LABELS_CSV = LPR_CROPS / "labels_ocr.csv"
MANIFEST_CSV = REPO_ROOT / "data" / "audits" / "manifest.csv"

TNKB_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$")
# Search anywhere in the OCR output for a TNKB-shaped substring.
# Real Indonesian plates often have registration dates ("09 23") and dealer
# stickers crammed into the same crop, so we extract rather than match-exact.
TNKB_SEARCH = re.compile(r"([A-Z]{1,2})(\d{1,4})([A-Z]{1,3})")
ALLOWED = re.compile(r"[^A-Z0-9]")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CROP_MARGIN_FRAC = 0.04  # 4% extra around bbox to give OCR breathing room


def extract_tnkb(joined: str) -> str | None:
    """Find the longest TNKB-shaped substring inside `joined`, or None.

    Indonesian plates contain `<area:1-2 letters><number:1-4 digits><series:1-3 letters>`.
    OCR output often has trailing date digits ('09 23') and noise that we must skip.
    Among all candidate matches we prefer the LONGEST since shorter ones are
    typically prefixes of the true plate.
    """
    best: str | None = None
    for m in TNKB_SEARCH.finditer(joined):
        candidate = m.group(0)
        if best is None or len(candidate) > len(best):
            best = candidate
    if best is None or not TNKB_RE.match(best):
        return None
    return best


def load_manifest() -> dict[str, str]:
    """filename → source (ds25..ds29)."""
    src_map: dict[str, str] = {}
    with MANIFEST_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            src_map[row["filename"]] = row["source"]
    return src_map


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, W: int, H: int) -> tuple[int, int, int, int]:
    x1 = (cx - w / 2.0) * W
    y1 = (cy - h / 2.0) * H
    x2 = (cx + w / 2.0) * W
    y2 = (cy + h / 2.0) * H
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def largest_bbox(label_path: Path, W: int, H: int) -> tuple[int, int, int, int] | None:
    """Return the largest bbox in pixels (x1,y1,x2,y2) — None if no boxes."""
    if not label_path.exists():
        return None
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cx, cy, w, h = (float(p) for p in parts[1:5])
        except ValueError:
            continue
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h, W, H)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if best is None or area > best[0]:
            best = (area, (x1, y1, x2, y2))
    return None if best is None else best[1]


def crop_with_margin(img: np.ndarray, bbox: tuple[int, int, int, int], margin: float) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    mx = int(round(bw * margin))
    my = int(round(bh * margin))
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(W, x2 + mx)
    y2 = min(H, y2 + my)
    return img[y1:y2, x1:x2]


def ocr_to_plate(reader, crop: np.ndarray) -> str:
    """Run EasyOCR and concatenate all alphanumeric output. Empty string if nothing."""
    results = reader.readtext(
        crop,
        allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        detail=0,
        paragraph=False,
    )
    joined = "".join(results).upper()
    return ALLOWED.sub("", joined)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val", "test"],
        help="splits to OCR (default: train val — test EXCLUDED for leakage prevention)",
    )
    p.add_argument("--no-gpu", action="store_true", help="force CPU EasyOCR")
    p.add_argument("--limit", type=int, default=None, help="cap total images for smoke test")
    p.add_argument(
        "--include-low-confidence",
        action="store_true",
        help="keep rows that fail TNKB regex (label='', needs_verify=true)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if "test" in args.splits:
        print(
            "[ocr] WARN you included test split — this will LEAK test plate strings "
            "into LPRNet training. Continuing because you asked, but reconsider."
        )

    if not MANIFEST_CSV.exists():
        raise SystemExit(f"missing {MANIFEST_CSV} — run `python -m src.data.manifest` first")

    src_map = load_manifest()
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    print("[ocr] loading EasyOCR reader (downloads model on first run)...")
    import easyocr  # heavy import — defer until we know we need it

    reader = easyocr.Reader(["en"], gpu=not args.no_gpu, verbose=False)

    rows: list[dict] = []
    n_seen = 0
    n_no_bbox = 0
    n_unreadable = 0
    n_pass = 0
    n_fail_regex = 0
    n_external = 0  # ds30/ds31 already handled

    for split in args.splits:
        img_dir = PROCESSED / "images" / split
        lbl_dir = PROCESSED / "labels" / split
        if not img_dir.exists():
            print(f"[ocr] WARN missing {img_dir}")
            continue
        files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)

        for src_path in tqdm(files, desc=f"ocr/{split:5s}", ncols=80):
            n_seen += 1
            if args.limit is not None and n_seen > args.limit:
                break

            source = src_map.get(src_path.name)
            if source is None:
                # Filename not in manifest — should not happen post-resplit
                n_external += 1
                continue
            if source not in {"ds25", "ds26", "ds27", "ds28", "ds29"}:
                n_external += 1
                continue

            img = cv2.imread(str(src_path))
            if img is None:
                n_unreadable += 1
                continue
            H, W = img.shape[:2]

            bbox = largest_bbox(lbl_dir / (src_path.stem + ".txt"), W, H)
            if bbox is None:
                n_no_bbox += 1
                continue

            crop = crop_with_margin(img, bbox, CROP_MARGIN_FRAC)
            if crop.size == 0:
                n_unreadable += 1
                continue

            # Fast path: many ds27 files have plate-encoded filenames.
            # Strip `dsNN__` prefix first then try the same regex as ds30.
            stem_no_src = SOURCE_PREFIX_RE.sub("", src_path.name)
            filename_plate = parse_plate(stem_no_src)
            if filename_plate is not None:
                final_label = filename_plate
                method = "filename"
                verified = "true"
                n_pass += 1
            else:
                joined = ocr_to_plate(reader, crop)
                plate = extract_tnkb(joined)
                if plate is not None:
                    final_label = plate
                    method = "ocr"
                    verified = "false"  # OCR is never trusted without verify
                    n_pass += 1
                else:
                    n_fail_regex += 1
                    if not args.include_low_confidence:
                        continue
                    final_label = ""
                    method = "ocr"
                    verified = "false"

            # Filenames in data/processed already have the source prefix
            # (e.g., `ds25__01-image_*.jpg`); don't double it.
            out_name = src_path.name if src_path.name.startswith(f"{source}__") else f"{source}__{src_path.name}"
            out_path = OUT_IMG_DIR / out_name
            cv2.imwrite(str(out_path), crop)

            rows.append(
                {
                    "filename": out_name,
                    "label": final_label,
                    "source": source,
                    "parse_method": method,
                    "verified": verified,
                }
            )

        if args.limit is not None and n_seen > args.limit:
            break

    OUT_LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_LABELS_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["filename", "label", "source", "parse_method", "verified"]
        )
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["filename"]))

    print(f"\n[ocr] images seen     : {n_seen}")
    print(f"[ocr] not in manifest : {n_external}")
    print(f"[ocr] missing bbox    : {n_no_bbox}")
    print(f"[ocr] unreadable      : {n_unreadable}")
    print(f"[ocr] OCR passed TNKB : {n_pass}")
    print(f"[ocr] OCR failed TNKB : {n_fail_regex}")
    print(f"[ocr] rows written    : {len(rows)}")
    print(f"[ocr] wrote {OUT_LABELS_CSV}")
    print()
    print("[ocr] NEXT: open data/lpr_crops/labels_ocr.csv, manually verify a")
    print("[ocr]       sample (>= 10%), then run")
    print("[ocr]       `python -m src.lprnet_data.verify_helper` for an HTML index.")


if __name__ == "__main__":
    main()
