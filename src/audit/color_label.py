"""Classify Indonesian plate background color via HSV thresholds.

Plate-color labels are required for split stratification (source x color).

Approach: for each image-label pair, take the LARGEST YOLO bbox, crop the
central 70% of that bbox (avoid text on edges), compute median HSV in OpenCV
convention (H in [0,180], S in [0,255], V in [0,255]). Classify by:

    black:  V < 80
    white:  S < 50 and V >= 150
    yellow: 18 <= H <= 38 and S >= 80
    red:    (H <= 10 or H >= 170) and S >= 80
    green:  40 <= H <= 85 and S >= 80
    other:  none of the above (manual review queue)

Outputs: data/audits/colors.csv with columns
    filename, split, source, color, h_med, s_med, v_med, n_boxes, bbox_w, bbox_h

Run with:
    python -m src.audit.color_label
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.paths import REPO_ROOT


TEAMMATE_DATA_DIR = REPO_ROOT / "dataset" / "dataset"
SPLITS = ("train", "val", "test")
SOURCE_PREFIX = re.compile(r"^(ds\d{2})__")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
INNER_FRACTION = 0.7  # take central 70% of bbox to avoid text/edge artifacts


def infer_source(filename: str) -> str:
    match = SOURCE_PREFIX.match(filename)
    return match.group(1) if match else "unknown"


def parse_label_file(path: Path) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        x, y, w, h = (float(p) for p in parts[1:])
        boxes.append((x, y, w, h))
    return boxes


def largest_bbox(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    return max(boxes, key=lambda b: b[2] * b[3])


def crop_bbox_inner(img: np.ndarray, bbox: tuple[float, float, float, float], inner: float) -> np.ndarray:
    H, W = img.shape[:2]
    cx, cy, bw, bh = bbox
    bw_inner = bw * inner
    bh_inner = bh * inner
    x0 = int(round((cx - bw_inner / 2) * W))
    y0 = int(round((cy - bh_inner / 2) * H))
    x1 = int(round((cx + bw_inner / 2) * W))
    y1 = int(round((cy + bh_inner / 2) * H))
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(W, max(x0 + 1, x1)); y1 = min(H, max(y0 + 1, y1))
    return img[y0:y1, x0:x1]


def classify_hsv(h_med: float, s_med: float, v_med: float) -> tuple[str, float]:
    """Return (color_label, confidence_in_[0,1])."""
    if v_med < 80:
        return "black", 1.0 - v_med / 80.0
    if s_med < 50 and v_med >= 150:
        return "white", min(1.0, (v_med - 150) / 105.0 + (50 - s_med) / 50.0)
    if s_med >= 80:
        if h_med <= 10 or h_med >= 170:
            return "red", min(1.0, s_med / 255.0)
        if 18 <= h_med <= 38:
            return "yellow", min(1.0, s_med / 255.0)
        if 40 <= h_med <= 85:
            return "green", min(1.0, s_med / 255.0)
    return "other", 0.0


def process_image(img_path: Path, label_path: Path) -> dict | None:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return None
    boxes = parse_label_file(label_path)
    bbox = largest_bbox(boxes)
    if bbox is None:
        return None
    crop = crop_bbox_inner(bgr, bbox, INNER_FRACTION)
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_med = float(np.median(hsv[:, :, 0]))
    s_med = float(np.median(hsv[:, :, 1]))
    v_med = float(np.median(hsv[:, :, 2]))
    color, conf = classify_hsv(h_med, s_med, v_med)
    H, W = bgr.shape[:2]
    return {
        "color": color,
        "h_med": round(h_med, 2),
        "s_med": round(s_med, 2),
        "v_med": round(v_med, 2),
        "confidence": round(conf, 3),
        "n_boxes": len(boxes),
        "bbox_w_px": int(round(bbox[2] * W)),
        "bbox_h_px": int(round(bbox[3] * H)),
    }


def main() -> None:
    rows: list[dict] = []
    by_color: dict[str, int] = {}
    for split in SPLITS:
        images_dir = TEAMMATE_DATA_DIR / split / "images"
        labels_dir = TEAMMATE_DATA_DIR / split / "labels"
        image_paths = [p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
        for img_path in tqdm(image_paths, desc=f"color {split}", ncols=80):
            label_path = labels_dir / (img_path.stem + ".txt")
            if not label_path.exists():
                continue
            result = process_image(img_path, label_path)
            if result is None:
                continue
            rows.append(
                {
                    "filename": img_path.name,
                    "split": split,
                    "source": infer_source(img_path.name),
                    **result,
                }
            )
            by_color[result["color"]] = by_color.get(result["color"], 0) + 1

    out_path = REPO_ROOT / "data" / "audits" / "colors.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_order = [
        "filename", "split", "source", "color",
        "h_med", "s_med", "v_med", "confidence",
        "n_boxes", "bbox_w_px", "bbox_h_px",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=field_order)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[color] wrote {len(rows)} rows to {out_path}")
    for color, n in sorted(by_color.items(), key=lambda kv: -kv[1]):
        print(f"[color] {color:8s} {n:5d}  ({n/max(len(rows),1):.1%})")


if __name__ == "__main__":
    main()
