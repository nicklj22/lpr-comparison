"""Verify image/label parity, dimension distribution, and source distribution per split.

Checks that image count matches label count.

Run with:
    python -m src.audit.verify_split
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

from src.utils.paths import REPO_ROOT


TEAMMATE_DATA_DIR = REPO_ROOT / "dataset" / "dataset"
SPLITS = ("train", "val", "test")
SOURCE_PREFIX = re.compile(r"^(ds\d{2})__")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def infer_source(filename: str) -> str:
    match = SOURCE_PREFIX.match(filename)
    return match.group(1) if match else "unknown"


def verify_split(split: str) -> dict:
    images_dir = TEAMMATE_DATA_DIR / split / "images"
    labels_dir = TEAMMATE_DATA_DIR / split / "labels"

    image_paths = [p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    label_paths = sorted(labels_dir.glob("*.txt"))

    image_stems = {p.stem for p in image_paths}
    label_stems = {p.stem for p in label_paths}

    images_without_labels = sorted(image_stems - label_stems)
    labels_without_images = sorted(label_stems - image_stems)

    sources: Counter[str] = Counter()
    sizes: Counter[tuple[int, int]] = Counter()
    for path in image_paths:
        sources[infer_source(path.name)] += 1
        try:
            with Image.open(path) as im:
                sizes[im.size] += 1
        except Exception as exc:
            sources[f"_unreadable_{type(exc).__name__}"] += 1

    return {
        "split": split,
        "n_images": len(image_paths),
        "n_labels": len(label_paths),
        "parity_ok": image_stems == label_stems,
        "images_without_labels": images_without_labels[:20],
        "labels_without_images": labels_without_images[:20],
        "sources": dict(sources.most_common()),
        "size_distribution_top10": [
            {"size": f"{w}x{h}", "count": c} for (w, h), c in sizes.most_common(10)
        ],
        "n_unique_sizes": len(sizes),
    }


def main() -> None:
    report = {"splits": []}
    for split in SPLITS:
        result = verify_split(split)
        report["splits"].append(result)
        print(
            f"[verify_split] {split}: {result['n_images']} images, {result['n_labels']} labels, "
            f"parity={'OK' if result['parity_ok'] else 'FAIL'}, "
            f"sources={result['sources']}, "
            f"unique_sizes={result['n_unique_sizes']}"
        )

    out_path = REPO_ROOT / "data" / "audits" / "verify_split.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verify_split] wrote {out_path}")


if __name__ == "__main__":
    main()
