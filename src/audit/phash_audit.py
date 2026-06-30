"""Detect train/test leakage via perceptual hashing.

The biggest leakage threat is the same plate appearing in both splits at
slightly different angles.

For every test image, compute its pHash and find any train+val image whose
pHash is within Hamming distance 5. Flagged pairs need manual review (or
trigger a re-split).

Run with:
    python -m src.audit.phash_audit                  # teammate splits
    python -m src.audit.phash_audit --source processed   # post-resplit
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import imagehash
from PIL import Image
from tqdm import tqdm

from src.utils.paths import REPO_ROOT


TEAMMATE_DATA_DIR = REPO_ROOT / "dataset" / "dataset"
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
SPLITS = ("train", "val", "test")
HAMMING_THRESHOLD = 5
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def compute_hashes(images_dir: Path, split: str) -> dict[str, imagehash.ImageHash]:
    paths = [p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    hashes: dict[str, imagehash.ImageHash] = {}
    for path in tqdm(paths, desc=f"phash {split}", ncols=80):
        try:
            with Image.open(path) as im:
                hashes[path.name] = imagehash.phash(im)
        except Exception as exc:
            print(f"[phash] WARN unreadable {path.name}: {exc}")
    return hashes


def find_leaks(
    test_hashes: dict[str, imagehash.ImageHash],
    trainval_hashes: dict[str, imagehash.ImageHash],
    threshold: int,
) -> list[dict]:
    leaks: list[dict] = []
    items = list(trainval_hashes.items())
    for test_name, test_h in tqdm(test_hashes.items(), desc="leak check", ncols=80):
        for tv_name, tv_h in items:
            d = test_h - tv_h
            if d <= threshold:
                leaks.append(
                    {"test_image": test_name, "trainval_image": tv_name, "hamming": int(d)}
                )
    return leaks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        choices=("teammate", "processed"),
        default="teammate",
        help="teammate = dataset/dataset/{split}/images, processed = data/processed/images/{split}",
    )
    parser.add_argument("--out-suffix", default="", help="optional suffix on output filenames")
    args = parser.parse_args()

    if args.source == "teammate":
        root = TEAMMATE_DATA_DIR
        split_dirs = {s: root / s / "images" for s in SPLITS}
    else:
        root = PROCESSED_DATA_DIR
        split_dirs = {s: root / "images" / s for s in SPLITS}

    print(f"[phash] source={args.source} root={root}")
    print(f"[phash] threshold = Hamming <= {HAMMING_THRESHOLD}")

    train_hashes = compute_hashes(split_dirs["train"], "train")
    val_hashes = compute_hashes(split_dirs["val"], "val")
    test_hashes = compute_hashes(split_dirs["test"], "test")

    trainval = {**train_hashes, **val_hashes}
    print(f"[phash] hashed: train={len(train_hashes)}, val={len(val_hashes)}, test={len(test_hashes)}")

    leaks = find_leaks(test_hashes, trainval, HAMMING_THRESHOLD)

    suffix = args.out_suffix or (f"_{args.source}" if args.source == "processed" else "")
    csv_path = REPO_ROOT / "data" / "audits" / f"phash_leakage{suffix}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["test_image", "trainval_image", "hamming"])
        writer.writeheader()
        writer.writerows(leaks)

    leaked_test_images = {leak["test_image"] for leak in leaks}
    summary = {
        "source": args.source,
        "threshold": HAMMING_THRESHOLD,
        "n_train": len(train_hashes),
        "n_val": len(val_hashes),
        "n_test": len(test_hashes),
        "n_leak_pairs": len(leaks),
        "n_test_images_with_leak": len(leaked_test_images),
        "leak_rate_test_images": len(leaked_test_images) / max(len(test_hashes), 1),
    }
    json_path = REPO_ROOT / "data" / "audits" / f"phash_summary{suffix}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[phash] {len(leaks)} leak pairs, "
        f"{len(leaked_test_images)} test images affected "
        f"({summary['leak_rate_test_images']:.2%})"
    )
    print(f"[phash] wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
