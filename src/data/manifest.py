"""Build a manifest of every image in the teammate-prepared splits.

The teammate's harmonized filenames carry a `dsNN__` prefix that identifies
the source dataset. We use that to populate `source` without re-reading raw_data.

Output: `data/audits/manifest.csv` with columns
    filename, split, source

Run with:
    python -m src.data.manifest
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from src.utils.paths import REPO_ROOT


SOURCE_PREFIX = re.compile(r"^(ds\d{2})__")
TEAMMATE_DATA_DIR = REPO_ROOT / "dataset" / "dataset"
SPLITS = ("train", "val", "test")


def infer_source(filename: str) -> str:
    match = SOURCE_PREFIX.match(filename)
    return match.group(1) if match else "unknown"


def build_manifest() -> list[dict]:
    rows: list[dict] = []
    for split in SPLITS:
        images_dir = TEAMMATE_DATA_DIR / split / "images"
        if not images_dir.is_dir():
            print(f"[manifest] skipping {split}: {images_dir} does not exist")
            continue
        for path in sorted(images_dir.iterdir()):
            if not path.is_file():
                continue
            rows.append(
                {
                    "filename": path.name,
                    "split": split,
                    "source": infer_source(path.name),
                }
            )
    return rows


def main() -> None:
    rows = build_manifest()
    out_path = REPO_ROOT / "data" / "audits" / "manifest.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["filename", "split", "source"])
        writer.writeheader()
        writer.writerows(rows)

    by_split: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for row in rows:
        by_split[row["split"]] = by_split.get(row["split"], 0) + 1
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1

    print(f"[manifest] wrote {len(rows)} rows to {out_path}")
    print(f"[manifest] by split:  {sorted(by_split.items())}")
    print(f"[manifest] by source: {sorted(by_source.items())}")


if __name__ == "__main__":
    main()
