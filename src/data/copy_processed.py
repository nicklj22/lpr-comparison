"""Materialize the new splits as copies under data/processed/{images,labels}/{train,val,test}/.

Reads:
    data/splits/splits.csv  (columns: filename, split, source, color, old_split)

Source images and labels live under:
    dataset/dataset/{old_split}/{images,labels}/{filename or filename_stem.txt}

Idempotent: if the destination already exists with the same size, skip.

Run with:
    python -m src.data.copy_processed
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

from tqdm import tqdm

from src.utils.paths import REPO_ROOT


TEAMMATE_DATA_DIR = REPO_ROOT / "dataset" / "dataset"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def load_splits() -> list[dict]:
    path = SPLITS_DIR / "splits.csv"
    if not path.exists():
        raise SystemExit(f"missing {path} — run `python -m src.data.split` first")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def safe_copy(src: Path, dst: Path) -> str:
    """Return one of: 'copied', 'skipped', 'missing'."""
    if not src.exists():
        return "missing"
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return "skipped"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "copied"


def main() -> None:
    rows = load_splits()
    counts = {"copied": 0, "skipped": 0, "missing": 0}
    misses: list[str] = []
    for r in tqdm(rows, desc="copy", ncols=80):
        fname = r["filename"]
        old_split = r["old_split"]
        new_split = r["split"]
        stem = Path(fname).stem

        src_img = TEAMMATE_DATA_DIR / old_split / "images" / fname
        dst_img = PROCESSED_DIR / "images" / new_split / fname
        s_img = safe_copy(src_img, dst_img)

        src_lbl = TEAMMATE_DATA_DIR / old_split / "labels" / f"{stem}.txt"
        dst_lbl = PROCESSED_DIR / "labels" / new_split / f"{stem}.txt"
        s_lbl = safe_copy(src_lbl, dst_lbl)

        for s in (s_img, s_lbl):
            counts[s] += 1
        if s_img == "missing":
            misses.append(str(src_img))
        if s_lbl == "missing":
            misses.append(str(src_lbl))

    print(f"[copy] copied={counts['copied']} skipped={counts['skipped']} missing={counts['missing']}")
    if misses:
        print("[copy] first 10 missing files:")
        for m in misses[:10]:
            print(f"  {m}")


if __name__ == "__main__":
    main()
