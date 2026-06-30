"""Re-split the dataset stratified on source x plate color.

Stratifies on source AND color, regenerating the split rather than patching.

Inputs:
    data/audits/manifest.csv  (from src.data.manifest)
    data/audits/colors.csv    (from src.audit.color_label)

Outputs:
    data/splits/train.txt     full relative paths (from data/processed root)
    data/splits/val.txt
    data/splits/test.txt
    data/splits/splits.csv    columns: path, split, source, color

Stratification: 70/15/15 by combined (source, color) key. Strata with fewer
than MIN_PER_STRATUM samples are demoted to source-only (color set to '_small').
random_state=42 throughout.

Run with:
    python -m src.data.split
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.utils.paths import REPO_ROOT


AUDITS_DIR = REPO_ROOT / "data" / "audits"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

TEST_FRAC = 0.15
VAL_FRAC = 0.15  # of the entire dataset, taken from the train+val pool
SEED = 42
MIN_PER_STRATUM = 4  # below this, demote color to "_small"


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    manifest_path = AUDITS_DIR / "manifest.csv"
    colors_path = AUDITS_DIR / "colors.csv"
    if not manifest_path.exists():
        raise SystemExit(f"missing {manifest_path} — run `python -m src.data.manifest` first")
    if not colors_path.exists():
        raise SystemExit(f"missing {colors_path} — run `python -m src.audit.color_label` first")

    manifest = {row["filename"]: row for row in load_csv(manifest_path)}
    colors = {row["filename"]: row for row in load_csv(colors_path)}

    rows: list[dict] = []
    missing_color = 0
    for fname, m in manifest.items():
        c = colors.get(fname)
        if c is None:
            missing_color += 1
            continue
        rows.append(
            {
                "filename": fname,
                "source": m["source"],
                "color": c["color"],
                "old_split": m["split"],
            }
        )
    if missing_color:
        print(f"[split] WARN {missing_color} files missing color labels (skipped)")

    # Demote rare strata to source__small
    counts = Counter((r["source"], r["color"]) for r in rows)
    for r in rows:
        if counts[(r["source"], r["color"])] < MIN_PER_STRATUM:
            r["color"] = "_small"
    counts = Counter((r["source"], r["color"]) for r in rows)

    # After demotion, any stratum with < MIN_FOR_3WAY members can't be 3-way
    # stratified safely. Force those rows into train and stratify the rest.
    # MIN_FOR_3WAY=4 so the second split (val carve) also has >=2 in each side.
    MIN_FOR_3WAY = 4
    forced_train: list[dict] = []
    splittable: list[dict] = []
    for r in rows:
        if counts[(r["source"], r["color"])] < MIN_FOR_3WAY:
            forced_train.append(r)
        else:
            splittable.append(r)

    print(f"[split] {len(rows)} usable rows across {len(counts)} (source, color) strata")
    for k, n in sorted(counts.items()):
        marker = "  (-> train)" if n < MIN_FOR_3WAY else ""
        print(f"  {k[0]:>6s} x {k[1]:<8s} : {n:5d}{marker}")
    if forced_train:
        print(f"[split] {len(forced_train)} rows in tiny strata (<{MIN_FOR_3WAY}) forced into train")

    strata = [f"{r['source']}__{r['color']}" for r in splittable]

    trainval_rows, test_rows = train_test_split(
        splittable, test_size=TEST_FRAC, stratify=strata, random_state=SEED
    )
    trainval_strata = [f"{r['source']}__{r['color']}" for r in trainval_rows]
    val_size = VAL_FRAC / (1.0 - TEST_FRAC)  # fraction of trainval
    train_rows, val_rows = train_test_split(
        trainval_rows, test_size=val_size, stratify=trainval_strata, random_state=SEED
    )
    train_rows = list(train_rows) + forced_train

    print(
        f"[split] new sizes: train={len(train_rows)} ({len(train_rows)/len(rows):.1%}), "
        f"val={len(val_rows)} ({len(val_rows)/len(rows):.1%}), "
        f"test={len(test_rows)} ({len(test_rows)/len(rows):.1%})"
    )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    def write_split(name: str, items: list[dict]) -> None:
        path = SPLITS_DIR / f"{name}.txt"
        # Path stored relative to data/processed (where copy_processed.py will land them)
        with path.open("w", encoding="utf-8") as fh:
            for r in sorted(items, key=lambda x: x["filename"]):
                fh.write(f"images/{name}/{r['filename']}\n")
        print(f"[split] wrote {path} ({len(items)} entries)")

    write_split("train", train_rows)
    write_split("val", val_rows)
    write_split("test", test_rows)

    splits_csv = SPLITS_DIR / "splits.csv"
    all_rows = (
        [{**r, "split": "train"} for r in train_rows]
        + [{**r, "split": "val"} for r in val_rows]
        + [{**r, "split": "test"} for r in test_rows]
    )
    all_rows.sort(key=lambda r: r["filename"])
    with splits_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["filename", "split", "source", "color", "old_split"]
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"[split] wrote {splits_csv} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
