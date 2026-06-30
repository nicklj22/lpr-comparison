"""Sample random YOLO labels per split and assert format correctness.

All labels must have class_id=0 (single class) and bbox values normalized
to (0, 1].

Run with:
    python -m src.audit.label_format_audit
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from src.utils.paths import REPO_ROOT


TEAMMATE_DATA_DIR = REPO_ROOT / "dataset" / "dataset"
SPLITS = ("train", "val", "test")
SAMPLES_PER_SPLIT = 50


def parse_label_file(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}: malformed line {line!r} (got {len(parts)} fields)")
        cls = int(parts[0])
        x, y, w, h = (float(p) for p in parts[1:])
        boxes.append((cls, x, y, w, h))
    return boxes


def audit_split(split: str, rng: random.Random) -> dict:
    labels_dir = TEAMMATE_DATA_DIR / split / "labels"
    label_paths = sorted(labels_dir.glob("*.txt"))
    if not label_paths:
        return {"split": split, "ok": False, "error": f"no labels at {labels_dir}"}

    sample = rng.sample(label_paths, k=min(SAMPLES_PER_SPLIT, len(label_paths)))
    issues: list[str] = []
    n_boxes = 0
    n_files_empty = 0
    for path in sample:
        boxes = parse_label_file(path)
        if not boxes:
            n_files_empty += 1
            issues.append(f"empty: {path.name}")
            continue
        for cls, x, y, w, h in boxes:
            n_boxes += 1
            if cls != 0:
                issues.append(f"non-zero class={cls} in {path.name}")
            for name, val in (("x", x), ("y", y), ("w", w), ("h", h)):
                if not (0.0 <= val <= 1.0):
                    issues.append(f"out-of-range {name}={val:.4f} in {path.name}")
    return {
        "split": split,
        "files_total": len(label_paths),
        "files_sampled": len(sample),
        "files_empty": n_files_empty,
        "boxes_inspected": n_boxes,
        "issues": issues,
        "ok": len(issues) == 0,
    }


def main() -> None:
    rng = random.Random(42)
    report = {"samples_per_split": SAMPLES_PER_SPLIT, "splits": []}
    for split in SPLITS:
        result = audit_split(split, rng)
        report["splits"].append(result)
        status = "OK" if result.get("ok") else "FAIL"
        print(
            f"[label_format] {split}: {status} "
            f"({result.get('files_sampled', 0)}/{result.get('files_total', 0)} sampled, "
            f"{result.get('boxes_inspected', 0)} boxes, "
            f"{len(result.get('issues', []))} issues)"
        )
        for issue in result.get("issues", [])[:10]:
            print(f"  - {issue}")

    out_path = REPO_ROOT / "data" / "audits" / "label_format.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[label_format] wrote {out_path}")


if __name__ == "__main__":
    main()
