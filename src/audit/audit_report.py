"""Aggregate Phase-2 audit outputs into a single markdown report.

Reads (where present):
  data/audits/label_format.json
  data/audits/verify_split.json
  data/audits/colors.csv
  data/audits/phash_summary.json
  data/audits/manifest.csv

Writes:
  data/audits/audit_report.md

Each input is optional — the report degrades gracefully if a stage hasn't run.

Run with:
    python -m src.audit.audit_report
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.utils.paths import REPO_ROOT


AUDITS_DIR = REPO_ROOT / "data" / "audits"


def _safe_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_csv_rows(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def section_label_format(data: dict | None) -> list[str]:
    lines = ["## Label format audit", ""]
    if data is None:
        lines.append("_label_format.json not present — `python -m src.audit.label_format_audit` not yet run._")
        return lines
    lines.append(f"Sampled {data['samples_per_split']} labels per split.")
    lines.append("")
    lines.append("| split | files | sampled | empty | boxes | issues | status |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|")
    for s in data["splits"]:
        status = "OK" if s.get("ok") else "FAIL"
        lines.append(
            f"| {s['split']} | {s.get('files_total', '?')} | "
            f"{s.get('files_sampled', '?')} | {s.get('files_empty', '?')} | "
            f"{s.get('boxes_inspected', '?')} | {len(s.get('issues', []))} | "
            f"{status} |"
        )
    return lines


def section_verify_split(data: dict | None) -> list[str]:
    lines = ["## Split verification", ""]
    if data is None:
        lines.append("_verify_split.json not present._")
        return lines
    lines.append("| split | images | labels | parity | unique sizes | sources |")
    lines.append("|---|---:|---:|:---:|---:|---|")
    for s in data["splits"]:
        srcs = ", ".join(f"{k}={v}" for k, v in s["sources"].items())
        lines.append(
            f"| {s['split']} | {s['n_images']} | {s['n_labels']} | "
            f"{'OK' if s['parity_ok'] else 'FAIL'} | {s['n_unique_sizes']} | {srcs} |"
        )
    return lines


def section_colors(rows: list[dict] | None) -> list[str]:
    lines = ["## Plate color labels", ""]
    if rows is None:
        lines.append("_colors.csv not present — `python -m src.audit.color_label` not yet run._")
        return lines
    by_color: Counter[str] = Counter()
    by_color_split: dict[str, Counter[str]] = {}
    by_color_source: dict[str, Counter[str]] = {}
    for r in rows:
        color = r["color"]
        split = r["split"]
        source = r["source"]
        by_color[color] += 1
        by_color_split.setdefault(split, Counter())[color] += 1
        by_color_source.setdefault(source, Counter())[color] += 1
    total = max(len(rows), 1)
    lines.append(f"Total classified: **{len(rows)}**")
    lines.append("")
    lines.append("### Overall distribution")
    lines.append("| color | count | pct |")
    lines.append("|---|---:|---:|")
    for color, n in by_color.most_common():
        lines.append(f"| {color} | {n} | {n/total:.1%} |")
    lines.append("")
    lines.append("### By split")
    all_colors = sorted(by_color)
    header = "| split | " + " | ".join(all_colors) + " |"
    sep = "|---|" + "---:|" * len(all_colors)
    lines.append(header)
    lines.append(sep)
    for split in ("train", "val", "test"):
        if split not in by_color_split:
            continue
        cells = " | ".join(str(by_color_split[split].get(c, 0)) for c in all_colors)
        lines.append(f"| {split} | {cells} |")
    lines.append("")
    lines.append("### By source")
    lines.append(header.replace("split", "source"))
    lines.append(sep)
    for source in sorted(by_color_source):
        cells = " | ".join(str(by_color_source[source].get(c, 0)) for c in all_colors)
        lines.append(f"| {source} | {cells} |")
    return lines


def section_phash(data: dict | None) -> list[str]:
    lines = ["## pHash leakage check", ""]
    if data is None:
        lines.append("_phash_summary.json not present — `python -m src.audit.phash_audit` not yet run._")
        return lines
    lines.append(f"Threshold: Hamming distance ≤ **{data['threshold']}**")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append(f"| hashed (train) | {data['n_train']} |")
    lines.append(f"| hashed (val) | {data['n_val']} |")
    lines.append(f"| hashed (test) | {data['n_test']} |")
    lines.append(f"| leak pairs | {data['n_leak_pairs']} |")
    lines.append(f"| test images with leak | {data['n_test_images_with_leak']} |")
    lines.append(f"| leak rate (test images) | {data['leak_rate_test_images']:.2%} |")
    lines.append("")
    if data["leak_rate_test_images"] > 0.005:
        lines.append("> **WARNING:** leak rate > 0.5%. A re-split is mandatory.")
    else:
        lines.append("> Leak rate within acceptable bound (≤ 0.5%).")
    return lines


def section_manifest(rows: list[dict] | None) -> list[str]:
    lines = ["## Manifest summary", ""]
    if rows is None:
        lines.append("_manifest.csv not present._")
        return lines
    by_split: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    for r in rows:
        by_split[r["split"]] += 1
        by_source[r["source"]] += 1
    lines.append(f"Total rows: **{len(rows)}**")
    lines.append("")
    lines.append("By split: " + ", ".join(f"{k}={v}" for k, v in sorted(by_split.items())))
    lines.append("")
    lines.append("By source: " + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    return lines


def main() -> None:
    sections: list[str] = [
        f"# Dataset audit report",
        "",
        f"_Generated: {datetime.now().isoformat(timespec='seconds')}_",
        "",
        f"Source: prepared splits at `dataset/dataset/{{train,val,test}}/`",
        "",
    ]
    sections += section_manifest(_safe_csv_rows(AUDITS_DIR / "manifest.csv"))
    sections.append("")
    sections += section_label_format(_safe_json(AUDITS_DIR / "label_format.json"))
    sections.append("")
    sections += section_verify_split(_safe_json(AUDITS_DIR / "verify_split.json"))
    sections.append("")
    sections += section_colors(_safe_csv_rows(AUDITS_DIR / "colors.csv"))
    sections.append("")
    sections += section_phash(_safe_json(AUDITS_DIR / "phash_summary.json"))
    sections.append("")

    out_path = AUDITS_DIR / "audit_report.md"
    out_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"[audit_report] wrote {out_path}")


if __name__ == "__main__":
    main()
