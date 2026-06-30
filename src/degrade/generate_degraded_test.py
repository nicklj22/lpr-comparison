"""Generate the 6 test subsets ONCE with seed=42 and write them to disk.

Degraded sets must be generated once and reused across all configs/seeds.
On-the-fly degradation breaks fairness because each seed/config sees different
pixel values.

Subsets:
    clean        identity copy
    motion_blur  MotionBlur(blur_limit=(7, 21))
    low_light    RandomGamma(gamma_limit=(150, 300)) + GaussNoise
    rain_haze    RandomFog(fog_coef_lower=0.6)
    low_res      Downscale(scale_min=0.35, scale_max=0.5) bilinear
    compression  ImageCompression(quality_lower=15, quality_upper=50)

Reads:
    data/processed/images/test/        (post-Phase-3 test split)
    data/processed/labels/test/        (copied unchanged into each subset — line 83)
    configs/degrade.yaml               (transform params; single source of truth)

Writes:
    data/degraded_test/{subset}/images/{filename}
    data/degraded_test/{subset}/labels/{stem}.txt
    data/degraded_test/_preview/grid.png        (6 transforms x N samples — human gate)

Reproducibility (lines 285-286): one albumentations.Compose per subset with
seed=42, sorted iteration over filenames.

Run with:
    python -m src.degrade.generate_degraded_test
    python -m src.degrade.generate_degraded_test --preview-only      # only the grid
    python -m src.degrade.generate_degraded_test --subsets low_light # specific subsets
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.utils.paths import REPO_ROOT


PROCESSED_TEST_IMG = REPO_ROOT / "data" / "processed" / "images" / "test"
PROCESSED_TEST_LBL = REPO_ROOT / "data" / "processed" / "labels" / "test"
DEGRADED_ROOT = REPO_ROOT / "data" / "degraded_test"
CONFIG_PATH = REPO_ROOT / "configs" / "degrade.yaml"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
PREVIEW_N = 6   # number of sample images in the grid


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def build_compose(transforms: list[dict], seed: int) -> A.Compose:
    """Construct an albumentations.Compose from a YAML-described transform list."""
    pipeline: list = []
    for t in transforms:
        cls = getattr(A, t["name"])
        pipeline.append(cls(**t.get("kwargs", {})))
    return A.Compose(pipeline, seed=seed)


def iter_test_images() -> list[Path]:
    return sorted(p for p in PROCESSED_TEST_IMG.iterdir() if p.suffix.lower() in IMG_EXTS)


def write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # imwrite with .jpg uses default quality 95 — fine for clean/blur/light/rain/lowres.
    # The compression subset is intentionally re-encoded by Albumentations so
    # we save with quality 95 here too (the JPEG artifacts are baked into the array).
    cv2.imwrite(str(path), img)


def materialize_subset(name: str, transforms: list[dict], seed: int) -> None:
    out_img = DEGRADED_ROOT / name / "images"
    out_lbl = DEGRADED_ROOT / name / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    if name == "clean" or not transforms:
        for src in tqdm(iter_test_images(), desc=f"{name:11s}", ncols=80):
            shutil.copy2(src, out_img / src.name)
        copy_labels(out_lbl)
        return

    compose = build_compose(transforms, seed=seed)
    for src in tqdm(iter_test_images(), desc=f"{name:11s}", ncols=80):
        bgr = cv2.imread(str(src))
        if bgr is None:
            print(f"[degrade] WARN unreadable {src}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = compose(image=rgb)["image"]
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        write_image(out_img / src.name, out_bgr)
    copy_labels(out_lbl)


def copy_labels(out_lbl_dir: Path) -> None:
    """Labels are identical across all 6 subsets — degradation never moves bboxes."""
    n = 0
    for src in PROCESSED_TEST_LBL.iterdir():
        if src.suffix.lower() != ".txt":
            continue
        dst = out_lbl_dir / src.name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        shutil.copy2(src, dst)
        n += 1
    if n:
        print(f"[degrade]   copied {n} labels into {out_lbl_dir.name}/")


def render_preview(cfg: dict, sample_n: int = PREVIEW_N) -> Path:
    """6-row preview grid: one row per subset, sample_n columns of test images.

    Uses the same seed for stability so the same N images appear every time.
    Critical for the low_light human gate.
    """
    images = iter_test_images()
    rng = np.random.default_rng(cfg["seed"])
    chosen = sorted(rng.choice(images, size=min(sample_n, len(images)), replace=False).tolist())
    print(f"[preview] sampling {len(chosen)} images for the grid")

    subset_names = list(cfg["subsets"].keys())
    rows: list[list[np.ndarray]] = []
    for name in subset_names:
        cfg_subset = cfg["subsets"][name]
        if not cfg_subset["transforms"]:
            row = [cv2.imread(str(p)) for p in chosen]
        else:
            compose = build_compose(cfg_subset["transforms"], seed=cfg["seed"])
            row = []
            for p in chosen:
                bgr = cv2.imread(str(p))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out = compose(image=rgb)["image"]
                row.append(cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        rows.append(row)

    H = 200
    resized_rows = []
    for row in rows:
        resized = []
        for img in row:
            if img is None:
                resized.append(np.zeros((H, H, 3), dtype=np.uint8))
                continue
            scale = H / img.shape[0]
            new_w = int(round(img.shape[1] * scale))
            resized.append(cv2.resize(img, (new_w, H), interpolation=cv2.INTER_AREA))
        resized_rows.append(resized)

    col_widths = [max(row[i].shape[1] for row in resized_rows) for i in range(len(chosen))]
    label_w = 140
    canvas = np.full(
        (H * len(rows), label_w + sum(col_widths), 3),
        255,
        dtype=np.uint8,
    )
    for r, (name, row) in enumerate(zip(subset_names, resized_rows)):
        cv2.putText(
            canvas,
            name,
            (8, r * H + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        x = label_w
        for c, img in enumerate(row):
            canvas[r * H : r * H + img.shape[0], x : x + img.shape[1]] = img
            x += col_widths[c]

    out_path = DEGRADED_ROOT / "_preview" / "grid.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    print(f"[preview] wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=None,
        help="subset names to generate (default = all)",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="only render the preview grid; skip materializing subsets",
    )
    args = parser.parse_args()

    if not PROCESSED_TEST_IMG.exists():
        raise SystemExit(
            f"missing {PROCESSED_TEST_IMG} — run `python -m src.data.copy_processed` first"
        )

    cfg = load_config()
    seed = cfg["seed"]

    render_preview(cfg)
    if args.preview_only:
        return

    targets = args.subsets or list(cfg["subsets"].keys())
    for name in targets:
        if name not in cfg["subsets"]:
            print(f"[degrade] unknown subset {name!r}, skipping")
            continue
        materialize_subset(name, cfg["subsets"][name]["transforms"], seed=seed)

    print("\n[degrade] done")
    print(f"[degrade] preview: {DEGRADED_ROOT / '_preview' / 'grid.png'}")
    print("[degrade] HUMAN GATE: open the preview grid and verify low_light is usable.")
    print("[degrade]   if too dark, edit configs/degrade.yaml gamma_limit to [120, 220]")
    print("[degrade]   and re-run: python -m src.degrade.generate_degraded_test --subsets low_light")


if __name__ == "__main__":
    main()
