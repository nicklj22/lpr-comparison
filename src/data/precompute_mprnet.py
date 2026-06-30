"""Pre-compute MPRNet outputs over the training dataset.

This is the offline alternative to running MPRNet inside the training forward
pass (which costs ~10h/epoch on an RTX 4060 due to 16 tile forwards per batch).
By restoring all train/val/test images once and saving them to disk, C3/C4
cells train at ~C1 speed.

Pipeline:
    data/processed/images/{train,val,test}/*.jpg
        → MPRNet (frozen, tile-and-feather wrapper)
        → data/processed_mprestored/images/{train,val,test}/*.jpg (quality=95)

Labels are copied verbatim (same bbox coordinates apply to restored images).

Usage:
    python -m src.data.precompute_mprnet                       # all splits
    python -m src.data.precompute_mprnet --splits train val    # subset
    python -m src.data.precompute_mprnet --resume              # skip existing
    python -m src.data.precompute_mprnet --device cuda:0

Methodology note:
    The in-loop variant runs MPRNet AFTER YOLO's augment+letterbox at 640x640.
    The precompute variant runs MPRNet on the ORIGINAL-resolution image
    BEFORE augmentation. The augmentation pipeline then sees restored images
    (instead of raw → restoration during forward).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor

from src.models.mprnet_wrapper import MPRNetWrapper, load_mprnet_deblur
from src.utils.paths import LPR_DATA_ROOT


IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
JPEG_QUALITY = 95  # save quality for restored outputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-root",
        type=Path,
        default=LPR_DATA_ROOT,
        help="root directory containing processed/images/{train,val,test}/ (default: LPR_DATA_ROOT)",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    p.add_argument(
        "--mprnet-weights",
        type=Path,
        default=None,
        help="path to MPRNet checkpoint (default: checkpoints/mprnet_deblur.pth)",
    )
    p.add_argument(
        "--device",
        default=None,
        help="cuda:0 / cpu (default: auto)",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="MPRNet tile size (256x256)",
    )
    p.add_argument(
        "--overlap",
        type=int,
        default=32,
        help="MPRNet tile overlap in pixels (32 px)",
    )
    p.add_argument(
        "--tile-batch",
        type=int,
        default=8,
        help="number of tiles to stack into one MPRNet forward (default: 8). "
             "Higher = faster but more VRAM. 1 = original serial behavior.",
    )
    p.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="enable CUDA autocast around MPRNet forward (default: ON, ~1.5-2x speedup). "
             "Accumulators stay fp32 — feathering precision unchanged.",
    )
    p.add_argument(
        "--no-fp16",
        dest="fp16",
        action="store_false",
        help="disable autocast (forces fp32 throughout)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="skip images that already exist at the output path (idempotent)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process only the first N images per split (smoke test)",
    )
    return p.parse_args()


def restore_image(wrapper: MPRNetWrapper, img: Image.Image, device: torch.device) -> Image.Image:
    """Run a single PIL image through the MPRNet wrapper and return a PIL image.

    Robust to fp16 NaN/Inf: MPRNet's residual connections occasionally overflow
    under autocast and produce NaN in a small subset of pixels. nan_to_num
    replaces NaN→0 and ±Inf→{0,1} BEFORE clamping (clamp passes NaN through).
    """
    x = to_tensor(img).unsqueeze(0).to(device)  # (1, 3, H, W) in [0, 1]
    y = wrapper(x)
    y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
    return to_pil_image(y.squeeze(0).cpu())


def process_split(
    wrapper: MPRNetWrapper,
    device: torch.device,
    src_images_dir: Path,
    dst_images_dir: Path,
    src_labels_dir: Path,
    dst_labels_dir: Path,
    resume: bool,
    limit: int | None,
) -> tuple[int, int, float]:
    """Restore all images in src_images_dir → dst_images_dir; mirror labels.

    Returns (processed_count, skipped_count, elapsed_seconds).
    """
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        f for f in src_images_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMG_EXTS
    )
    if limit is not None:
        files = files[:limit]

    print(f"[precompute] {src_images_dir.name}: {len(files)} candidate images")

    processed = 0
    skipped = 0
    started = time.time()

    for i, src in enumerate(files):
        # Save as JPEG regardless of source format (consistent compression).
        dst = dst_images_dir / (src.stem + ".jpg")
        if resume and dst.exists():
            skipped += 1
        else:
            try:
                img = Image.open(src).convert("RGB")
            except Exception as exc:
                print(f"[precompute] WARN failed to read {src.name}: {exc}")
                continue
            restored = restore_image(wrapper, img, device)
            restored.save(dst, format="JPEG", quality=JPEG_QUALITY)
            processed += 1

        # Mirror the label file (cheap; do it on every iteration so partial
        # runs are still self-consistent).
        label_src = src_labels_dir / (src.stem + ".txt")
        if label_src.exists():
            label_dst = dst_labels_dir / (src.stem + ".txt")
            if not label_dst.exists():
                shutil.copy2(label_src, label_dst)

        if (i + 1) % 50 == 0 or (i + 1) == len(files):
            elapsed = time.time() - started
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            remaining = (len(files) - (i + 1)) / rate if rate > 0 else float("inf")
            print(
                f"[precompute]   {src_images_dir.name}: {i+1}/{len(files)} "
                f"(processed={processed}, skipped={skipped}) "
                f"rate={rate:.2f} img/s eta={remaining/60:.1f} min"
            )

    elapsed = time.time() - started
    return processed, skipped, elapsed


def main() -> int:
    args = parse_args()

    data_root: Path = args.data_root.resolve()
    src_root = data_root / "processed"
    dst_root = data_root / "processed_mprestored"

    if not src_root.exists():
        print(f"[precompute] ERROR source root {src_root} does not exist", file=sys.stderr)
        return 1

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"[precompute] device={device} src={src_root} dst={dst_root}")

    inner = load_mprnet_deblur(args.mprnet_weights)
    wrapper = MPRNetWrapper(
        inner,
        tile_size=args.tile_size,
        overlap=args.overlap,
        tile_batch=args.tile_batch,
        use_fp16=args.fp16,
    ).to(device)
    wrapper.eval()
    n_params = sum(p.numel() for p in wrapper.parameters())
    print(
        f"[precompute] MPRNet loaded: {n_params/1e6:.2f}M params "
        f"(tile={args.tile_size}, overlap={args.overlap}, "
        f"tile_batch={args.tile_batch}, fp16={args.fp16})"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    totals = {"processed": 0, "skipped": 0, "elapsed": 0.0}
    for split in args.splits:
        src_images = src_root / "images" / split
        src_labels = src_root / "labels" / split
        dst_images = dst_root / "images" / split
        dst_labels = dst_root / "labels" / split

        if not src_images.exists():
            print(f"[precompute] WARN {src_images} missing, skipping")
            continue

        processed, skipped, elapsed = process_split(
            wrapper, device,
            src_images, dst_images,
            src_labels, dst_labels,
            args.resume, args.limit,
        )
        totals["processed"] += processed
        totals["skipped"] += skipped
        totals["elapsed"] += elapsed
        print(
            f"[precompute] DONE {split}: processed={processed} skipped={skipped} "
            f"in {elapsed/60:.1f} min"
        )

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"[precompute] peak VRAM: {peak:.2f} GB")

    print(
        f"[precompute] TOTAL: processed={totals['processed']} skipped={totals['skipped']} "
        f"elapsed={totals['elapsed']/60:.1f} min"
    )
    print(f"[precompute] outputs at {dst_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
