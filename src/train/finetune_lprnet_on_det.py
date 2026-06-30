"""Fine-tune LPRNet on per-config detector-output crops.

LPRNet is trained on ground-truth plate crops but
end-to-end evaluation passes detector-output crops, which have framing errors
and slight misalignment. After each detector finishes training, we:

  1. Run the detector on every TRAIN image that ALSO has a known plate string
     in `data/lpr_crops/labels.csv`.
  2. Match each prediction to the GT bbox; keep predictions with IoU >= 0.7.
  3. Crop the *predicted* bbox region from the original image.
  4. Fine-tune the base-LPRNet checkpoint on those crops paired with their
     known plate strings, at lr=1e-4 for ~30 epochs.

The result is a per-config LPRNet that is robust to the detector's specific
framing errors. Use only train+val LPRNet labels — never test (leakage).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

from src.models.lprnet import (
    BLANK_IDX,
    INPUT_H,
    INPUT_W,
    LPRNet,
    encode_label,
    IDX_TO_CHAR,
)
from src.train.train_lprnet import collate, evaluate
from src.utils.determinism import enable_determinism
from src.utils.paths import REPO_ROOT

# Side-effect import: registers `src.train.train_yolo._pre_hook` under its
# canonical dotted name so torch.load / YOLO() can resolve the restoration
# pre-hook pickled into C2/C3/C4 detector checkpoints.
# Must run before loading any detector .pt.
import src.train.train_yolo  # noqa: F401


PROCESSED = REPO_ROOT / "data" / "processed"
PROCESSED_MPRESTORED = REPO_ROOT / "data" / "processed_mprestored"
CONFIGS_DIR = REPO_ROOT / "configs"
LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
LABELS_CSV = LPR_CROPS / "labels.csv"
RUNS_ROOT = REPO_ROOT / "runs"

IOU_THRESHOLD = 0.7
FT_LR = 1e-4
FT_EPOCHS = 30
FT_BATCH = 32


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def yolo_to_xyxy(line: str, W: int, H: int) -> tuple[float, float, float, float] | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cx, cy, w, h = (float(p) for p in parts[1:5])
    except ValueError:
        return None
    return (
        (cx - w / 2.0) * W,
        (cy - h / 2.0) * H,
        (cx + w / 2.0) * W,
        (cy + h / 2.0) * H,
    )


def collect_finetune_crops(
    detector_weights: Path,
    labels_map: dict[str, str],
    config: str,
    mprnet_weights: Path | None = None,
    splits: tuple[str, ...] = ("train", "val"),
    device: str = "cuda:0",
    tile_batch: int = 16,
) -> list[tuple[np.ndarray, str]]:
    """Run the detector on (split) images that have known plate strings,
    keep matched predictions (IoU >= 0.7), return [(crop_bgr, plate_str), ...].

    Restoration MUST match e2e_eval: at eval the detector sees the
    restored image AND the recognizer crop is taken from the restored image
    (e2e_eval.py crops from `rest_bgr`). So here we apply the same restoration
    and crop from the restored image — otherwise the fine-tune trains LPRNet on
    raw-looking crops it never sees at eval, defeating the gap-closing purpose.

    MPRNet (C3/C4): read the offline precompute from data/processed_mprestored
    when present (the exact images the detector trained on) instead of re-running
    MPRNet; fall back to live MPRNet only if the precompute dir is absent.
    IAE-M (C2/C4): applied live with the trained weights pulled from the
    detector checkpoint.
    """
    from ultralytics import YOLO

    cell_cfg = yaml.safe_load(
        (CONFIGS_DIR / "cells" / f"{config}.yaml").read_text(encoding="utf-8")
    )
    use_mprnet = bool(cell_cfg["restoration"]["mprnet"])
    use_iaem = bool(cell_cfg["restoration"]["iae_m"])

    model = YOLO(str(detector_weights))
    # The checkpoint's pickled pre-hook re-applies IAE-M inside predict(); we
    # apply restoration ourselves (so we can crop from the restored image), so
    # strip it to avoid double-applying IAE-M for C2/C4.
    if hasattr(model, "model") and hasattr(model.model, "_forward_pre_hooks"):
        model.model._forward_pre_hooks.clear()

    # MPRNet source: prefer the offline precompute, else run live.
    use_mprestored = use_mprnet and PROCESSED_MPRESTORED.exists()
    mprnet_module = None
    if use_mprnet and not use_mprestored:
        from src.models.mprnet_wrapper import MPRNetWrapper, load_mprnet_deblur
        mprnet_module = MPRNetWrapper(
            load_mprnet_deblur(mprnet_weights), tile_batch=tile_batch, use_fp16=True
        ).to(device).eval()
        print(f"[ft] MPRNet precompute not found — running MPRNet live (fp16, tile_batch={tile_batch})")
    elif use_mprestored:
        print(f"[ft] using precomputed MPRNet images from {PROCESSED_MPRESTORED}")

    # IAE-M: extract trained weights from the detector checkpoint.
    iaem_module = None
    if use_iaem:
        from src.models.iae_m import IAEM
        iaem_module = IAEM().to(device).eval()
        state = torch.load(detector_weights, map_location="cpu", weights_only=False)
        ckpt_model = state.get("model") if isinstance(state, dict) else None
        if ckpt_model is not None and hasattr(ckpt_model, "iae_m"):
            iaem_module.load_state_dict(ckpt_model.iae_m.state_dict(), strict=True)
            print("[ft] IAE-M extracted from detector checkpoint")
        else:
            print("[ft] WARN IAE-M not found in detector checkpoint — using random init!")

    def restore(bgr: np.ndarray) -> np.ndarray:
        """Apply live MPRNet (only when no precompute) then IAE-M. Mirrors the
        restoration block in e2e_eval.py. No-op for C1."""
        if mprnet_module is None and iaem_module is None:
            return bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = (
            torch.from_numpy(rgb.astype(np.float32) / 255.0)
            .permute(2, 0, 1).unsqueeze(0).to(device)
        )
        with torch.no_grad():
            if mprnet_module is not None:
                x = torch.nan_to_num(
                    mprnet_module(x).detach(), nan=0.0, posinf=1.0, neginf=0.0
                )
            if iaem_module is not None:
                x = iaem_module(x)
        out = (x.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    crops: list[tuple[np.ndarray, str]] = []
    seen = 0  # detector-predict count, drives the periodic gc sweep below
    for split in splits:
        # Read BOTH images and labels from the same root: processed_mprestored
        # for C3/C4, else raw processed. The precompute mirrors labels, so GT
        # bboxes are identical either way (restoration preserves geometry).
        base_root = PROCESSED_MPRESTORED if use_mprestored else PROCESSED
        img_dir = base_root / "images" / split
        lbl_dir = base_root / "labels" / split
        if not img_dir.exists():
            continue
        files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for src in files:
            plate = labels_map.get(src.name)
            if plate is None:
                continue
            base = cv2.imread(str(src))
            if base is None:
                continue
            H, W = base.shape[:2]
            # GT bbox (largest). Normalized labels → valid for raw and restored
            # alike since restoration does not change image dimensions.
            gt: tuple[float, float, float, float] | None = None
            lbl_path = lbl_dir / (src.stem + ".txt")
            if lbl_path.exists():
                best_area = 0.0
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    bb = yolo_to_xyxy(line, W, H)
                    if bb is None:
                        continue
                    area = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
                    if area > best_area:
                        best_area = area
                        gt = bb
            if gt is None:
                continue
            # Restore (live MPRNet only if no precompute; IAE-M for C2/C4), then
            # run the detector on the restored image and crop from it.
            rest_bgr = restore(base)
            res = model.predict(source=rest_bgr, verbose=False, device=device)
            # Same Ultralytics Results cyclic-garbage leak as e2e_eval/latency: each
            # predict() retains a full-res orig_img via ref-cycles that CPython's gc
            # (fires on object-count, not bytes) is slow to reclaim → host-RAM thrash
            # over the ~4k-image harvest. Force a periodic sweep. Inert: only frees
            # finished Results; harvested crops are already copied into `crops`.
            seen += 1
            if seen % 200 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if not res:
                continue
            preds = res[0].boxes
            if preds is None or preds.xyxy is None:
                continue
            best_iou = 0.0
            best_xyxy = None
            for box in preds.xyxy.cpu().numpy():
                pred = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                iou = iou_xyxy(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_xyxy = pred
            if best_xyxy is None or best_iou < IOU_THRESHOLD:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in best_xyxy)
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(W, x2); y2 = min(H, y2)
            crop = rest_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append((crop, plate))
    return crops


class CropDataset(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, str]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, list[int], int]:
        crop, plate = self.items[idx]
        crop = cv2.resize(crop, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)
        target = encode_label(plate)
        return torch.from_numpy(crop), target, len(target)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-lprnet", type=Path, required=True)
    p.add_argument("--detector-config", choices=["C1", "C2", "C3", "C4"], required=True)
    p.add_argument("--detector-seed", type=int, choices=[0, 1, 2], required=True)
    p.add_argument("--detector-weights", type=Path, required=True)
    p.add_argument("--mprnet-weights", type=Path, default=None,
                   help="C3/C4 only; used only if data/processed_mprestored is absent "
                        "(default: checkpoints/mprnet_deblur.pth)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=FT_EPOCHS)
    p.add_argument("--batch", type=int, default=FT_BATCH)
    p.add_argument("--lr", type=float, default=FT_LR)
    p.add_argument("--tile-batch", type=int, default=16,
                   help="MPRNet tiles per GPU batch for the live-MPRNet fallback "
                        "(C3/C4 with no precompute dir). Default 16 mirrors e2e_eval; "
                        "use 8 on the 8 GB GPU (output-inert, avoids margin OOM on "
                        "large full-res images).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    enable_determinism(args.seed, warn_only=True)  # CTCLoss backward has no CUDA-deterministic impl

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[ft] device={device}")

    if not LABELS_CSV.exists():
        raise SystemExit(f"missing {LABELS_CSV} — run build_dataset first")
    if not args.base_lprnet.exists():
        raise SystemExit(f"missing base LPRNet weights at {args.base_lprnet}")
    if not args.detector_weights.exists():
        raise SystemExit(f"missing detector weights at {args.detector_weights}")

    # Build filename → plate map. lpr_crops filenames are like `dsXX__name.jpg`;
    # the detector image filenames in processed/ ALSO have the dsXX__ prefix
    # (set by copy_processed.py). So we match directly on filename.
    labels_map: dict[str, str] = {}
    with LABELS_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["label"]:
                labels_map[row["filename"]] = row["label"]
    print(f"[ft] {len(labels_map)} candidate filename→label mappings")

    print("[ft] running detector on train+val to harvest matched crops (IoU >= 0.7)...")
    crops = collect_finetune_crops(
        args.detector_weights,
        labels_map,
        config=args.detector_config,
        mprnet_weights=args.mprnet_weights,
        splits=("train", "val"),
        device=device,
        tile_batch=args.tile_batch,
    )
    print(f"[ft] harvested {len(crops)} crops")
    if len(crops) < 100:
        print("[ft] WARN <100 crops — fine-tune will not generalize. Check IoU threshold and label coverage.")

    # 90/10 split for finetune train/val
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(crops))
    val_n = max(1, len(crops) // 10)
    val_idx = set(perm[:val_n].tolist())
    train_items = [crops[i] for i in range(len(crops)) if i not in val_idx]
    val_items = [crops[i] for i in val_idx]

    train_ds = CropDataset(train_items)
    val_ds = CropDataset(val_items)
    dl_args = dict(
        batch_size=args.batch,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **dl_args)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_args)

    model = LPRNet().to(device)
    state = torch.load(args.base_lprnet, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    optim = Adam(model.parameters(), lr=args.lr)

    name = f"lprnet_ft_{args.detector_config}_seed{args.detector_seed}"
    run_dir = RUNS_ROOT / name
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "log.csv"
    log_path.write_text("epoch,train_loss,val_cer,val_acc\n", encoding="utf-8")

    best_cer = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        nb = 0
        for imgs, targets, target_lengths in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            log_probs = model(imgs)
            input_lengths = torch.full(
                (log_probs.shape[1],), log_probs.shape[0], dtype=torch.long, device=device
            )
            loss = F.ctc_loss(
                log_probs, targets, input_lengths, target_lengths,
                blank=BLANK_IDX, zero_infinity=True,
            )
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            running += loss.item()
            nb += 1
        train_loss = running / max(nb, 1)
        metrics = evaluate(model, val_loader, device)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{epoch},{train_loss:.4f},{metrics['val_cer']:.4f},{metrics['val_acc']:.4f}\n")
        print(
            f"[ft] ep {epoch:3d}/{args.epochs} loss={train_loss:.4f} "
            f"val_cer={metrics['val_cer']:.4f} val_acc={metrics['val_acc']:.4f}"
        )
        torch.save(model.state_dict(), weights_dir / "last.pt")
        if metrics["val_cer"] < best_cer:
            best_cer = metrics["val_cer"]
            torch.save(model.state_dict(), weights_dir / "best.pt")

    summary = {
        "detector_config": args.detector_config,
        "detector_seed": args.detector_seed,
        "n_crops": len(crops),
        "best_val_cer": best_cer,
        "save_dir": str(run_dir),
    }
    (run_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ft] DONE. best val CER={best_cer:.4f}")


if __name__ == "__main__":
    main()
