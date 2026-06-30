"""Standalone per-stage latency profile (≥1000 images, 50-step warmup,
mean ± std per stage).

Different from `e2e_eval.py` — this script disables Ultralytics' internal
verbose timing, runs in a tight loop, and reports cleaner numbers for the
Cost section of the paper. e2e_eval still records timings per cell, but those
include CSV-write overhead and are not warmup-stabilized.

Usage:
    python -m src.eval.latency --config C3 \
        --detector runs/C3_seed0/weights/best.pt \
        --lprnet  runs/lprnet_seed0/weights/best.pt
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from src.models.lprnet import INPUT_H, INPUT_W, LPRNet
from src.utils.determinism import enable_determinism
from src.utils.paths import REPO_ROOT

# Side-effect import: registers `src.train.train_yolo._pre_hook` under its
# canonical dotted name so YOLO()/torch.load can resolve the restoration pre-hook
# pickled into C2/C4 detector checkpoints.
# Must run before loading any detector .pt below.
import src.train.train_yolo  # noqa: F401


PROCESSED_TEST = REPO_ROOT / "data" / "processed" / "images" / "test"
RESULTS_DIR = REPO_ROOT / "results" / "latency"
WARMUP = 50
N_DEFAULT = 1000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["C1", "C2", "C3", "C4"], required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--lprnet", type=Path, required=True)
    p.add_argument("--mprnet-weights", type=Path, default=None)
    p.add_argument("--n", type=int, default=N_DEFAULT)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tile-batch", type=int, default=16,
                   help="MPRNet tiles per GPU batch (C3/C4). Default 16; lower to 8 "
                        "to fit large full-res images in 8 GB VRAM (mirrors the eval "
                        "OOM guard). Latency scales near-linearly with batch, so the "
                        "per-image timing stays representative.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Mirror e2e_eval's determinism handling EXACTLY so the measured latency
    # reflects how the pipeline ACTUALLY runs at eval. Strict
    # cudnn.deterministic=True bans cuDNN's fast conv kernels → the frozen MPRNet
    # runs ~3.25x slower (~6s vs ~1.84s/640²); without this relaxation latency.py
    # would OVERSTATE C3/C4 restoration cost and skew the RQ4 Pareto x-axis.
    # warn_only so no non-deterministic op raises; benchmark stays False on purpose
    # (autotuning thrashes at ~96% VRAM, measured 10x slower detector).
    enable_determinism(args.seed, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[latency] config={args.config} device={device} n={args.n}")

    cell_cfg = yaml.safe_load(
        (REPO_ROOT / "configs" / "cells" / f"{args.config}.yaml").read_text(encoding="utf-8")
    )
    use_mprnet = cell_cfg["restoration"]["mprnet"]
    use_iaem = cell_cfg["restoration"]["iae_m"]

    from ultralytics import YOLO
    det = YOLO(str(args.detector))
    # C2/C4 checkpoints carry a pickled IAE-M forward-pre-hook that re-applies
    # restoration inside predict(). This script applies restoration EXTERNALLY
    # (timed as the restore stage), so clear the hook or IAE-M runs twice and
    # inflates det_ms (mirrors e2e_eval.py:205).
    if hasattr(det, "model") and hasattr(det.model, "_forward_pre_hooks"):
        det.model._forward_pre_hooks.clear()

    mprnet_module = None
    iaem_module = None
    if use_mprnet:
        from src.models.mprnet_wrapper import MPRNetWrapper, load_mprnet_deblur
        # Match e2e_eval's MPRNet config exactly (tile_batch=16 + fp16) so the
        # measured restoration latency reflects how MPRNet actually runs at eval.
        # Defaults (tile_batch=1, fp16=False) would overstate C3/C4 cost.
        mprnet_module = MPRNetWrapper(
            load_mprnet_deblur(args.mprnet_weights), tile_batch=args.tile_batch, use_fp16=True
        ).to(device).eval()
    if use_iaem:
        from src.models.iae_m import IAEM
        iaem_module = IAEM().to(device).eval()
        # Try to extract IAE-M from detector checkpoint
        try:
            state = torch.load(args.detector, map_location="cpu", weights_only=False)
            model_state = state.get("model", None)
            if hasattr(model_state, "iae_m"):
                iaem_module.load_state_dict(model_state.iae_m.state_dict(), strict=True)
        except Exception:
            pass

    lprnet = LPRNet().to(device).eval()
    lprnet.load_state_dict(torch.load(args.lprnet, map_location=device, weights_only=True), strict=True)

    files = sorted(p for p in PROCESSED_TEST.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[: args.n + WARMUP]
    if len(files) < args.n + WARMUP:
        print(f"[latency] WARN only {len(files)} test images; running with what we have")

    is_cuda = "cuda" in device
    rest_times: list[float] = []
    det_times: list[float] = []
    rec_times: list[float] = []

    for i, src in enumerate(files):
        bgr = cv2.imread(str(src))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_mprnet or use_iaem:
            x = (
                torch.from_numpy(rgb.astype(np.float32) / 255.0)
                .permute(2, 0, 1).unsqueeze(0).to(device)
            )
            with torch.no_grad():
                if use_mprnet:
                    # nan_to_num guard mirrors e2e_eval (fp16 residual overflow)
                    x = torch.nan_to_num(
                        mprnet_module(x).detach(), nan=0.0, posinf=1.0, neginf=0.0
                    )
                if use_iaem:
                    x = iaem_module(x)
            rest_img = (x.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            rest_bgr = cv2.cvtColor(rest_img, cv2.COLOR_RGB2BGR)
        else:
            rest_bgr = bgr
        if is_cuda:
            torch.cuda.synchronize()
        rest_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        preds = det.predict(source=rest_bgr, verbose=False, device=device)
        if is_cuda:
            torch.cuda.synchronize()
        det_ms = (time.perf_counter() - t1) * 1000.0

        rec_ms = 0.0
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            box = preds[0].boxes.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(rest_bgr.shape[1], x2); y2 = min(rest_bgr.shape[0], y2)
            crop = rest_bgr[y1:y2, x1:x2]
            if crop.size:
                crop = cv2.resize(crop, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
                rgb_c = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                ten = (
                    torch.from_numpy(rgb_c.astype(np.float32) / 255.0)
                    .permute(2, 0, 1).unsqueeze(0).to(device)
                )
                if is_cuda:
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                with torch.no_grad():
                    _ = lprnet.decode(ten, filter_tnkb=True)
                if is_cuda:
                    torch.cuda.synchronize()
                rec_ms = (time.perf_counter() - t2) * 1000.0

        # Skip warmup samples
        if i >= WARMUP:
            rest_times.append(rest_ms)
            det_times.append(det_ms)
            rec_times.append(rec_ms)

        # Same Ultralytics Results cyclic-garbage leak as e2e_eval: over 1000+
        # images the retained full-res orig_img arrays balloon host RAM, and the
        # resulting paging would CORRUPT the very latencies this script measures.
        # Drop the ref + force a periodic collect — done OUTSIDE every timed/synced
        # section, so it can never perturb a stage measurement.
        del preds
        if (i + 1) % 50 == 0:
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

    summary = {
        "config": args.config,
        "device": device,
        "n_warmup": WARMUP,
        "n_measured": len(rest_times),
        "rest_ms": {"mean": float(np.mean(rest_times)) if rest_times else 0.0,
                    "std": float(np.std(rest_times)) if rest_times else 0.0},
        "det_ms":  {"mean": float(np.mean(det_times)),  "std": float(np.std(det_times))},
        "rec_ms":  {"mean": float(np.mean(rec_times)) if rec_times else 0.0,
                    "std": float(np.std(rec_times)) if rec_times else 0.0},
    }
    summary["total_ms"] = {
        "mean": summary["rest_ms"]["mean"] + summary["det_ms"]["mean"] + summary["rec_ms"]["mean"],
        "std": float((summary["rest_ms"]["std"]**2 + summary["det_ms"]["std"]**2 + summary["rec_ms"]["std"]**2) ** 0.5),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"latency_{args.config}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[latency] wrote {out}")


if __name__ == "__main__":
    main()
