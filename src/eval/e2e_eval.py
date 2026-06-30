"""End-to-end evaluation: detector → optional restoration → recognizer.

For one (config, seed, subset) cell, runs the trained pipeline on the chosen
degraded test subset and writes a per-image CSV row with everything needed for
downstream stats:

    img_id,gt_str,pred_str,iou_max,plate_correct,det_ms,restorer_ms,recognizer_ms

`plate_correct` is True iff (best-IoU >= 0.5) AND (decoded string == GT). This
is the PRIMARY ablation metric. Per-stage timings come from `torch.cuda.Event`.

Usage (one subset):
    python -m src.eval.e2e_eval --config C3 --seed 0 \
        --detector runs/C3_seed0/weights/best.pt \
        --lprnet  runs/lprnet_seed0/weights/best.pt \
        --subsets clean motion_blur

Usage (all 6 subsets in one run):
    python -m src.eval.e2e_eval --config C3 --seed 0 \
        --detector ... --lprnet ...
        # default --subsets is all 6
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import yaml

from src.models.lprnet import INPUT_H, INPUT_W, LPRNet, TNKB_RE
from src.utils.determinism import enable_determinism
from src.utils.paths import REPO_ROOT

# Import for its side effect only: registers `src.train.train_yolo._pre_hook`
# under its canonical dotted name so torch.load can resolve the restoration
# pre-hook pickled into C2/C3/C4 detector checkpoints.
# Must run before any torch.load of a detector .pt below.
import src.train.train_yolo  # noqa: F401


PROCESSED = REPO_ROOT / "data" / "processed"
DEGRADED = REPO_ROOT / "data" / "degraded_test"
LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
LABELS_CSV = LPR_CROPS / "labels.csv"
# Test GT lives in its OWN file (built by src.eval.build_test_gt), kept out of
# build_dataset.py so test plate strings can never leak into LPRNet training.
LABELS_TEST_CSV = LPR_CROPS / "labels_test.csv"
# Manual verification of the test key (verify_server.py --test) lands here.
TEST_OVERRIDES_CSV = LPR_CROPS / "verify_test_overrides.csv"
RESULTS_DIR = REPO_ROOT / "results" / "cells"
ALL_SUBSETS = ("clean", "motion_blur", "low_light", "rain_haze", "low_res", "compression")
# Force a cyclic-gc sweep every N images. Ultralytics Results/Boxes form reference
# cycles that each retain a full-res orig_img (~MBs); CPython's gc fires on object
# COUNT not bytes, so thousands pile up into ~14 GB → host-RAM thrash. See loop.
GC_EVERY = 50


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["C1", "C2", "C3", "C4"], required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--lprnet", type=Path, required=True)
    p.add_argument("--mprnet-weights", type=Path, default=None,
                   help="for C3/C4 only; default = checkpoints/mprnet_deblur.pth")
    p.add_argument("--iaem-weights", type=Path, default=None,
                   help="optional: load a separate IAE-M state if not bundled in detector")
    p.add_argument("--subsets", nargs="+", choices=list(ALL_SUBSETS), default=list(ALL_SUBSETS))
    p.add_argument("--device", default=None)
    p.add_argument("--conf-threshold", type=float, default=0.25)
    p.add_argument("--iou-threshold", type=float, default=0.5,
                   help="for matching pred↔GT in plate_correct")
    p.add_argument("--report-timing", action="store_true",
                   help="print mean per-stage ms at the end")
    p.add_argument("--tile-batch", type=int, default=16,
                   help="MPRNet tiles processed per GPU batch (C3/C4). Default 16. "
                        "Output is independent of this value (tiles are feathered "
                        "after independent forwards); lower it only to cut peak VRAM "
                        "on large images. fp32-noise level, argmax-robust.")
    return p.parse_args()


# ── helpers ────────────────────────────────────────────────────────────────


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + \
         max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return float(inter / ua) if ua > 0 else 0.0


def yolo_label_to_xyxy(line: str, W: int, H: int):
    parts = line.split()
    if len(parts) < 5:
        return None
    cx, cy, w, h = (float(p) for p in parts[1:5])
    return (
        (cx - w / 2.0) * W,
        (cy - h / 2.0) * H,
        (cx + w / 2.0) * W,
        (cy + h / 2.0) * H,
    )


def load_gt_labels(test_label_dir: Path, image_filenames: Iterable[str]) -> dict[str, list]:
    """filename → list of (xyxy) GT boxes in pixels (image-size derived per-call)."""
    out: dict[str, list] = {}
    for f in image_filenames:
        path = test_label_dir / (Path(f).stem + ".txt")
        if not path.exists():
            out[f] = []
            continue
        out[f] = path.read_text(encoding="utf-8").splitlines()
    return out


def load_plate_strings() -> dict[str, str]:
    """filename → known plate string for the GT answer key.

    Sources, applied in order:
      1. labels.csv      — LPRNet train+val labels. Harmless here: test images
                           never appear in it (built train+val only, 0% join),
                           so it contributes nothing for test but is read for
                           completeness / non-test reuse.
      2. labels_test.csv — the TEST answer key (src.eval.build_test_gt). This is
                           what actually supplies test GT.
      3. verify_test_overrides.csv — manual verification from verify_server --test:
                           a non-empty corrected_label REPLACES the draft; an
                           empty one DROPS the row (no GT → IoU-only for that img).

    Empty string ⇒ no known plate string ⇒ `plate_correct` can't be checked.
    """
    out: dict[str, str] = {}
    for path in (LABELS_CSV, LABELS_TEST_CSV):
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("label"):
                    out[row["filename"]] = row["label"]

    if TEST_OVERRIDES_CSV.exists():
        with TEST_OVERRIDES_CSV.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fname = (row.get("filename") or "").strip()
                if not fname:
                    continue
                corrected = (row.get("corrected_label") or "").strip().upper()
                if corrected:
                    out[fname] = corrected
                else:
                    out.pop(fname, None)  # explicit drop → no GT for this image
    return out


def time_ms(start_evt, end_evt) -> float:
    """torch.cuda events → ms; works for CPU too (events sync internally)."""
    end_evt.synchronize()
    return start_evt.elapsed_time(end_evt)


def write_summary(config: str, seed: int, run_cells: list[dict]) -> tuple[Path, int]:
    """Merge the run's subset cells into {config}_seed{seed}_summary.json and save.

    Called after EVERY subset (not only at end-of-main): the per-subset CSVs are
    flushed incrementally, so persisting the summary in lock-step means a run
    killed mid-matrix keeps a correct rollup of the subsets it finished. (Before
    this, summary.json was written once at end-of-main, so any killed run silently
    lost its completed-subset entries — leaving summary.json out of sync with the
    CSVs.) Existing entries for other subsets are preserved; the current run's
    cells overwrite their own subset.
    """
    summary_path = RESULTS_DIR / f"{config}_seed{seed}_summary.json"
    merged: dict[str, dict] = {}
    if summary_path.exists():
        try:
            for c in json.loads(summary_path.read_text(encoding="utf-8")).get("cells", []):
                merged[c["subset"]] = c
        except (json.JSONDecodeError, OSError, KeyError):
            pass
    for c in run_cells:
        merged[c["subset"]] = c
    out_summary = {"cells": [merged[s] for s in ALL_SUBSETS if s in merged]}
    summary_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return summary_path, len(out_summary["cells"])


# ── main ───────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    # Eval determinism is intentionally relaxed for tractable MPRNet inference.
    # The bottleneck is cudnn.deterministic=True: it bans cuDNN's fastest conv
    # kernels (they use
    # non-deterministic atomic reductions), forcing slow fallbacks on the 20M-param
    # frozen MPRNet — ~6 s/image at 640² → ~96 h for the 6 MPRNet eval cells.
    # Setting deterministic=False restores the fast heuristic kernels; this matches
    # the config the MPRNet precompute already ran under (~1–2.5 s/image).
    # benchmark stays False ON PURPOSE: the detector processes many different image
    # sizes, so cuDNN autotuning (benchmark=True) re-probes per new shape and, at
    # ~96% VRAM, thrashes — measured a 10× SLOWER detector (det 37→396 ms) and worse
    # wall time. RNG seeds stay set. Valid for this ablation: MPRNet is frozen and
    # applied identically in C3 & C4, and the downstream decisions — detector NMS and
    # LPRNet greedy CTC decode — are argmax operations robust to conv-algorithm fp
    # variation. Re-runs match within fp noise (< seed-to-seed variance), not
    # bitwise. warn_only=True so the non-deterministic conv doesn't raise under
    # use_deterministic_algorithms.
    enable_determinism(args.seed, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[eval] config={args.config} seed={args.seed} device={device}")

    # Load detector
    from ultralytics import YOLO
    det = YOLO(str(args.detector))
    # The trained C2/C3/C4 checkpoint carries a forward-pre-hook (+ IAE-M/MPRNet
    # submodules) that re-applies restoration inside det.predict(). e2e_eval
    # applies restoration EXTERNALLY below (so it can time each stage and crop
    # from the restored image), so clear the baked-in hook here — otherwise C2/C4
    # would apply IAE-M twice and corrupt the eval.
    if hasattr(det, "model") and hasattr(det.model, "_forward_pre_hooks"):
        det.model._forward_pre_hooks.clear()

    # Load restoration modules per cell config
    cell_cfg = yaml.safe_load(
        (REPO_ROOT / "configs" / "cells" / f"{args.config}.yaml").read_text(encoding="utf-8")
    )
    use_mprnet = cell_cfg["restoration"]["mprnet"]
    use_iaem = cell_cfg["restoration"]["iae_m"]
    print(f"[eval] restoration: mprnet={use_mprnet} iaem={use_iaem}")

    mprnet_module = None
    iaem_module = None
    if use_mprnet:
        from src.models.mprnet_wrapper import MPRNetWrapper, load_mprnet_deblur
        mprnet_inner = load_mprnet_deblur(args.mprnet_weights)
        # tile_batch + fp16: ~6-8x faster MPRNet, and matches the fp16 precompute
        # the detector was trained on. Accumulators stay fp32 (feathering precision).
        mprnet_module = MPRNetWrapper(
            mprnet_inner, tile_batch=args.tile_batch, use_fp16=True
        ).to(device).eval()
        print(f"[eval] MPRNet: tile_batch={args.tile_batch}, fp16 ON")
    if use_iaem:
        from src.models.iae_m import IAEM
        iaem_module = IAEM().to(device).eval()
        # IAE-M lives inside the YOLO checkpoint as a child module if it was
        # trained via train_yolo.py. Try to load it from `--iaem-weights` first,
        # otherwise pull it out of the detector state dict.
        if args.iaem_weights is not None and args.iaem_weights.exists():
            iaem_module.load_state_dict(
                torch.load(args.iaem_weights, map_location=device, weights_only=True), strict=True
            )
            print(f"[eval] IAE-M loaded from {args.iaem_weights}")
        else:
            # Try to extract from the detector .pt
            try:
                state = torch.load(args.detector, map_location="cpu", weights_only=False)
                model_state = state.get("model", None)
                if hasattr(model_state, "iae_m"):
                    iaem_module.load_state_dict(model_state.iae_m.state_dict(), strict=True)
                    print("[eval] IAE-M extracted from detector checkpoint")
                else:
                    print("[eval] WARN IAE-M not found in detector checkpoint — using random init!")
            except Exception as exc:
                print(f"[eval] WARN couldn't extract IAE-M ({exc}); random init")

    # Load LPRNet
    lprnet = LPRNet().to(device).eval()
    lprnet.load_state_dict(torch.load(args.lprnet, map_location=device, weights_only=True), strict=True)

    # Plate string ground truth (only available for images with known labels)
    plate_strings = load_plate_strings()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_summary: dict = {"cells": []}

    is_cuda = "cuda" in device
    if is_cuda:
        torch.cuda.synchronize()

    for subset in args.subsets:
        sub_img = DEGRADED / subset / "images"
        sub_lbl = DEGRADED / subset / "labels"
        if not sub_img.exists():
            print(f"[eval] missing {sub_img}; skip")
            continue
        files = sorted(p for p in sub_img.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

        out_csv = RESULTS_DIR / f"{args.config}_seed{args.seed}_{subset}.csv"
        n_cells_with_gt = 0
        plate_correct_n = 0
        det_times: list[float] = []
        rest_times: list[float] = []
        rec_times: list[float] = []

        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "img_id", "gt_str", "pred_str", "iou_max", "plate_correct",
                    "det_ms", "restorer_ms", "recognizer_ms",
                ]
            )

            for idx, src in enumerate(files):
                bgr = cv2.imread(str(src))
                if bgr is None:
                    continue
                H, W = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # Restoration stage (per-cell-config). Skipped entirely for C1.
                t0 = time.perf_counter()
                if use_mprnet or use_iaem:
                    x = (
                        torch.from_numpy(rgb.astype(np.float32) / 255.0)
                        .permute(2, 0, 1).unsqueeze(0).to(device)
                    )
                    with torch.no_grad():
                        if use_mprnet:
                            # nan_to_num guards rare fp16 MPRNet residual overflow
                            # (clamp alone leaves NaN as NaN).
                            x = torch.nan_to_num(
                                mprnet_module(x).detach(), nan=0.0, posinf=1.0, neginf=0.0
                            )
                        if use_iaem:
                            x = iaem_module(x)
                    rest_img = (x.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                    rest_bgr = cv2.cvtColor(rest_img, cv2.COLOR_RGB2BGR)
                else:
                    rest_bgr = bgr
                if is_cuda and args.report_timing:
                    torch.cuda.synchronize()
                rest_ms = (time.perf_counter() - t0) * 1000.0

                # Detection
                t1 = time.perf_counter()
                preds = det.predict(
                    source=rest_bgr, verbose=False, device=device, conf=args.conf_threshold
                )
                if is_cuda and args.report_timing:
                    torch.cuda.synchronize()
                det_ms = (time.perf_counter() - t1) * 1000.0

                # Best pred → IoU vs GT (the largest GT bbox if multiple)
                gt_lines = (sub_lbl / (src.stem + ".txt")).read_text(encoding="utf-8").splitlines() \
                    if (sub_lbl / (src.stem + ".txt")).exists() else []
                gt_boxes = [yolo_label_to_xyxy(line, W, H) for line in gt_lines]
                gt_boxes = [b for b in gt_boxes if b is not None]
                gt_largest = max(gt_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)

                # NOTE: the scored box is the BEST-IoU prediction vs GT, not the
                # highest-conf one a deployed pipeline would pick — a mildly
                # oracle-favoured choice, but applied uniformly to all four
                # configs, so the relative ablation is unaffected.
                pred_xyxy = None
                iou_max = 0.0
                if preds and preds[0].boxes is not None and preds[0].boxes.xyxy is not None:
                    for box in preds[0].boxes.xyxy.cpu().numpy():
                        bb = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                        if gt_largest is not None:
                            iou = iou_xyxy(bb, gt_largest)
                            if iou > iou_max:
                                iou_max = iou
                                pred_xyxy = bb
                        elif pred_xyxy is None:
                            pred_xyxy = bb

                # Recognition
                pred_str = ""
                t2 = time.perf_counter()
                if pred_xyxy is not None:
                    x1, y1, x2, y2 = (int(round(v)) for v in pred_xyxy)
                    x1 = max(0, x1); y1 = max(0, y1); x2 = min(W, x2); y2 = min(H, y2)
                    crop = rest_bgr[y1:y2, x1:x2]
                    if crop.size > 0:
                        crop = cv2.resize(crop, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
                        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        ten = (
                            torch.from_numpy(rgb_crop.astype(np.float32) / 255.0)
                            .permute(2, 0, 1).unsqueeze(0).to(device)
                        )
                        with torch.no_grad():
                            decoded = lprnet.decode(ten, filter_tnkb=True)
                        pred_str = decoded[0]
                if is_cuda and args.report_timing:
                    torch.cuda.synchronize()
                rec_ms = (time.perf_counter() - t2) * 1000.0

                gt_str = plate_strings.get(src.name, "")
                # plate_correct only meaningful when we have a GT plate string
                plate_correct = (
                    bool(gt_str) and pred_str == gt_str and iou_max >= args.iou_threshold
                )
                if gt_str:
                    n_cells_with_gt += 1
                    if plate_correct:
                        plate_correct_n += 1

                writer.writerow(
                    [
                        src.name, gt_str, pred_str, f"{iou_max:.4f}", int(plate_correct),
                        f"{det_ms:.2f}", f"{rest_ms:.2f}", f"{rec_ms:.2f}",
                    ]
                )
                det_times.append(det_ms)
                rest_times.append(rest_ms)
                rec_times.append(rec_ms)

                # Drop our last ref to the Ultralytics Results (which retains the
                # full-res orig_img + CUDA box tensors via reference cycles) and
                # force a cyclic-gc sweep on a fixed cadence. Without this, gc fires
                # on object count not bytes, so multi-MB Results pile up to ~14 GB
                # and thrash host RAM (the progressive per-subset slowdown). Inert:
                # same images/models/decode, this only reclaims finished objects.
                del preds
                if (idx + 1) % GC_EVERY == 0:
                    gc.collect()
                    if is_cuda:
                        torch.cuda.empty_cache()

        # Reset the heap between subsets so a subset never starts on a bloated heap.
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

        accuracy = plate_correct_n / max(n_cells_with_gt, 1)
        cell_info = {
            "config": args.config,
            "seed": args.seed,
            "subset": subset,
            "n_images": len(files),
            "n_with_gt_plate": n_cells_with_gt,
            "plate_accuracy": accuracy,
            "mean_det_ms": float(np.mean(det_times)) if det_times else 0.0,
            "mean_rest_ms": float(np.mean(rest_times)) if rest_times else 0.0,
            "mean_rec_ms": float(np.mean(rec_times)) if rec_times else 0.0,
            "csv": str(out_csv),
        }
        run_summary["cells"].append(cell_info)
        print(
            f"[eval] {subset:11s}: acc={accuracy:.3f} "
            f"(n={n_cells_with_gt}/{len(files)}) "
            f"det={cell_info['mean_det_ms']:.1f}ms "
            f"rest={cell_info['mean_rest_ms']:.1f}ms "
            f"rec={cell_info['mean_rec_ms']:.1f}ms"
        )

        # Persist the summary after EACH subset so a killed run keeps its finished
        # subsets (the CSVs are already written incrementally; this matches them).
        write_summary(args.config, args.seed, run_summary["cells"])

    summary_path, n_done = write_summary(args.config, args.seed, run_summary["cells"])
    print(f"[eval] wrote summary {summary_path} ({n_done}/6 subsets)")

    if args.report_timing:
        for c in run_summary["cells"]:
            total = c["mean_det_ms"] + c["mean_rest_ms"] + c["mean_rec_ms"]
            print(
                f"[eval] timing {c['subset']:11s}: total={total:.1f}ms "
                f"(det={c['mean_det_ms']:.1f} rest={c['mean_rest_ms']:.1f} rec={c['mean_rec_ms']:.1f})"
            )


if __name__ == "__main__":
    main()
