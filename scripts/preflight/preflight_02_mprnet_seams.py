"""Preflight 2 — verify tile-and-feather MPRNet has no visible seams.

Run MPRNet on 10 sample images and inspect tile boundaries.
If you can see horizontal/vertical lines at multiples of (tile_size - overlap) =
224 px, the feathering is broken — increase overlap or check Hann math in
`src.models.mprnet_wrapper.tile_inference`.

This script:
  1. Selects 10 deterministic test images.
  2. Runs MPRNet on each (tile=256, overlap=32 default).
  3. Saves before/after side-by-side panels into preflight_02_outputs/.
  4. Saves a diff map (|input - output|) for each — seams show up as bright
     lines if present.

Pass criterion (visual): no visible vertical or horizontal banding in the diff
map at column/row positions {0, 224, 448, ...}.

Run with:
    python -m scripts.preflight.preflight_02_mprnet_seams
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.mprnet_wrapper import MPRNetWrapper, load_mprnet_deblur
from src.utils.paths import REPO_ROOT


PROCESSED_TEST = REPO_ROOT / "data" / "processed" / "images" / "test"
OUT_DIR = REPO_ROOT / "data" / "audits" / "preflight_02_mprnet_seams"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--mprnet-weights", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not PROCESSED_TEST.exists():
        raise SystemExit(f"missing {PROCESSED_TEST} — run copy_processed first")

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[preflight-02] device={device}")

    files = sorted(p for p in PROCESSED_TEST.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rng = np.random.default_rng(42)
    chosen = sorted(rng.choice(files, size=min(args.n, len(files)), replace=False).tolist())
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[preflight-02] loading MPRNet weights...")
    inner = load_mprnet_deblur(args.mprnet_weights)
    model = MPRNetWrapper(inner).to(device).eval()

    print(f"[preflight-02] running on {len(chosen)} images...")
    for src in chosen:
        bgr = cv2.imread(str(src))
        if bgr is None:
            print(f"[preflight-02] WARN unreadable {src.name}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        y = model(x)
        out = (y.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

        # Side-by-side panel
        panel = np.concatenate([bgr, out_bgr], axis=1)
        cv2.imwrite(str(OUT_DIR / f"{src.stem}_pair.png"), panel)

        # Diff map magnified
        diff = cv2.absdiff(bgr, out_bgr).astype(np.float32)
        diff = (diff / max(diff.max(), 1.0) * 255.0).astype(np.uint8)
        cv2.imwrite(str(OUT_DIR / f"{src.stem}_diff.png"), diff)

    print(f"[preflight-02] outputs at {OUT_DIR}")
    print("[preflight-02] HUMAN GATE: open each *_diff.png and look for vertical/")
    print("[preflight-02]              horizontal lines at multiples of 224. PASS if none.")


if __name__ == "__main__":
    main()
