"""Tile-and-feather inference wrapper for the frozen MPRNet deblurring model.

MPRNet at 640x640 OOMs on 8 GB. Tile inference at 256x256 with 32-px overlap
and feathered (Hann-windowed) blending is required. Hard concatenation creates
seam artifacts that hurt detection.

This wrapper is *model-agnostic*: pass in any `torch.nn.Module` and it tiles
the input, runs the model on each tile, and feathers the outputs back together.
For the actual MPRNet weights, see `load_mprnet_deblur()` below — that bit
relies on the official architecture code being importable; vendor or `pip
install` it as needed (no pip-published package exists for MPRNet at time of
writing — see https://github.com/swz30/MPRNet).

Algorithm:
    tile=256, overlap=32, stride=224
    1. Reflect-pad input by (tile-1) on each side so all tiles are full-size
    2. For each (y, x) where y=0,stride,2*stride,... that fits:
         tile_in  = padded[..., y:y+tile, x:x+tile]
         tile_out = model(tile_in).detach()
         output  += hann2d * tile_out      (accumulated in float32)
         weight  += hann2d
    3. final = output / (weight + 1e-8)
    4. Crop back to (H, W)

Determinism: this routine itself adds no randomness; if `model` is deterministic
the tile output is bit-identical across runs.

Sanity check: on small images that fit in one tile, output should be
visually indistinguishable from `model(image)` in one shot. We expose
`tile_inference` to make this easy to unit-test.

Run as a smoke test:
    python -m src.models.mprnet_wrapper --smoke
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.paths import REPO_ROOT


CKPT_DIR = REPO_ROOT / "checkpoints"


def hann_window_2d(size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return a (size, size) 2-D Hann window via outer product."""
    h = torch.hann_window(size, periodic=False, device=device, dtype=dtype)
    return torch.outer(h, h)  # (size, size)


@torch.no_grad()
def tile_inference(
    model: nn.Module,
    image: torch.Tensor,
    tile_size: int = 256,
    overlap: int = 32,
    tile_batch: int = 1,
    use_fp16: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Tile a (B, C, H, W) image, run `model` per tile, feather-blend back.

    `model` must accept (N, C, tile_size, tile_size) and return (N, C, tile_size,
    tile_size). The model is called with `torch.no_grad()` (caller is expected
    to also `model.eval()`).

    Speed knobs (defaults preserve original serial-fp32 behavior):
      tile_batch  > 1 stacks K tile inputs into one forward, reducing latency
                  per image at the cost of K× peak memory per forward.
      use_fp16    enables CUDA autocast around the model call. Accumulators
                  stay fp32 to preserve feathering precision; final cast back
                  to image.dtype is unchanged.

    All accumulation in float32 to avoid feathering-induced precision loss.
    """
    if image.ndim != 4:
        raise ValueError(f"image must be (B,C,H,W), got {image.shape}")
    if overlap >= tile_size:
        raise ValueError(f"overlap {overlap} must be < tile_size {tile_size}")
    if tile_batch < 1:
        raise ValueError(f"tile_batch must be >= 1, got {tile_batch}")

    B, C, H, W = image.shape
    stride = tile_size - overlap
    device = image.device

    # Pad by tile_size/2 so the Hann window centered on any edge pixel covers
    # the full image. F.pad(reflect) requires pad < dim, so for small images
    # we clamp + fall back to replicate when reflect can't reach.
    pad = tile_size // 2
    pad_h = min(pad, max(0, H - 1))
    pad_w = min(pad, max(0, W - 1))
    if pad_h > 0 or pad_w > 0:
        padded = F.pad(image, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    else:
        padded = image
    # Top up with replicate padding to reach the desired pad amount when
    # reflect fell short on a small image.
    extra_h = pad - pad_h
    extra_w = pad - pad_w
    if extra_h > 0 or extra_w > 0:
        padded = F.pad(padded, (extra_w, extra_w, extra_h, extra_h), mode="replicate")
    Hp, Wp = padded.shape[-2:]

    # Pre-allocate accumulators in float32
    out = torch.zeros((B, C, Hp, Wp), device=device, dtype=torch.float32)
    wsum = torch.zeros((1, 1, Hp, Wp), device=device, dtype=torch.float32)

    win = hann_window_2d(tile_size, device, dtype=torch.float32)  # (tile, tile)
    win_b = win.unsqueeze(0).unsqueeze(0)  # (1, 1, tile, tile) for broadcasting

    ys = list(range(0, Hp - tile_size + 1, stride))
    xs = list(range(0, Wp - tile_size + 1, stride))
    if ys[-1] != Hp - tile_size:
        ys.append(Hp - tile_size)
    if xs[-1] != Wp - tile_size:
        xs.append(Wp - tile_size)
    coords = [(y, x) for y in ys for x in xs]

    use_autocast = use_fp16 and image.is_cuda

    for i in range(0, len(coords), tile_batch):
        chunk = coords[i : i + tile_batch]
        K = len(chunk)
        # Stack K tile inputs along a new dim, then merge with batch B.
        # Each tile is (B, C, tile, tile); after stack: (B, K, C, tile, tile);
        # after view: (B*K, C, tile, tile).
        tiles_in = torch.stack(
            [padded[..., y : y + tile_size, x : x + tile_size] for (y, x) in chunk],
            dim=1,
        ).reshape(B * K, C, tile_size, tile_size)

        if use_autocast:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = model(tiles_in)
        else:
            pred = model(tiles_in)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]  # MPRNet returns a list; first stage = best
        pred = pred.to(torch.float32).reshape(B, K, C, tile_size, tile_size)

        for j, (y, x) in enumerate(chunk):
            out[..., y : y + tile_size, x : x + tile_size] += win_b * pred[:, j]
            wsum[..., y : y + tile_size, x : x + tile_size] += win_b

    blended = out / (wsum + eps)
    # Crop back to (H, W)
    return blended[..., pad : pad + H, pad : pad + W].to(image.dtype)


class MPRNetWrapper(nn.Module):
    """Frozen MPRNet wrapper that does tile-and-feather inference under no_grad.

    Forward contract: input (B, 3, H, W) in [0, 1] float32 → output (B, 3, H, W)
    in [0, 1] float32. Gradients NEVER flow through this module. Use `.eval()`
    + `.requires_grad_(False)` for the underlying model.

    The actual MPRNet model is supplied at construction time; this class is
    purely the inference harness. See `load_mprnet_deblur()` below for the
    canonical loader.
    """

    def __init__(
        self,
        model: nn.Module,
        tile_size: int = 256,
        overlap: int = 32,
        tile_batch: int = 1,
        use_fp16: bool = False,
    ):
        super().__init__()
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.tile_size = tile_size
        self.overlap = overlap
        self.tile_batch = tile_batch
        self.use_fp16 = use_fp16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tile_inference(
            self.model,
            x,
            tile_size=self.tile_size,
            overlap=self.overlap,
            tile_batch=self.tile_batch,
            use_fp16=self.use_fp16,
        )


def load_mprnet_deblur(weights_path: Path | None = None) -> nn.Module:
    """Instantiate the MPRNet deblurring variant and load pretrained weights.

    Requires the MPRNet model architecture to be importable, e.g., via:
        # vendor MPRNet/Deblurring/MPRNet.py into src/models/_mprnet_arch.py
        from src.models._mprnet_arch import MPRNet

    GoPro deblur weights: https://github.com/swz30/MPRNet (~20.1M params).
    Drop them in `checkpoints/mprnet_deblur.pth` (default location).
    """
    weights_path = weights_path or (CKPT_DIR / "mprnet_deblur.pth")
    if not weights_path.exists():
        raise FileNotFoundError(
            f"MPRNet weights not found at {weights_path}. "
            "Download GoPro deblurring weights from https://github.com/swz30/MPRNet "
            "and place them at the expected path."
        )

    try:
        from src.models._mprnet_arch import MPRNet  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "MPRNet architecture module not found. Vendor the official "
            "MPRNet/Deblurring/MPRNet.py into src/models/_mprnet_arch.py."
        ) from exc

    model = MPRNet()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ── Smoke test ─────────────────────────────────────────────────────────────

class _IdentityModel(nn.Module):
    """Toy model used by the smoke test — verifies the tile-blend math."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _smoke() -> None:
    """Verify tile_inference reconstructs the input when the model is identity."""
    torch.manual_seed(0)
    img = torch.rand(1, 3, 480, 640)
    out = tile_inference(_IdentityModel(), img, tile_size=256, overlap=32)
    err = (out - img).abs().max().item()
    print(f"[mprnet] identity-model reconstruction max-err: {err:.2e}")
    assert err < 1e-5, f"feathering math broken: {err}"
    # And on an image smaller than one tile
    small = torch.rand(1, 3, 100, 100)
    out_small = tile_inference(_IdentityModel(), small, tile_size=256, overlap=32)
    err2 = (out_small - small).abs().max().item()
    print(f"[mprnet] small-image reconstruction max-err: {err2:.2e}")
    assert err2 < 1e-5
    print("[mprnet] OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="run the identity-model self-test")
    args = p.parse_args()
    if args.smoke:
        _smoke()
    else:
        print("Use --smoke to run the self-test.")
