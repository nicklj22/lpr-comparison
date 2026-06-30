"""IAE-M: Image-Adaptive Enhancement Module (after Liu et al., IA-YOLO 2022).

A small CNN predicts per-image parameters for six differentiable filters which
are applied in fixed order:

    defog → white_balance → gamma → contrast → tone_mapping → unsharp_mask

The whole module is trained jointly with the detection head — there is no
separate restoration loss.

CRITICAL CAVEAT:
    These filters were originally tuned on RAW images. In configuration C4
    they consume MPRNet-restored images instead. We are asking IAE-M to learn
    a different input distribution than its design assumed. **If C4
    underperforms C3, this is the most likely cause — not "IAE-M is
    redundant."** Document this carefully when interpreting RQ3.

Forward contract: (B, 3, H, W) float32 in [0, 1] → (B, 3, H, W) float32 in [0, 1].

Parameter budget (~165K target):
    conv: 3-16-32-64-64-64 (kernel 3, stride 2, BN, LeakyReLU)
    GAP → FC(64→64) → FC(64→16)
    16 = filter parameter count (see _split_params).

Run as smoke test:
    python -m src.models.iae_m --smoke
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F


# Per-filter parameter counts.
N_DEFOG = 1     # omega
N_WB = 3        # R, G, B gains
N_GAMMA = 1     # gamma exponent
N_CONTRAST = 1  # alpha
N_TONE = 8      # piecewise-linear LUT control points
N_USM = 2       # sigma, amount
N_PARAMS = N_DEFOG + N_WB + N_GAMMA + N_CONTRAST + N_TONE + N_USM  # = 16


def _conv_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(0.1, inplace=True),
    )


# ── Differentiable filters ─────────────────────────────────────────────────

def _dark_channel(img: torch.Tensor, kernel: int = 9) -> torch.Tensor:
    """Min over RGB then min over local kernel — used for DCP defogging."""
    pad = kernel // 2
    min_rgb = img.min(dim=1, keepdim=True).values  # (B, 1, H, W)
    return -F.max_pool2d(-min_rgb, kernel_size=kernel, stride=1, padding=pad)


def filter_defog(img: torch.Tensor, omega: torch.Tensor, kernel: int = 9) -> torch.Tensor:
    """Simplified DCP defogging. omega ∈ [0.5, 0.99]; airlight estimated as
    99th percentile dark-channel value (per-image, per-batch).

    Note: the *exact* DCP from He et al. uses guided filtering for the
    transmission map; here we use the dark channel directly — a documented
    approximation, fine for ablation purposes.
    """
    B = img.shape[0]
    omega = omega.view(B, 1, 1, 1).clamp(0.5, 0.99)
    dc = _dark_channel(img, kernel)  # (B, 1, H, W)
    # Atmospheric light: 99th-percentile dark-channel value (per image).
    # torch.quantile() hard-errors above 2**24 elements ("input tensor is too
    # large"). Training always runs at 640² (well under the cap) so it takes the
    # quantile path → byte-identical to the trained detector's behaviour. Only
    # full-res eval/finetune images that EXCEED the cap fall back to kthvalue —
    # the exact same order statistic (k = round(0.99*N)), no size limit, matching
    # quantile to within one rank (negligible for an airlight floor). Without this
    # IAE-M crashes on large images and C2/C4 eval can never run.
    flat = dc.flatten(1)  # (B, N)
    if flat.numel() <= (1 << 24):
        A = flat.quantile(0.99, dim=1)
    else:
        k = max(1, min(flat.shape[1], int(round(0.99 * flat.shape[1]))))
        A = flat.kthvalue(k, dim=1).values
    A = A.view(B, 1, 1, 1).clamp(min=0.05)
    t = 1.0 - omega * dc / A
    t = t.clamp(min=0.1)
    return ((img - A) / t + A).clamp(0.0, 1.0)


def filter_white_balance(img: torch.Tensor, gains: torch.Tensor) -> torch.Tensor:
    """Per-channel scaling. gains shape (B, 3), each in [0.5, 1.5]."""
    B = gains.shape[0]
    g = gains.view(B, 3, 1, 1).clamp(0.5, 1.5)
    return (img * g).clamp(0.0, 1.0)


def filter_gamma(img: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """img**gamma. gamma ∈ [0.4, 2.5] via exp(p) where p∈[-0.9, 0.9]."""
    B = gamma.shape[0]
    g = (gamma.view(B, 1, 1, 1) * 0.9).tanh() * 0.9
    g = g.exp()  # ≈ [0.4, 2.5]
    return (img.clamp(min=1e-6) ** g).clamp(0.0, 1.0)


def filter_contrast(img: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Linear contrast around per-image luminance mean. alpha ∈ [0.5, 1.5]."""
    B = alpha.shape[0]
    a = alpha.view(B, 1, 1, 1).tanh() * 0.5 + 1.0
    mean = img.mean(dim=(2, 3), keepdim=True)
    return ((img - mean) * a + mean).clamp(0.0, 1.0)


def filter_tone(img: torch.Tensor, knobs: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear tone curve with N_TONE breakpoints in [0, 1].

    `knobs` shape (B, N_TONE). We interpret knobs as positive deltas (softplus
    + normalize to sum=1), so cumsum gives a monotone non-decreasing tone
    curve. Linear interpolation between control points at uniformly spaced
    input thresholds.

    Note: the curve is not anchored at black. Input 0 maps to cum[0] = the
    first normalized delta (~0.125 at init), not 0, unlike IA-YOLO's tone
    curve (which maps 0→0); input 1 still maps to 1. The curve stays monotone
    and the network can learn to push the first delta toward 0, but an exact
    0→0 mapping is unreachable.
    """
    B, N = knobs.shape
    deltas = F.softplus(knobs)
    deltas = deltas / deltas.sum(dim=1, keepdim=True).clamp(min=1e-6)
    cum = torch.cumsum(deltas, dim=1)  # (B, N) ∈ [0, 1], monotone increasing
    # Flatten spatial dims so gather is a 2D op along N
    flat = img.reshape(B, -1).clamp(0, 1)              # (B, C*H*W)
    pos = flat * (N - 1)
    idx_lo = pos.floor().long().clamp(0, N - 2)
    frac = pos - idx_lo.float()
    out_lo = cum.gather(1, idx_lo)                      # (B, C*H*W)
    out_hi = cum.gather(1, idx_lo + 1)
    out = out_lo + (out_hi - out_lo) * frac
    return out.view_as(img).clamp(0.0, 1.0)


def filter_usm(img: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """Unsharp mask: x + amount * (x - gaussian_blur(x)).

    `params` shape (B, 2): sigma (mapped to [0.3, 2.5]), amount ([0, 1.5]).
    Gaussian kernel size = 5 fixed.
    """
    B = params.shape[0]
    sigma = params[:, 0].sigmoid() * 2.2 + 0.3        # [0.3, 2.5]
    amount = params[:, 1].sigmoid() * 1.5             # [0, 1.5]
    # `.item()` below severs the autograd graph, so the sigma head receives no
    # gradient and stays at its random init (only `amount` learns; the sigmoid
    # pins the effective sigma near ~1.4). The kernel is also a batch statistic
    # at train (batch-mean sigma) vs per-image at eval (B=1).
    s = sigma.mean().item()
    k = 5
    coords = torch.arange(k, device=img.device, dtype=img.dtype) - (k - 1) / 2
    g1 = (-(coords ** 2) / (2 * s * s)).exp()
    g1 = g1 / g1.sum()
    kernel = g1.view(1, k) * g1.view(k, 1)
    kernel = kernel.view(1, 1, k, k).repeat(3, 1, 1, 1)  # depthwise
    blurred = F.conv2d(img, kernel, padding=k // 2, groups=3)
    return (img + amount.view(B, 1, 1, 1) * (img - blurred)).clamp(0.0, 1.0)


# ── Module ─────────────────────────────────────────────────────────────────


class IAEM(nn.Module):
    """Image-Adaptive Enhancement Module (~165K params).

    Used in C2 (alone before YOLO) and C4 (after MPRNet, before YOLO). In C4 the
    upstream MPRNet is frozen and `.detach()`-ed so gradients don't flow back —
    see the caveat in this module's docstring.
    """

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            _conv_block(3, 16),
            _conv_block(16, 32),
            _conv_block(32, 64),
            _conv_block(64, 64),
            _conv_block(64, 64),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(64, N_PARAMS),
        )

    @staticmethod
    def _split_params(p: torch.Tensor) -> dict[str, torch.Tensor]:
        i = 0
        out = {}
        for key, n in (
            ("defog", N_DEFOG), ("wb", N_WB), ("gamma", N_GAMMA),
            ("contrast", N_CONTRAST), ("tone", N_TONE), ("usm", N_USM),
        ):
            out[key] = p[:, i : i + n]
            i += n
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected (B,3,H,W), got {x.shape}")
        params = self.head(self.cnn(x))
        p = self._split_params(params)
        y = filter_defog(x, p["defog"])
        y = filter_white_balance(y, p["wb"])
        y = filter_gamma(y, p["gamma"])
        y = filter_contrast(y, p["contrast"])
        y = filter_tone(y, p["tone"])
        y = filter_usm(y, p["usm"])
        return y


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ── Smoke test ─────────────────────────────────────────────────────────────


def _smoke() -> None:
    torch.manual_seed(0)
    m = IAEM()
    n = count_params(m)
    print(f"[iae_m] trainable params: {n} (target ~165K, ok if 50K-300K)")
    # Forward shape
    x = torch.rand(2, 3, 320, 320)
    y = m(x)
    print(f"[iae_m] forward shape: {tuple(y.shape)}; range [{y.min():.3f}, {y.max():.3f}]")
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    # Backward check
    y.mean().backward()
    has_grad = sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    print(f"[iae_m] params with non-zero grad: {has_grad}/{sum(1 for _ in m.parameters())}")
    # Edge case: black input
    z = torch.zeros(1, 3, 64, 64)
    y_z = m(z)
    print(f"[iae_m] black-input output range: [{y_z.min():.3f}, {y_z.max():.3f}]; finite: {torch.isfinite(y_z).all()}")
    print("[iae_m] OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        _smoke()
    else:
        print("Use --smoke to run the self-test.")
