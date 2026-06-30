"""LPRNet — small CNN + CTC for plate string recognition.

Input tensor shape is **(C, H, W) = (3, 24, 94)**, NOT (3, 94, 24). The
forward pass asserts this loudly because
the wrong orientation silently destroys CTC alignment (timesteps come from the
W axis).

Architecture: 4 stride-down conv blocks bring (3, 24, 94) → (256, 1, 24); a
1x1 conv produces logits over 37 classes (10 digits + 26 letters + 1 blank).
Greedy CTC decoding + TNKB regex filter at inference.

Forward contract:
    train mode  : returns log-probs of shape (T, B, C) for nn.CTCLoss
    eval/decode : `decode(x)` returns a list of raw plate strings (no regex
                  filter); `decode(x, filter_tnkb=True)` applies the post-filter

Run smoke test:
    python -m src.models.lprnet --smoke
"""
from __future__ import annotations

import argparse
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


# Class index 0 = CTC blank. 1-10 = '0'..'9'. 11-36 = 'A'..'Z'.
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
N_CLASSES = len(CHARSET) + 1  # +1 blank
BLANK_IDX = 0
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARSET)}
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARSET)}

INPUT_H = 24
INPUT_W = 94

TNKB_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$")


def _conv_block(in_c: int, out_c: int, stride: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class LPRNet(nn.Module):
    """Small detector-agnostic plate-string recognizer."""

    def __init__(self, num_classes: int = N_CLASSES):
        super().__init__()
        self.num_classes = num_classes
        # 4 conv blocks: shape (24, 94) → (12, 47) → (6, 47) → (3, 47) → (1, 24)
        self.block1 = _conv_block(3, 64, stride=(2, 2))    # → (64, 12, 47)
        self.block2 = _conv_block(64, 128, stride=(2, 1))  # → (128, 6, 47)
        self.block3 = _conv_block(128, 256, stride=(2, 1)) # → (256, 3, 47)
        # Final block: kernel (3,3), stride (1,2), padding (0,1) → H=1, W=24
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 2), padding=(0, 1), bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, INPUT_H, INPUT_W):
            raise AssertionError(
                f"LPRNet expects (B, 3, {INPUT_H}, {INPUT_W}); got {tuple(x.shape)}. "
                f"Likely an HW transpose."
            )
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)               # (B, 256, 1, T)
        x = self.classifier(x)            # (B, num_classes, 1, T)
        # Collapse H=1, transpose to (T, B, C) for nn.CTCLoss
        x = x.squeeze(2).permute(2, 0, 1).contiguous()  # (T, B, C)
        return F.log_softmax(x, dim=2)

    @staticmethod
    def greedy_decode(log_probs: torch.Tensor) -> list[str]:
        """log_probs: (T, B, C) → list of B raw decoded strings (no regex filter)."""
        # argmax over classes
        idxs = log_probs.argmax(dim=2).t().cpu().tolist()  # (B, T)
        out: list[str] = []
        for seq in idxs:
            # collapse repeats then drop blanks
            collapsed: list[int] = []
            prev = -1
            for c in seq:
                if c != prev:
                    if c != BLANK_IDX:
                        collapsed.append(c)
                    prev = c
            out.append("".join(IDX_TO_CHAR.get(c, "") for c in collapsed))
        return out

    @torch.no_grad()
    def decode(self, x: torch.Tensor, filter_tnkb: bool = True) -> list[str]:
        was_training = self.training
        self.eval()
        try:
            lp = self.forward(x)
            raw = self.greedy_decode(lp)
        finally:
            if was_training:
                self.train()
        if not filter_tnkb:
            return raw
        return [s if TNKB_RE.match(s) else "" for s in raw]


def encode_label(s: str) -> list[int]:
    """Convert plate string → list of class indices (1-36). Reject blanks/empty."""
    return [CHAR_TO_IDX[c] for c in s if c in CHAR_TO_IDX]


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ── Smoke test ─────────────────────────────────────────────────────────────


def _smoke() -> None:
    torch.manual_seed(0)
    m = LPRNet()
    print(f"[lprnet] trainable params: {count_params(m)}")

    # Forward / decode happy path
    x = torch.rand(4, 3, 24, 94)
    out = m(x)
    print(f"[lprnet] forward output shape (T,B,C): {tuple(out.shape)}")
    assert out.shape[1:] == (4, N_CLASSES), out.shape
    decoded = m.decode(x, filter_tnkb=False)
    print(f"[lprnet] sample decode: {decoded}")

    # Wrong shape must raise
    bad = torch.rand(1, 3, 94, 24)
    try:
        m(bad)
        raise AssertionError("expected (3,94,24) to raise but it did not")
    except AssertionError as exc:
        msg = str(exc).split('\n')[0]
        print(f"[lprnet] correctly rejected swapped HW: {msg}")

    # CTC loss is computable
    log_probs = m(x)                    # (T, B, C)
    targets = torch.tensor([CHAR_TO_IDX[c] for c in "B1234XY"], dtype=torch.long).repeat(4)
    target_lengths = torch.tensor([7, 7, 7, 7], dtype=torch.long)
    input_lengths = torch.tensor([log_probs.shape[0]] * 4, dtype=torch.long)
    loss = F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=BLANK_IDX, zero_infinity=True)
    print(f"[lprnet] CTC loss on random init: {loss.item():.3f}")
    loss.backward()
    n_grad = sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    print(f"[lprnet] params with non-zero grad: {n_grad}/{sum(1 for _ in m.parameters())}")
    print("[lprnet] OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        _smoke()
    else:
        print("Use --smoke to run the self-test.")
