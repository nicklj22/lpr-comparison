"""Determinism flags for reproducible training and evaluation.

Determinism slows training by ~10-20% and that overhead is already factored
into the matrix time budget (~109h on a single RTX 4060).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random

import numpy as np
import torch


def enable_determinism(seed: int, warn_only: bool = False) -> None:
    """Set every randomness source for a reproducible run.

    Call this at the very top of every training and evaluation script,
    BEFORE constructing models, datasets, or dataloaders.

    `warn_only=True` is required for LPRNet training because PyTorch's
    `ctc_loss_backward_gpu` has no deterministic implementation. Strict
    determinism (`warn_only=False`) raises at the first CTC backward call.
    The recognizer is shared identically across all four ablation
    configurations, so non-strict determinism in LPRNet training does
    not affect the relative ablation.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
