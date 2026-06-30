"""VRAM logging — print after model load and after first forward pass.

Surfaces OOM risk early.
"""
from __future__ import annotations

import torch


def print_vram(label: str = "") -> None:
    if not torch.cuda.is_available():
        print(f"[VRAM {label}] no CUDA available")
        return

    device = torch.cuda.current_device()
    alloc_gb = torch.cuda.memory_allocated(device) / 1024**3
    reserved_gb = torch.cuda.memory_reserved(device) / 1024**3
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    name = torch.cuda.get_device_name(device)
    print(
        f"[VRAM {label}] device={name} "
        f"alloc={alloc_gb:.2f}GB reserved={reserved_gb:.2f}GB peak={peak_gb:.2f}GB"
    )


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
