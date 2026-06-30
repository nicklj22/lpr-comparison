"""Train LPRNet on the labeled plate-crop dataset.

Reads:
    data/lpr_crops/labels.csv          master labels (filename,label,...)
    data/lpr_crops/lprnet_train.txt    90% split
    data/lpr_crops/lprnet_val.txt      10% split
    data/lpr_crops/resized/            crops at (94, 24) — produced by build_dataset

Writes:
    runs/lprnet_seed{seed}/
        weights/best.pt
        weights/last.pt
        snapshot_*                     same as train_yolo.py
        log.csv                        per-epoch loss + val CER
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset

from src.models.lprnet import (
    BLANK_IDX,
    INPUT_H,
    INPUT_W,
    LPRNet,
    encode_label,
    TNKB_RE,
    IDX_TO_CHAR,
)
from src.utils.determinism import enable_determinism
from src.utils.paths import REPO_ROOT


LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
LABELS_CSV = LPR_CROPS / "labels.csv"
TRAIN_TXT = LPR_CROPS / "lprnet_train.txt"
VAL_TXT = LPR_CROPS / "lprnet_val.txt"
RESIZED_DIR = LPR_CROPS / "resized"
RUNS_ROOT = REPO_ROOT / "runs"
CFG_PATH = REPO_ROOT / "configs" / "lprnet.yaml"


class LPRCropDataset(Dataset):
    def __init__(self, items: list[tuple[str, str]], img_root: Path, augment: bool):
        self.items = items
        self.img_root = img_root
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, list[int], int]:
        filename, label = self.items[idx]
        img = cv2.imread(str(self.img_root / filename))
        if img is None:
            raise RuntimeError(f"unreadable {filename}")
        if img.shape[:2] != (INPUT_H, INPUT_W):
            img = cv2.resize(img, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)

        if self.augment:
            img = self._augment(img)

        # BGR → RGB → CHW float32 in [0, 1]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)
        target = encode_label(label)
        return torch.from_numpy(img), target, len(target)

    @staticmethod
    def _augment(img: np.ndarray) -> np.ndarray:
        # Use the legacy np.random global, which is seeded deterministically per
        # worker by _worker_init_fn (and in the main process by enable_determinism
        # when num_workers=0). Fix #3: a fresh np.random.default_rng() per call
        # pulls OS entropy → augmentation was non-reproducible across runs.
        # Brightness/contrast
        alpha = 1.0 + np.random.uniform(-0.2, 0.2)  # contrast
        beta = np.random.uniform(-20, 20)           # brightness
        img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
        # JPEG re-compress with random quality
        if np.random.random() < 0.5:
            q = int(np.random.randint(60, 96))
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        # Light motion blur
        if np.random.random() < 0.2:
            k = int(np.random.choice([3, 5]))
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            img = cv2.filter2D(img, -1, kernel)
        return img


def collate(batch):
    """Pack variable-length CTC targets into a single 1-D tensor."""
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.tensor([t for b in batch for t in b[1]], dtype=torch.long)
    target_lengths = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return imgs, targets, target_lengths


def _worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker's np.random/random deterministically (Fix #3).

    `torch.initial_seed()` inside a worker = base_seed + worker_id, where
    base_seed is derived from the train loader's pinned `generator`. This makes
    the augmentation stream reproducible across runs while still differing per
    worker and per epoch (persistent_workers seed once at creation).
    """
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def load_items(split_path: Path, labels: dict[str, str]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for line in split_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line not in labels:
            continue
        items.append((line, labels[line]))
    return items


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=None, help="override config")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--name", default=None, help="run name (default: lprnet_seed{seed})")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        return result.stdout.strip() if result.returncode == 0 else "no-git"
    except Exception:
        return "no-git"


def get_pip_freeze() -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=30
        )
        return result.stdout
    except Exception:
        return ""


def cer(pred: str, gt: str) -> float:
    """Character error rate via dynamic programming Levenshtein."""
    n, m = len(pred), len(gt)
    if m == 0:
        return float(n > 0)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if pred[i - 1] == gt[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
            else:
                dp[i, j] = 1 + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m]) / m


def evaluate(model, loader, device) -> dict:
    model.eval()
    total_cer = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for imgs, targets, target_lengths in loader:
            imgs = imgs.to(device)
            log_probs = model(imgs)  # (T, B, C)
            preds = LPRNet.greedy_decode(log_probs)
            # Reconstruct GT strings from packed tensor
            offset = 0
            for i, tl in enumerate(target_lengths.tolist()):
                gt = "".join(IDX_TO_CHAR.get(c, "") for c in targets[offset : offset + tl].tolist())
                offset += tl
                total_cer += cer(preds[i], gt)
                total += 1
                if preds[i] == gt:
                    correct += 1
    return {
        "val_cer": total_cer / max(total, 1),
        "val_acc": correct / max(total, 1),
        "n": total,
    }


def main() -> None:
    args = parse_args()
    enable_determinism(args.seed, warn_only=True)  # CTCLoss backward has no CUDA-deterministic impl

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch is not None:
        cfg["batch_size"] = args.batch

    name = args.name or f"lprnet_seed{args.seed}"
    run_dir = RUNS_ROOT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(exist_ok=True)

    (run_dir / "snapshot_config.yaml").write_text(
        yaml.safe_dump({"cfg": cfg, "args": vars(args)}, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "snapshot_git_sha.txt").write_text(get_git_sha(), encoding="utf-8")
    (run_dir / "snapshot_pip_freeze.txt").write_text(get_pip_freeze(), encoding="utf-8")

    if not LABELS_CSV.exists():
        raise SystemExit(f"missing {LABELS_CSV} — run `python -m src.lprnet_data.build_dataset` first")

    # Load labels and splits
    with LABELS_CSV.open(encoding="utf-8") as fh:
        labels = {r["filename"]: r["label"] for r in csv.DictReader(fh) if r["label"]}
    train_items = load_items(TRAIN_TXT, labels)
    val_items = load_items(VAL_TXT, labels)
    print(f"[lprnet-train] train={len(train_items)} val={len(val_items)}")

    img_root = RESIZED_DIR if RESIZED_DIR.exists() else (LPR_CROPS / "images")
    train_ds = LPRCropDataset(train_items, img_root, augment=not args.no_augment)
    val_ds = LPRCropDataset(val_items, img_root, augment=False)
    nw = cfg["dataloader"]["num_workers"]
    dl_args = {
        "batch_size": cfg["batch_size"],
        "num_workers": nw,
        "pin_memory": cfg["dataloader"]["pin_memory"],
        "collate_fn": collate,
        "persistent_workers": nw > 0,  # avoid spawn-per-epoch on Windows
    }
    # Pin shuffling + per-worker augmentation RNG to args.seed (Fix #3).
    train_gen = torch.Generator()
    train_gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=True,
        generator=train_gen, worker_init_fn=_worker_init_fn, **dl_args,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **dl_args)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[lprnet-train] device={device}")
    model = LPRNet().to(device)
    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.reset_peak_memory_stats()
        print(f"[lprnet-train] VRAM after build: {torch.cuda.max_memory_allocated()/1e9:.3f} GB")

    optim = Adam(model.parameters(), lr=cfg["lr"])
    sched = StepLR(optim, step_size=cfg["scheduler"]["step_size"], gamma=cfg["scheduler"]["gamma"])

    if args.dry_run:
        print("[lprnet-train] --dry-run: exiting before training")
        return

    log_path = run_dir / "log.csv"
    with log_path.open("w", encoding="utf-8", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "train_loss", "val_cer", "val_acc"])

    best_cer = float("inf")
    n_epochs = cfg["epochs"]
    for epoch in range(1, n_epochs + 1):
        model.train()
        running = 0.0
        nb = 0
        for imgs, targets, target_lengths in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            log_probs = model(imgs)            # (T, B, C)
            input_lengths = torch.full(
                (log_probs.shape[1],), log_probs.shape[0], dtype=torch.long, device=device
            )
            loss = F.ctc_loss(
                log_probs, targets, input_lengths, target_lengths,
                blank=BLANK_IDX, zero_infinity=True,
            )
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optim.step()
            running += loss.item()
            nb += 1
            if epoch == 1 and nb == 1 and torch.cuda.is_available() and "cuda" in device:
                print(f"[lprnet-train] VRAM after batch 0: {torch.cuda.max_memory_allocated()/1e9:.3f} GB")
        sched.step()
        train_loss = running / max(nb, 1)
        metrics = evaluate(model, val_loader, device)
        with log_path.open("a", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(
                [epoch, f"{train_loss:.4f}", f"{metrics['val_cer']:.4f}", f"{metrics['val_acc']:.4f}"]
            )
        print(
            f"[lprnet-train] ep {epoch:3d}/{n_epochs} "
            f"loss={train_loss:.4f}  val_cer={metrics['val_cer']:.4f}  "
            f"val_acc={metrics['val_acc']:.4f}"
        )
        torch.save(model.state_dict(), weights_dir / "last.pt")
        if metrics["val_cer"] < best_cer:
            best_cer = metrics["val_cer"]
            torch.save(model.state_dict(), weights_dir / "best.pt")

    summary = {
        "seed": args.seed,
        "epochs_run": n_epochs,
        "best_val_cer": best_cer,
        "save_dir": str(run_dir),
    }
    (run_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[lprnet-train] DONE. best CER={best_cer:.4f}")


if __name__ == "__main__":
    main()
