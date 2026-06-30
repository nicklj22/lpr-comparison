"""Train YOLOv11s for any of the four ablation configs (C1-C4).

ARCHITECTURE NOTE — load-bearing. The restoration modules (MPRNet, IAE-M) are
attached inside `_CellTrainer.get_model()`, NOT via `setattr(yolo.model, ...)`.
Ultralytics' DetectionTrainer builds its own DetectionModel inside `setup_model()`
and trains *that*, separate from the YOLO wrapper's `.model`. Attaching to the
wrapper puts the restoration modules on an orphan object that never enters the
forward pass — the original C3/C4 runs accumulated 0/19 IAE-M momentum buffers
across 100 epochs because of this.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from src.utils.determinism import enable_determinism
from src.utils.paths import REPO_ROOT, render_data_yaml

# `import torch` must come AFTER importing determinism, which sets
# CUBLAS_WORKSPACE_CONFIG at module-import time before CUDA init.
import torch


CONFIGS_DIR = REPO_ROOT / "configs"
CELLS_DIR = CONFIGS_DIR / "cells"
RUNS_ROOT = REPO_ROOT / "runs"


def _apply_restoration(m, x):
    """Run MPRNet (if attached) and IAE-M (if attached) on input `x`.

    Casts to fp32 around the restoration submodules: Ultralytics' BaseValidator
    calls `model.half()` whenever `trainer.amp` is on (regardless of our
    `half=False`), and IAE-M's `filter_defog` uses `torch.quantile` which
    rejects fp16. Caller's dtype is restored on return.
    """
    orig_dtype = x.dtype
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    if hasattr(m, "mprnet"):
        mp = m.mprnet
        mp_orig = next(mp.parameters()).dtype
        if mp_orig != torch.float32:
            mp.float()
        try:
            with torch.no_grad():
                x = mp(x).detach()
        finally:
            if mp_orig != torch.float32:
                mp.to(dtype=mp_orig)
    if hasattr(m, "iae_m"):
        ia = m.iae_m
        ia_orig = next(ia.parameters()).dtype
        if ia_orig != torch.float32:
            ia.float()
        try:
            x = ia(x)
        finally:
            if ia_orig != torch.float32:
                ia.to(dtype=ia_orig)
    if x.dtype != orig_dtype:
        x = x.to(orig_dtype)
    return x


def _pre_hook(m, inputs):
    """Route training (batch dict with 'img' key) and val/inference (bare tensor)
    through `_apply_restoration`. Defined at module scope (not closure) so that
    `torch.save(deepcopy(model))` can pickle the hook reference.
    """
    if not inputs:
        return None
    arg0 = inputs[0]
    if isinstance(arg0, dict):
        if "img" not in arg0:
            return None
        new_batch = dict(arg0)
        new_batch["img"] = _apply_restoration(m, arg0["img"])
        return (new_batch,) + inputs[1:]
    if torch.is_tensor(arg0):
        return (_apply_restoration(m, arg0),) + inputs[1:]
    return None


# Pin __module__ so pickled hook references resolve via the canonical dotted
# name. When this file runs via `python -m`, every function gets
# `__module__ == "__main__"`, which breaks loading from any other entry point.
_apply_restoration.__module__ = "src.train.train_yolo"
_pre_hook.__module__ = "src.train.train_yolo"

# Alias the running module under its dotted name. `python -m` registers it
# only as sys.modules["__main__"]; without this alias, pickle would re-import
# the file from disk, create a fresh module with new function objects, and
# the pickler's identity check would raise PicklingError on first save.
if __name__ == "__main__":
    import sys as _sys
    _sys.modules["src.train.train_yolo"] = _sys.modules[__name__]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["C1", "C2", "C3", "C4"], required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    p.add_argument("--device", default=None, help="e.g. cuda:0 or cpu (default: auto)")
    p.add_argument("--epochs", type=int, default=None, help="override base config epochs")
    p.add_argument("--batch", type=int, default=None, help="override base config batch")
    p.add_argument(
        "--mprnet-weights",
        default=None,
        help="path to MPRNet checkpoint for C3/C4 (default: checkpoints/mprnet_deblur.pth)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve config, attach hooks, print VRAM, then EXIT before training",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="resume from runs/{config}_seed{seed}/weights/last.pt",
    )
    p.add_argument(
        "--prerestored",
        action="store_true",
        help="C3/C4 fast path: train on MPRNet-precomputed images "
             "(data/processed_mprestored/) and SKIP the in-loop MPRNet hook. "
             "Run src/data/precompute_mprnet.py first. IAE-M still attaches for C4.",
    )
    return p.parse_args()


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "no-git"


def get_pip_freeze() -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout if result.returncode == 0 else ""
    except Exception:
        return ""


def _build_cell_trainer_class():
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    class _CellTrainer(DetectionTrainer):
        cell_cfg: dict = None
        mprnet_weights_path = None
        base_lr0: float = 0.01
        iae_lr_multiplier: float = 0.1
        _iaem_split_done: bool = False

        def get_model(self, cfg=None, weights=None, verbose=True):
            # super().get_model() runs intersect_dicts before our restoration
            # modules are attached, so saved iae_m/mprnet keys are filtered
            # out of the YOLO load. We re-load them ourselves below.
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)

            r = (self.cell_cfg or {}).get("restoration", {})

            if r.get("mprnet"):
                from src.models.mprnet_wrapper import MPRNetWrapper, load_mprnet_deblur

                mprnet_inner = load_mprnet_deblur(self.mprnet_weights_path)
                mprnet = MPRNetWrapper(mprnet_inner)
                mprnet.eval()
                # requires_grad here is cosmetic — Ultralytics' freeze logic in
                # _setup_train re-enables every False-grad floating tensor with
                # a warning, so we re-freeze in our _setup_train override.
                for p in mprnet.parameters():
                    p.requires_grad_(False)
                model.mprnet = mprnet
                print(f"[train] attached MPRNet to trainer.model ({sum(p.numel() for p in mprnet.parameters())/1e6:.2f}M params, frozen)")

            if r.get("iae_m"):
                from src.models.iae_m import IAEM

                iaem = IAEM()
                model.iae_m = iaem
                print(f"[train] attached IAE-M to trainer.model ({sum(p.numel() for p in iaem.parameters())/1e3:.1f}K params, trainable)")

            if weights is not None and (hasattr(model, "mprnet") or hasattr(model, "iae_m")):
                src_model = weights["model"] if isinstance(weights, dict) else weights
                saved_sd = src_model.float().state_dict()
                target_sd = model.state_dict()
                extra = {
                    k: v
                    for k, v in saved_sd.items()
                    if k in target_sd
                    and (k.startswith("iae_m.") or k.startswith("mprnet."))
                    and v.shape == target_sd[k].shape
                }
                if extra:
                    model.load_state_dict(extra, strict=False)
                    print(f"[train] loaded {len(extra)} restoration keys from checkpoint")

            if hasattr(model, "mprnet") or hasattr(model, "iae_m"):
                model.register_forward_pre_hook(_pre_hook)
                print("[train] forward pre-hook registered on trainer.model")

            return model

        def _move_iaem_to_own_group(self):
            if self._iaem_split_done:
                return
            m = unwrap_model(self.model)
            if not hasattr(m, "iae_m"):
                return

            iaem_params = list(m.iae_m.parameters())
            iaem_param_ids = {id(p) for p in iaem_params}
            for group in self.optimizer.param_groups:
                group["params"] = [
                    p for p in group["params"] if id(p) not in iaem_param_ids
                ]
            iaem_lr = self.base_lr0 * self.iae_lr_multiplier
            # initial_lr required: Ultralytics' per-batch warmup reads
            # x["initial_lr"] from each group. LambdaLR only auto-populates
            # initial_lr on groups present at scheduler build time.
            self.optimizer.add_param_group({
                "params": iaem_params,
                "lr": iaem_lr,
                "initial_lr": iaem_lr,
                "weight_decay": 0.0,
            })
            self._iaem_split_done = True
            print(f"[train] IAE-M moved to own param group, lr={iaem_lr:g}")

        def resume_training(self, ckpt):
            # Inject the IAE-M group BEFORE optimizer.load_state_dict() runs;
            # otherwise the 4-group saved state vs 3-group fresh optimizer
            # raises a group-count ValueError.
            opt_state = (ckpt or {}).get("optimizer") if isinstance(ckpt, dict) else None
            if opt_state is not None:
                saved_groups = opt_state.get("param_groups") or []
                m = unwrap_model(self.model)
                if hasattr(m, "iae_m") and len(saved_groups) > len(self.optimizer.param_groups):
                    self._move_iaem_to_own_group()
            super().resume_training(ckpt)

        def _model_train(self):
            # Keep MPRNet in eval mode after model.train(); otherwise BN running
            # stats inside MPRNet would drift batch-to-batch, silently changing
            # the restoration output.
            super()._model_train()
            m = unwrap_model(self.model)
            if hasattr(m, "mprnet"):
                m.mprnet.eval()

        def _setup_train(self):
            super()._setup_train()
            m = unwrap_model(self.model)

            if hasattr(m, "mprnet"):
                # Re-freeze: Ultralytics' freeze logic auto-unfreezes every
                # False-grad tensor with a warning.
                for p in m.mprnet.parameters():
                    p.requires_grad_(False)
                m.mprnet.eval()
                print("[train] MPRNet re-frozen + set to eval (post _setup_train)")

            if hasattr(m, "iae_m"):
                if not self._iaem_split_done:
                    self._move_iaem_to_own_group()
                # Rebuild scheduler so lr_lambdas covers the IAE-M group;
                # LambdaLR captures lambdas at construction and won't pick up
                # groups added later. Preserve last_epoch across the rebuild.
                old_last_epoch = self.scheduler.last_epoch
                self._setup_scheduler()
                self.scheduler.last_epoch = old_last_epoch
                print(f"[train] scheduler rebuilt for {len(self.optimizer.param_groups)} groups; last_epoch={old_last_epoch}")

    return _CellTrainer


def main() -> None:
    args = parse_args()

    enable_determinism(args.seed)

    base_cfg = load_yaml(CONFIGS_DIR / "train_yolo_base.yaml")
    cell_cfg = load_yaml(CELLS_DIR / f"{args.config}.yaml")

    if args.epochs is not None:
        base_cfg["epochs"] = args.epochs
    if args.batch is not None:
        base_cfg["batch"] = args.batch

    if args.prerestored:
        if args.config not in {"C3", "C4"}:
            raise SystemExit(
                f"--prerestored is only meaningful for C3/C4 (got {args.config}); "
                f"C1/C2 don't use MPRNet."
            )
        cell_cfg.setdefault("restoration", {})["mprnet"] = False
        cell_cfg["prerestored"] = True
        print(f"[train] --prerestored: MPRNet hook disabled; using pre-restored data path.")
        # Fail fast if the restored data isn't where it should be — clearer than
        # Ultralytics' generic dataset-not-found error.
        from src.utils.paths import LPR_DATA_ROOT
        mpr_train = LPR_DATA_ROOT / "processed_mprestored" / "images" / "train"
        if not mpr_train.exists():
            raise SystemExit(
                f"--prerestored set but {mpr_train} not found. Unzip "
                f"data_processed_mprestored.zip into {LPR_DATA_ROOT / 'processed_mprestored'} "
                f"(it must contain images/{{train,val,test}} and labels/{{train,val,test}})."
            )

    # Guard the costliest distribution mistake: C3/C4 in-loop on a consumer GPU.
    if args.config in {"C3", "C4"} and not args.prerestored:
        bar = "!" * 72
        print(
            f"\n{bar}\n"
            "[train] WARNING: C3/C4 WITHOUT --prerestored runs MPRNet IN-LOOP every\n"
            "[train] iteration. On an 8 GB GPU that is ~103 s/iter (~1,500 h per cell).\n"
            "[train] In-loop is only intended for a >=40 GB GPU (A100/Colab). On a\n"
            "[train] consumer GPU: STOP now, then re-run with -Prerestored using the\n"
            "[train] data_processed_mprestored data. See README 'Common mistakes'.\n"
            f"{bar}\n"
        )

    run_name = f"{args.config}_seed{args.seed}"
    run_dir = RUNS_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    last_pt = run_dir / "weights" / "last.pt"

    if args.resume and not last_pt.exists():
        raise SystemExit(
            f"--resume set but {last_pt} does not exist. Start a fresh run instead."
        )
    # Fresh-run guard for the documented resume leak: with exist_ok=True and an
    # existing last.pt, Ultralytics silently continues from it instead of
    # training from scratch — the "fresh" run would be a corrupted hybrid.
    if not args.resume and not args.dry_run and last_pt.exists():
        raise SystemExit(
            f"{last_pt} exists but --resume was not passed. A fresh run would "
            f"silently resume from it. Either pass "
            f"--resume to continue this cell, or delete {run_dir / 'weights'} "
            f"(archive best.pt first if you need it) for a true fresh start."
        )

    data_template = (
        REPO_ROOT / "configs" / "indonesian_lpr_mprestored.yaml"
        if args.prerestored
        else REPO_ROOT / "configs" / "indonesian_lpr.yaml"
    )
    data_yaml_path = render_data_yaml(data_template)

    # Snapshot artifacts BEFORE training so a crash still leaves them. Skip on
    # resume — don't overwrite the original training's snapshot.
    if not args.resume:
        (run_dir / "snapshot_config.yaml").write_text(
            yaml.safe_dump({"base": base_cfg, "cell": cell_cfg, "args": vars(args)}, sort_keys=False),
            encoding="utf-8",
        )
        (run_dir / "snapshot_git_sha.txt").write_text(get_git_sha(), encoding="utf-8")
        (run_dir / "snapshot_pip_freeze.txt").write_text(get_pip_freeze(), encoding="utf-8")
    print(f"[train] config={args.config} seed={args.seed} run_dir={run_dir} resume={args.resume}")

    from ultralytics import YOLO

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[train] device = {device}")

    # On resume, point YOLO wrapper at last.pt so train() can propagate
    # resume=path through to the trainer. On fresh, use the yaml for random init.
    if args.resume:
        model = YOLO(str(last_pt))
    else:
        model = YOLO(base_cfg["model"])

    CellTrainer = _build_cell_trainer_class()
    CellTrainer.cell_cfg = cell_cfg
    CellTrainer.mprnet_weights_path = args.mprnet_weights
    CellTrainer.base_lr0 = base_cfg["lr0"]
    CellTrainer.iae_lr_multiplier = base_cfg.get("iae_lr_multiplier", 0.1)

    _vram_logged = {"done": False}

    def _post_first_batch(trainer):
        # on_train_batch_end fires every batch; only report VRAM once.
        if _vram_logged["done"]:
            return
        _vram_logged["done"] = True
        if torch.cuda.is_available():
            print(
                f"[train] VRAM after batch 0: "
                f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB"
            )
    model.add_callback("on_train_batch_end", _post_first_batch)

    if args.dry_run:
        print("[train] --dry-run set; exiting before training")
        return

    train_kwargs = {
        "data": str(data_yaml_path),
        "epochs": base_cfg["epochs"],
        "imgsz": base_cfg["imgsz"],
        "batch": base_cfg["batch"],
        "optimizer": base_cfg["optimizer"],
        "lr0": base_cfg["lr0"],
        "lrf": base_cfg["lrf"],
        "momentum": base_cfg["momentum"],
        "weight_decay": base_cfg["weight_decay"],
        "warmup_epochs": base_cfg["warmup_epochs"],
        "warmup_momentum": base_cfg["warmup_momentum"],
        "warmup_bias_lr": base_cfg["warmup_bias_lr"],
        "box": base_cfg["box"],
        "cls": base_cfg["cls"],
        "dfl": base_cfg["dfl"],
        "hsv_h": base_cfg["hsv_h"],
        "hsv_s": base_cfg["hsv_s"],
        "hsv_v": base_cfg["hsv_v"],
        "degrees": base_cfg["degrees"],
        "translate": base_cfg["translate"],
        "scale": base_cfg["scale"],
        "shear": base_cfg["shear"],
        "perspective": base_cfg["perspective"],
        "flipud": base_cfg["flipud"],
        "fliplr": base_cfg["fliplr"],
        "mosaic": base_cfg["mosaic"],
        "close_mosaic": base_cfg["close_mosaic"],
        "mixup": base_cfg["mixup"],
        "copy_paste": base_cfg["copy_paste"],
        "amp": base_cfg["amp"],
        "patience": base_cfg["patience"],
        "workers": base_cfg["workers"],
        "cache": base_cfg["cache"],
        "deterministic": base_cfg["deterministic"],
        "project": str(RUNS_ROOT),
        "name": run_name,
        "exist_ok": True,
        "seed": args.seed,
        "device": device,
    }
    if args.resume:
        train_kwargs["resume"] = True
    results = model.train(trainer=CellTrainer, **train_kwargs)

    summary = {
        "config": args.config,
        "seed": args.seed,
        "device": device,
        "epochs_run": base_cfg["epochs"],
        "save_dir": str(getattr(results, "save_dir", run_dir)),
        "metrics": getattr(results, "results_dict", None),
    }
    (run_dir / "results.json").write_text(json.dumps(summary, default=str, indent=2), encoding="utf-8")
    print(f"[train] DONE. summary at {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
