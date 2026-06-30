# LPR Ablation Study

Component-wise ablation of multi-stage image restoration in YOLOv11-based ALPR pipelines under synthetic adverse weather. Indonesian plates.

## Configurations

| Config | Pipeline |
|---|---|
| C1 (Baseline) | YOLOv11s + LPRNet |
| C2 (Light)    | IAE-M + YOLOv11s + LPRNet |
| C3 (Heavy)    | MPRNet (frozen) + YOLOv11s + LPRNet |
| C4 (Full)     | MPRNet (frozen) + IAE-M + YOLOv11s + LPRNet |

Evaluation matrix: 4 configs × 3 seeds × 6 test subsets = 72 cells.

## Setup

```powershell
# 1. Clone the repo.
# 2. Place the prepared `data/` folder at the repo root (it is not committed).

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure paths.
cp .env.example .env
# Edit .env so LPR_DATA_ROOT points at your local copy of data/.
```

## Running a cell

```powershell
# Preflight sanity check:
pwsh scripts\preflight\preflight_01_pipeline.ps1

# Train one matrix cell (config + seed):
pwsh scripts\run_train_cell.ps1 -Config C2 -Seed 1
```

Training writes to `runs\C2_seed1\`. The full per-cell pipeline (train → finetune
LPRNet → end-to-end eval) is `scripts\run_cell_pipeline.ps1`.

## Repository layout

- `src/` — Python modules (audit, data prep, models, training, eval).
- `scripts/` — PowerShell wrappers and preflight scripts.
- `configs/` — YAML configs (data, training hparams, degradation, per-config cells).
- `data/` — gitignored; dataset lives here, but is shared out-of-band.
- `runs/` — gitignored; per-cell training outputs.
- `results/` — aggregated tables, figures, statistics.

## No Docker

Distribution intentionally simple: clone, `pip install -r requirements.txt`, edit `.env`, run scripts.

## Citation

```bibtex
@inproceedings{soesapto2025alpr,
  title     = {Evaluating Multi-Stage Image Restoration for License Plate
               Recognition in Adverse Weather Conditions},
  author    = {Soesapto, Nathanael Joshua and Dhanev, Timothy and
               Johannes, Nicholas Lowell and Andree, Williem},
  year      = {2025},
  institution = {Binus University}
}
```
