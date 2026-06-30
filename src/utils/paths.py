"""Path discovery for the LPR project.

Friends drop a `.env` file at the repo root with paths that match their machine.
No code outside this module hard-codes paths.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass


REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def _resolve(env_var: str, default: Path) -> Path:
    value = os.environ.get(env_var)
    return Path(value).expanduser().resolve() if value else default


LPR_DATA_ROOT: Path = _resolve("LPR_DATA_ROOT", REPO_ROOT / "data")
LPR_RUNS_ROOT: Path = _resolve("LPR_RUNS_ROOT", REPO_ROOT / "runs")
LPR_CKPT_ROOT: Path = _resolve("LPR_CKPT_ROOT", REPO_ROOT / "checkpoints")


def render_data_yaml(
    template_path: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Substitute {{LPR_DATA_ROOT}} into the YOLO data config and return the rendered path.

    Ultralytics needs a literal path, but we want the source YAML to be machine-agnostic.
    Render at runtime to a temp location under the runs root.
    """
    template_path = template_path or REPO_ROOT / "configs" / "indonesian_lpr.yaml"
    out_dir = out_dir or LPR_RUNS_ROOT / "_rendered"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root_posix = str(LPR_DATA_ROOT).replace("\\", "/")
    text = template_path.read_text(encoding="utf-8")
    text = text.replace("{{LPR_DATA_ROOT}}", data_root_posix)

    out_path = out_dir / template_path.name
    out_path.write_text(text, encoding="utf-8")
    return out_path
