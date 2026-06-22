"""Central project paths.

All DATA paths are configurable via environment variables (no folder name
hard-coded in the source) — point them to wherever the data lives on disk. Defaults are neutral.
"""
from __future__ import annotations

import os
from pathlib import Path

# code root (goes up 3 levels from src/common/config.py)
ROOT = Path(__file__).resolve().parents[2]

# Data root (default = code root; override with the DATA_DIR env var)
DATA_DIR = Path(os.environ.get("DATA_DIR", str(ROOT)))

# Detection (COCO) — DET_DIR env var
DET_DIR = Path(os.environ.get("DET_DIR", str(DATA_DIR / "detection")))
DET_TRAIN_IMAGES = DET_DIR / "train"
DET_VAL_IMAGES = DET_DIR / "val"
DET_ANN_TRAIN = DET_DIR / "annotations" / "instances_train.json"
DET_ANN_VAL = DET_DIR / "annotations" / "instances_val.json"

# Supervised faults — FAULT_DIR / SUPERVISED_DIR env vars
FAULT_DIR = Path(os.environ.get("FAULT_DIR", str(DATA_DIR / "fault")))
SUPERVISED_DIR = Path(os.environ.get("SUPERVISED_DIR", str(FAULT_DIR / "supervised" / "defect_supervised")))
UNSUPERVISED_DIR = FAULT_DIR / "unsupervised"

# Outputs (models, reports) — next to the code by default; RUNS_DIR env var
RUNS_DIR = Path(os.environ.get("RUNS_DIR", str(ROOT / "runs")))

# Curated PRODUCTION weights, versioned in git via Git LFS (a fresh clone has these but no runs/).
# Model resolution prefers MODELS_DIR and falls back to RUNS_DIR on dev machines that still have runs/.
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(ROOT / "models")))


def device() -> str:
    """Preferred accelerator: MPS (Apple Silicon) -> CUDA -> CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
