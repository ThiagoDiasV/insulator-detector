"""Caminhos centrais do projeto.

Todos os caminhos de DADOS são configuráveis por variável de ambiente (sem nome de pasta
fixo no código) — aponte-os para onde os dados estiverem no disco. Defaults são neutros.
"""
from __future__ import annotations

import os
from pathlib import Path

# raiz do código (sobe 3 níveis a partir de src/common/config.py)
ROOT = Path(__file__).resolve().parents[2]

# Raiz dos dados (default = raiz do código; sobrescreva com a env DATA_DIR)
DATA_DIR = Path(os.environ.get("DATA_DIR", str(ROOT)))

# Detecção (COCO) — env DET_DIR
DET_DIR = Path(os.environ.get("DET_DIR", str(DATA_DIR / "detection")))
DET_TRAIN_IMAGES = DET_DIR / "train"
DET_VAL_IMAGES = DET_DIR / "val"
DET_ANN_TRAIN = DET_DIR / "annotations" / "instances_train.json"
DET_ANN_VAL = DET_DIR / "annotations" / "instances_val.json"

# Defeitos supervisionados — env FAULT_DIR / SUPERVISED_DIR
FAULT_DIR = Path(os.environ.get("FAULT_DIR", str(DATA_DIR / "fault")))
SUPERVISED_DIR = Path(os.environ.get("SUPERVISED_DIR", str(FAULT_DIR / "supervised" / "defect_supervised")))
UNSUPERVISED_DIR = FAULT_DIR / "unsupervised"

# Saídas (modelos, relatórios) — junto do código por padrão; env RUNS_DIR
RUNS_DIR = Path(os.environ.get("RUNS_DIR", str(ROOT / "runs")))


def device() -> str:
    """Acelerador preferido: MPS (Apple Silicon) -> CUDA -> CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
