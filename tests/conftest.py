"""Shared pytest fixtures.

Determinism first: this project's recent production bug was a *behavior* regression (real defects
flipped to "OK" between two runs). Tests must be deterministic, so we force CPU inference and seed
the RNGs BEFORE importing `src.gui.app` — which eagerly loads the real models at import time.
No mocks anywhere: real detector + classifier (from `models/`), real fixture images, real temp files.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]      # repo root: C:\insulator-detector
sys.path.insert(0, str(ROOT))

# Force CPU + deterministic defaults BEFORE app import (CUDA kernels are not bit-reproducible;
# CPU keeps the suite portable to CI and stable run-to-run). Hard-set, not setdefault, so an
# inherited GUI_DEVICE=cuda from the dev shell can't leak nondeterminism into the tests.
os.environ["DET_DEVICE"] = "cpu"
os.environ["GUI_DEVICE"] = "cpu"
os.environ.setdefault("DET_TILED", "0")         # default off for speed; integration tests opt in

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session", autouse=True)
def _seed_everything():
    random.seed(0)
    np.random.seed(0)
    import torch
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def app_module():
    """The GUI module, imported once (pays the ~16s model load a single time for the session)."""
    import src.gui.app as app
    return app


@pytest.fixture(scope="session")
def det(app_module):
    assert app_module.DET is not None, "detector failed to load from models/ — check models/detector.pt"
    return app_module.DET


@pytest.fixture(scope="session")
def judges(app_module):
    return app_module.JUDGES


@pytest.fixture
def img(fixtures_dir):
    """Open a fixture image by stem, e.g. img('defect_vchain') -> PIL.Image (RGB)."""
    from PIL import Image

    def _open(stem: str):
        return Image.open(fixtures_dir / f"{stem}.jpg").convert("RGB")

    return _open


def read_csv_text(path: Path) -> list[dict]:
    import csv
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
