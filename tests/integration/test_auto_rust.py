"""Automatic rust in the main scan: with the Rust class active, analyze() finds + flags rusty
hardware (the win unlocked by the stronger yolo11s detector). Insulators-only must add NO rust
(the don't-degrade guarantee)."""
from pathlib import Path

import pytest
from PIL import Image

FX = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.slow
def test_auto_rust_flags_a_rusty_fitting(app_module, monkeypatch):
    app = app_module
    monkeypatch.setattr(app, "DET_TILED", True)               # rust hardware is found via the tile pass
    img = Image.open(FX / "rust_wide.jpg").convert("RGB")
    _, rows, _ = app.analyze(img, 0.10, app.INSULATOR_CLASSES | app.RUST_CLASSES)
    assert any("rust" in str(r[1]).lower() for r in rows), "rust must be flagged when the Rust class is active"


def test_insulators_only_adds_no_rust(app_module):
    app = app_module
    img = Image.open(FX / "rust_wide.jpg").convert("RGB")
    _, rows, _ = app.analyze(img, 0.10, app.INSULATOR_CLASSES)  # rust NOT in the active set -> filtered out
    assert not any("rust" in str(r[1]).lower() for r in rows)
