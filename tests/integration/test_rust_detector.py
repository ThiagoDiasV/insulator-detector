"""End-to-end for the dedicated rust DETECTOR (models/rust_detector.pt): it loads as a SECOND model,
overlays orange 'rust' rows when the Rust toggle is on, and does NOT run when only Insulators is on
(the don't-degrade guarantee)."""
from pathlib import Path

import pytest
from PIL import Image

FX = Path(__file__).resolve().parents[1] / "fixtures"


def _need_rust(app):
    if app.RUST_DET is None:
        pytest.skip("models/rust_detector.pt not installed")


def test_rust_detector_loads_as_single_class(app_module):
    _need_rust(app_module)
    assert app_module.RUST_DET.model.names[0] == "rust"


@pytest.mark.slow
def test_analyze_overlays_a_rust_row(app_module, monkeypatch):
    app = app_module
    _need_rust(app)
    monkeypatch.setattr(app, "DET_TILED", True)             # rust is tiny -> tiles help it fire
    monkeypatch.setattr(app, "RUST_DET_CONF", 0.10)         # lenient so the fitting fires on CPU
    img = Image.open(FX / "rust_wide.jpg").convert("RGB")
    classes = app._classes_for_toggles(False, True)         # includes the "rust" sentinel
    _, rows, summary = app.analyze(img, 0.10, classes)
    assert any(r[0] == "rust" and "🟠" in str(r[1]) for r in rows), rows
    assert "rust spot" in summary


def test_rust_detector_silent_when_insulators_only(app_module, monkeypatch):
    """Rust toggle OFF -> the rust detector must not run at all (insulator path byte-for-byte unchanged)."""
    app = app_module
    calls = []
    monkeypatch.setattr(app, "_detect_rust", lambda *a, **k: calls.append(1) or [])
    img = Image.open(FX / "rust_wide.jpg").convert("RGB")
    app.analyze(img, 0.10, app.INSULATOR_CLASSES)           # no "rust" sentinel in the active set
    assert not calls, "rust detector must not run when the Rust toggle is off"
