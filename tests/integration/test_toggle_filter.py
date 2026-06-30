"""analyze() must honor the per-call `classes` set (driven by the UI toggles): insulators-only keeps
the glass insulator; rust-only filters it out. This is the contract the toggles depend on — without
it, flipping a toggle would change nothing."""
from pathlib import Path

import pytest
from PIL import Image

FX = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.slow
def test_analyze_respects_the_classes_filter(app_module, monkeypatch):
    app = app_module
    monkeypatch.setattr(app, "DET_TILED", True)              # match the shipped (tiled) behavior
    img = Image.open(FX / "tower_defect.jpg").convert("RGB")

    _, rows_ins, _ = app.analyze(img, 0.10, app.INSULATOR_CLASSES)
    assert any("insulator" in str(r[0]).lower() for r in rows_ins), "insulators-only should find the glass string"

    _, rows_rust, _ = app.analyze(img, 0.10, app.RUST_CLASSES)
    assert not any("glass insulator" in str(r[0]).lower() for r in rows_rust), "rust-only must filter out the glass string"
