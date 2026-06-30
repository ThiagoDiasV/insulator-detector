"""End-to-end: the inspector flags rust on a real rusty-fitting crop — the exact case the
detector-first auto path misses on wide photos."""
from pathlib import Path

from PIL import Image

FX = Path(__file__).resolve().parents[1] / "fixtures"


def test_inspector_flags_rust_on_a_rusty_fitting(app_module):
    img = Image.open(FX / "rust_fitting.jpg").convert("RGB")
    md = app_module.inspect_rust(img)
    assert "rust likely" in md.lower()
    assert "vari-grip" in md          # the matching classifier wins on this corroded vari-grip crop
