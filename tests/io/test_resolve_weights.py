"""Detector weight resolution: env override > packaged models/ > newest runs/ checkpoint.
A fresh LFS clone has only models/, so the models/ fallback must win when no env is set."""
import src.gui.app as app
from src.common import config


def test_env_var_wins_when_the_file_exists(monkeypatch, tmp_path):
    w = tmp_path / "custom.pt"
    w.write_bytes(b"x")
    monkeypatch.setenv("DETECTOR_WEIGHTS", str(w))
    assert app.resolve_detector_weights() == w


def test_env_var_ignored_when_file_missing_falls_to_models(monkeypatch):
    monkeypatch.setenv("DETECTOR_WEIGHTS", str(config.MODELS_DIR / "does_not_exist.pt"))
    assert app.resolve_detector_weights() == config.MODELS_DIR / "detector.pt"


def test_packaged_models_used_when_no_env(monkeypatch):
    monkeypatch.delenv("DETECTOR_WEIGHTS", raising=False)
    resolved = app.resolve_detector_weights()
    assert resolved == config.MODELS_DIR / "detector.pt"
    assert resolved.exists()
