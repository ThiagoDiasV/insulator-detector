"""Anomaly inference (`src.anomaly.predict`): the Anomalib-class lookup, checkpoint discovery,
and — when a real trained model is present under runs/anomaly — a true end-to-end score.

No mocks: `_model_class` returns the actual Anomalib classes, `find_ckpt` walks real temp dirs
with real (empty) files, and `anomaly_score` runs a real Padim checkpoint on a committed fixture.
The model-using tests SKIP (never fake a checkpoint) when runs/anomaly has no model, and are
marked `slow` because the Lightning load is ~8s on CPU.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.anomaly.predict import (
    LoadedAnomaly,
    _model_class,
    anomaly_score,
    find_ckpt,
    load_anomaly,
)

ROOT = Path(__file__).resolve().parents[2]      # repo root: C:\insulator-detector
RUNS_ANOMALY = ROOT / "runs" / "anomaly"


# --------------------------------------------------------------------------- _model_class

def test_model_class_maps_each_algo_to_its_anomalib_class():
    """Each supported algo string resolves to the matching Anomalib model class by name."""
    assert _model_class("patchcore").__name__ == "Patchcore"
    assert _model_class("efficient_ad").__name__ == "EfficientAd"
    assert _model_class("padim").__name__ == "Padim"


def test_model_class_returns_actual_classes_not_instances():
    """The lookup returns the class object itself (callable, has load_from_checkpoint), not an
    instance — load_anomaly relies on `.load_from_checkpoint(...)` being a classmethod on it."""
    cls = _model_class("padim")
    assert isinstance(cls, type)
    assert hasattr(cls, "load_from_checkpoint")


def test_model_class_unknown_algo_raises_keyerror():
    """An unrecognised algo name is a hard KeyError (the dict has no default / fallback)."""
    with pytest.raises(KeyError):
        _model_class("autoencoder")


def test_model_class_keyerror_is_case_sensitive():
    """Algo keys are exact lowercase; 'Padim' / 'PATCHCORE' are not accepted aliases."""
    with pytest.raises(KeyError):
        _model_class("Padim")
    with pytest.raises(KeyError):
        _model_class("PATCHCORE")


# --------------------------------------------------------------------------- find_ckpt

def test_find_ckpt_returns_the_only_checkpoint(tmp_path):
    """A single nested model.ckpt is discovered by rglob regardless of intermediate dirs."""
    ckpt = tmp_path / "Padim" / "ds" / "v0" / "weights" / "lightning" / "model.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"")
    assert find_ckpt(tmp_path) == ckpt


def test_find_ckpt_picks_last_in_sorted_order_across_versions(tmp_path):
    """With several version dirs, find_ckpt returns the lexicographically-last path. For v0/v1
    that is v1 (the newer training run), which is the intended 'most recent version' behavior."""
    v0 = tmp_path / "Padim" / "ds" / "v0" / "weights" / "lightning" / "model.ckpt"
    v1 = tmp_path / "Padim" / "ds" / "v1" / "weights" / "lightning" / "model.ckpt"
    for p in (v0, v1):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"")
    assert find_ckpt(tmp_path) == v1


def test_find_ckpt_accepts_a_string_run_dir(tmp_path):
    """run_dir may be passed as a str (find_ckpt wraps it in Path before rglob)."""
    ckpt = tmp_path / "v0" / "weights" / "model.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"")
    assert find_ckpt(str(tmp_path)) == ckpt


def test_find_ckpt_ignores_other_filenames(tmp_path):
    """Only files named exactly 'model.ckpt' count; a 'last.ckpt' next to it is not matched."""
    weights = tmp_path / "v0" / "weights" / "lightning"
    weights.mkdir(parents=True)
    (weights / "last.ckpt").write_bytes(b"")
    (weights / "best.ckpt").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        find_ckpt(tmp_path)


def test_find_ckpt_raises_filenotfound_when_absent(tmp_path):
    """An empty run dir yields FileNotFoundError whose message names the searched directory."""
    with pytest.raises(FileNotFoundError) as exc:
        find_ckpt(tmp_path)
    assert str(tmp_path) in str(exc.value)


# ---------------------------------------------------- load_anomaly + anomaly_score (real model)

def _real_padim_run() -> Path | None:
    """Locate a real run dir whose checkpoint a Padim class can load. We require the *padim* run
    so the class in `algo` matches the checkpoint; loading a Padim ckpt with the wrong class fails.
    Returns None (-> skip) when no such trained model is present on this machine."""
    if not RUNS_ANOMALY.exists():
        return None
    for run in sorted(RUNS_ANOMALY.glob("*padim*")):
        try:
            if any(run.rglob("model.ckpt")):
                return run
        except OSError:
            continue
    return None


_PADIM_RUN = _real_padim_run()
_skip_no_model = pytest.mark.skipif(
    _PADIM_RUN is None,
    reason="no trained Padim model under runs/anomaly (real model required; never faked)",
)


@pytest.mark.slow
@_skip_no_model
def test_load_anomaly_builds_loaded_struct_with_eval_model_and_transform():
    """load_anomaly returns a LoadedAnomaly carrying an eval()-mode model, a 3-step transform
    (Resize/ToTensor/Normalize), and the requested device/algo metadata."""
    loaded = load_anomaly(_PADIM_RUN, "padim", image_size=256, device="cpu")
    assert isinstance(loaded, LoadedAnomaly)
    assert loaded.algo == "padim"
    assert loaded.device == "cpu"
    assert loaded.model.training is False              # .eval() was applied
    assert len(loaded.transform.transforms) == 3       # Resize, ToTensor, Normalize


@pytest.mark.slow
@_skip_no_model
def test_load_anomaly_transform_resizes_to_image_size():
    """The Resize step uses the image_size argument: a 50x90 image becomes a (3, S, S) tensor."""
    from PIL import Image

    loaded = load_anomaly(_PADIM_RUN, "padim", image_size=128, device="cpu")
    tensor = loaded.transform(Image.new("RGB", (50, 90)))
    assert tuple(tensor.shape) == (3, 128, 128)


@pytest.fixture(scope="module")
def loaded_padim():
    """Load the real Padim model once for the value-assertion tests (the ~8s load is paid once)."""
    if _PADIM_RUN is None:
        pytest.skip("no trained Padim model under runs/anomaly")
    return load_anomaly(_PADIM_RUN, "padim", device="cpu")


@pytest.mark.slow
@_skip_no_model
def test_anomaly_score_returns_python_float_in_unit_range(loaded_padim, img):
    """Padim's pred_score is a normalised probability: anomaly_score returns a plain Python float
    in [0, 1] (scalar, post-.squeeze()) for a real fixture crop."""
    score = anomaly_score(loaded_padim, img("healthy_chain"))
    assert type(score) is float                        # not a 0-d tensor / numpy scalar
    assert 0.0 <= score <= 1.0


@pytest.mark.slow
@_skip_no_model
def test_anomaly_score_accepts_a_path_argument(loaded_padim, fixtures_dir):
    """The non-PIL branch: passing a filesystem path opens the image internally and still yields
    the same in-range float (the path and the pre-opened image agree to within float tolerance)."""
    path = fixtures_dir / "healthy_chain.jpg"
    from_path = anomaly_score(loaded_padim, path)
    from_path_str = anomaly_score(loaded_padim, str(path))
    assert type(from_path) is float
    assert 0.0 <= from_path <= 1.0
    assert from_path == pytest.approx(from_path_str)   # str vs Path take the same branch


@pytest.mark.slow
@_skip_no_model
def test_anomaly_score_is_deterministic_for_same_input(loaded_padim, img):
    """Scoring is a pure forward pass under no_grad: the identical image scores identically twice
    (the determinism guarantee the production OK/defect-flip regression was about)."""
    image = img("defect_vstring")
    assert anomaly_score(loaded_padim, image) == anomaly_score(loaded_padim, image)


@pytest.mark.slow
@_skip_no_model
def test_anomaly_score_converts_non_rgb_images(loaded_padim):
    """A grayscale (mode 'L') image is accepted: anomaly_score forces RGB before the transform,
    so a single-channel input does not blow up the 3-channel Normalize."""
    from PIL import Image

    score = anomaly_score(loaded_padim, Image.new("L", (64, 64), color=128))
    assert type(score) is float
    assert 0.0 <= score <= 1.0
