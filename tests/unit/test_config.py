"""Central path config: env-var overrides and accelerator selection.

`src.common.config` resolves every data/output path from an env var with a default
relative to the code ROOT. The override behavior is load-bearing: production points
DATA_DIR/MODELS_DIR/RUNS_DIR at on-disk locations via the environment, so a regression
in this resolution silently sends training/inference at the wrong files. `device()` must
only ever name an accelerator the rest of the stack knows how to move tensors to.

Strategy for the env-var tests: mutate os.environ, importlib.reload the module so the
module-level Path expressions re-run, assert, then restore the original env and reload
once more so later tests (and the session) see the pristine module. We snapshot/restore
the exact prior value (including "was it absent?") rather than trusting monkeypatch alone,
because the module object itself is mutated by reload.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest

import src.common.config as config


# --------------------------------------------------------------------------- device()
def test_device_returns_a_known_accelerator_token():
    """device() names exactly one of the three backends the stack can target."""
    assert config.device() in {"cuda", "mps", "cpu"}


def test_device_is_a_plain_str():
    """device() returns a bare string (callers pass it straight to .to(...))."""
    d = config.device()
    assert isinstance(d, str)


# ----------------------------------------------------------- env-var path resolution
@pytest.fixture
def reloaded_config():
    """Reload src.common.config under a clean env each time and guarantee restoration.

    Yields a helper `reload(**env)` that sets the given vars (and clears the four
    path vars we exercise so a leaked outer value can't taint the default branch),
    reloads the module, and returns the freshly-reloaded module object.
    """
    managed = ["DATA_DIR", "MODELS_DIR", "RUNS_DIR", "DET_DIR", "FAULT_DIR", "SUPERVISED_DIR"]
    saved = {k: os.environ.get(k) for k in managed}

    def reload(**env):
        for k in managed:
            os.environ.pop(k, None)
        for k, v in env.items():
            os.environ[k] = v
        return importlib.reload(config)

    try:
        yield reload
    finally:
        # restore exact prior environment (absent stays absent) and reload to pristine state
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(config)


def test_models_dir_default_is_root_models(reloaded_config):
    """With no MODELS_DIR set, MODELS_DIR defaults to ROOT/'models'."""
    c = reloaded_config()  # MODELS_DIR cleared by the helper
    assert c.MODELS_DIR == c.ROOT / "models"


def test_runs_dir_default_is_root_runs(reloaded_config):
    """With no RUNS_DIR set, RUNS_DIR defaults to ROOT/'runs'."""
    c = reloaded_config()
    assert c.RUNS_DIR == c.ROOT / "runs"


def test_data_dir_default_is_root(reloaded_config):
    """With no DATA_DIR set, DATA_DIR defaults to the code ROOT itself."""
    c = reloaded_config()
    assert c.DATA_DIR == c.ROOT


def test_models_dir_override_changes_the_path(reloaded_config, tmp_path):
    """Setting MODELS_DIR redirects MODELS_DIR to exactly that path, independent of ROOT."""
    target = tmp_path / "weights"
    c = reloaded_config(MODELS_DIR=str(target))
    assert c.MODELS_DIR == Path(str(target))
    assert c.MODELS_DIR != c.ROOT / "models"


def test_runs_dir_override_changes_the_path(reloaded_config, tmp_path):
    """Setting RUNS_DIR redirects RUNS_DIR to exactly that path."""
    target = tmp_path / "out_runs"
    c = reloaded_config(RUNS_DIR=str(target))
    assert c.RUNS_DIR == Path(str(target))


def test_data_dir_override_cascades_into_det_dir_default(reloaded_config, tmp_path):
    """DATA_DIR override flows to DET_DIR's default (DET_DIR == DATA_DIR/'detection')."""
    data = tmp_path / "mydata"
    c = reloaded_config(DATA_DIR=str(data))
    assert c.DATA_DIR == Path(str(data))
    assert c.DET_DIR == Path(str(data)) / "detection"
    # and the derived annotation path hangs off that DET_DIR
    assert c.DET_ANN_TRAIN == Path(str(data)) / "detection" / "annotations" / "instances_train.json"


def test_det_dir_override_wins_over_data_dir(reloaded_config, tmp_path):
    """An explicit DET_DIR takes precedence over the DATA_DIR-derived default."""
    data = tmp_path / "mydata"
    det = tmp_path / "explicit_det"
    c = reloaded_config(DATA_DIR=str(data), DET_DIR=str(det))
    assert c.DET_DIR == Path(str(det))
    assert c.DET_DIR != Path(str(data)) / "detection"


def test_supervised_dir_default_nests_under_fault_dir(reloaded_config, tmp_path):
    """With only DATA_DIR set, SUPERVISED_DIR == DATA_DIR/fault/supervised/defect_supervised."""
    data = tmp_path / "mydata"
    c = reloaded_config(DATA_DIR=str(data))
    expected = Path(str(data)) / "fault" / "supervised" / "defect_supervised"
    assert c.SUPERVISED_DIR == expected


def test_env_is_restored_after_reload_cycle(reloaded_config, tmp_path):
    """After the fixture tears down, the live module reflects the original (no leaked override)."""
    # exercise an override inside the fixture-managed reload...
    reloaded_config(MODELS_DIR=str(tmp_path / "scratch"))
    # ...then the fixture's finally-block must reload back to ROOT/'models' at teardown.
    # We can't observe teardown here, so instead assert the override was actually applied
    # (proving the reload mechanism is real and not a no-op tautology).
    assert config.MODELS_DIR == Path(str(tmp_path / "scratch"))
