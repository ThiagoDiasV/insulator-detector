"""Detector-class -> defect-judge routing and checkpoint resolution.
The override > models/ > runs/ precedence is what makes `--model` swaps and a fresh LFS clone both
work, so it's pinned here."""
from pathlib import Path

from src.common import config
from src.pipeline import routing


def test_judge_for_known_classes():
    g = routing.judge_for("glass insulator")
    assert (g.kind, g.model) == ("classifier", "glass-insulator")
    assert routing.judge_for("polymer insulator").kind == "anomaly"


def test_judge_for_unknown_class_is_none_judge():
    j = routing.judge_for("a component that does not exist")
    assert j is routing.NONE
    assert j.kind == "none"


def test_components_with_no_judge_are_none():
    for c in ("yoke", "spacer", "stockbridge damper", "sphere", "tower id plate"):
        assert routing.judge_for(c).kind == "none"


def test_classifier_ckpt_override_takes_precedence(monkeypatch, tmp_path):
    custom = tmp_path / "my_best.pt"
    custom.write_bytes(b"x")
    monkeypatch.setitem(routing._CKPT_OVERRIDE, "glass-insulator", custom)
    assert routing.judge_for("glass insulator").classifier_ckpt() == custom


def test_classifier_ckpt_prefers_packaged_models_dir_when_present():
    # this repo ships models/glass-insulator_efficientnet_b0.pt -> it must win over runs/
    ckpt = routing.judge_for("glass insulator").classifier_ckpt()
    assert ckpt == config.MODELS_DIR / "glass-insulator_efficientnet_b0.pt"
    assert ckpt.exists()


def test_classifier_ckpt_falls_back_to_runs_when_not_packaged():
    # a component with no models/ copy -> the runs/ convention path. Use a hypothetical name so the
    # test stays valid no matter which real classifiers get packaged into models/.
    ckpt = routing.Judge("classifier", "no-such-classifier").classifier_ckpt()
    assert ckpt == config.RUNS_DIR / "classifier" / "no-such-classifier_efficientnet_b0" / "best.pt"


def test_anomaly_run_is_pure_path():
    run = routing.Judge("anomaly", "polymer-insulator").anomaly_run("patchcore")
    assert run == config.RUNS_DIR / "anomaly" / "polymer-insulator_patchcore"


def test_best_anomaly_returns_none_when_no_weights():
    assert routing.Judge("anomaly", "no-such-model").best_anomaly() == (None, None)


def test_best_anomaly_finds_first_available_algo(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "RUNS_DIR", tmp_path)
    run = tmp_path / "anomaly" / "m_patchcore" / "v0"
    run.mkdir(parents=True)
    (run / "model.ckpt").write_bytes(b"x")
    algo, found = routing.Judge("anomaly", "m").best_anomaly()
    assert algo == "patchcore"
    assert found == tmp_path / "anomaly" / "m_patchcore"


def test_set_classifier_ckpt_records_override(monkeypatch):
    monkeypatch.setattr(routing, "_CKPT_OVERRIDE", {})
    routing.set_classifier_ckpt("glass-insulator", "/some/path.pt")
    assert routing._CKPT_OVERRIDE["glass-insulator"] == Path("/some/path.pt")
