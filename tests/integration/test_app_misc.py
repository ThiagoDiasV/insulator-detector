"""Coverage of app.py's remaining branches: device pick, weight fallback, the smart single/batch
router, share-image export, examples, model reload, the no-detection path, the CLI, and the
non-glass judge route. Real models where needed (marked slow); the rest is fast."""
import os
import sys

import pytest
from PIL import Image

import src.gui.app as app


# ------------------------------------------------------------------ fast (no model)
def test_best_device_returns_a_torch_device_string():
    assert app._best_device() in ("cuda:0", "cpu") or app._best_device().startswith("cuda")


def test_list_images_nonexistent_is_empty(tmp_path):
    assert app._list_images(str(tmp_path / "nope")) == []


def test_list_images_finds_supported_extensions(tmp_path, fixtures_dir):
    (tmp_path / "a.jpg").write_bytes((fixtures_dir / "healthy_chain.jpg").read_bytes())
    (tmp_path / "b.txt").write_text("nope")
    found = app._list_images(str(tmp_path))
    assert len(found) == 1 and found[0].endswith("a.jpg")


def test_whatsapp_jpg_writes_a_small_jpeg(fixtures_dir):
    out = app._whatsapp_jpg(Image.open(fixtures_dir / "tower_defect.jpg"), name="t/ower:1")
    assert os.path.exists(out) and out.endswith(".jpg")
    assert max(Image.open(out).size) <= 1600                  # downscaled longer side


def test_example_images_empty_when_dir_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "DET_VAL_IMAGES", tmp_path / "absent")
    assert app._example_images() == []


def test_example_images_lists_up_to_n(monkeypatch, tmp_path, fixtures_dir):
    monkeypatch.setattr(app, "DET_VAL_IMAGES", tmp_path)
    for i in range(3):
        (tmp_path / f"{i}.jpg").write_bytes((fixtures_dir / "healthy_chain.jpg").read_bytes())
    assert len(app._example_images(n=2)) == 2


def test_resolve_weights_runs_glob_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("DETECTOR_WEIGHTS", raising=False)
    monkeypatch.setattr(app, "MODELS_DIR", tmp_path / "no_models")    # no packaged detector.pt
    # runs/ is gitignored -> absent on CI, so the test builds its own runs/detector/.../best.pt
    # to exercise the glob fallback deterministically (instead of relying on the dev machine's runs/).
    w = tmp_path / "runs" / "detector" / "run1" / "weights" / "best.pt"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"x")
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path / "runs")
    assert app.resolve_detector_weights() == w


def test_save_feedback_survives_a_failed_image_copy(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "FEEDBACK_CSV", tmp_path / "feedback.csv")
    monkeypatch.setattr(app, "FEEDBACK_DIR", tmp_path / "imgs")
    # a directory path makes shutil.copy raise -> the except swallows it but the row is still logged
    msg = app.save_feedback(str(tmp_path), ["missing disc"], "x")
    assert "Saved" in msg
    assert (tmp_path / "feedback.csv").exists()


def test_main_list_models_prints_registry(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["app", "--list-models"])
    app.main()                                                # info path: no server launch
    out = capsys.readouterr().out
    assert "current" in out and "classifier models" in out


def test_main_deploy_path_builds_and_launches(monkeypatch):
    from src.pipeline import routing
    monkeypatch.setattr(routing, "_CKPT_OVERRIDE", {})
    launched = {}

    class _Demo:
        def queue(self):
            return self

        def launch(self, **kw):
            launched.update(kw)

    monkeypatch.setattr(app, "build_ui", lambda: _Demo())
    monkeypatch.setattr(sys, "argv", ["app", "--model", "current"])
    app.main()
    assert launched.get("server_port") == app.PORT            # reached the launch call with the dummy


def test_main_missing_checkpoint_exits(monkeypatch, tmp_path):
    monkeypatch.setitem(app.GLASS_MODELS, "current", tmp_path / "missing.pt")
    monkeypatch.setattr(sys, "argv", ["app", "--model", "current"])
    with pytest.raises(SystemExit):
        app.main()


# ------------------------------------------------------------------ slow (real model)
@pytest.mark.slow
def test_detector_predict_method(det, app_module, img):
    res = det.predict(img("defect_vchain"), app_module.CONF_DEFAULT)
    assert res is not None and hasattr(res, "boxes")


@pytest.mark.slow
def test_tile_detect_caps_oversize_source(det, app_module, img, monkeypatch):
    monkeypatch.setattr(app_module, "DET_TILE_MAXSIDE", 800)   # force the downscale-cap branch
    im = img("tower_defect")                                   # 2048 -> capped to 800 before tiling
    raw = det.tile_detect(im, im.size, app_module.DET_TILE_CONF)
    assert isinstance(raw, list)


@pytest.mark.slow
def test_analyze_reports_when_nothing_detected(app_module):
    blank = Image.new("RGB", (1280, 960), (130, 130, 130))    # no insulator
    ann, rows, summary = app_module.analyze(blank, app_module.CONF_DEFAULT)
    assert rows == []
    assert "No insulator" in summary or "Not assessed" in summary


@pytest.mark.slow
def test_judge_component_non_glass_uses_anomaly_route(app_module, img):
    im = img("healthy_chain")
    W, H = im.size
    verdict = app_module._judge_component("polymer insulator", [0, 0, W, H], im, W, H)
    assert isinstance(verdict, dict)                           # routed through the non-glass branch


@pytest.mark.slow
def test_reload_model_reloads_detector(app_module):
    status = app_module.reload_model()
    assert app_module.DET is not None
    assert isinstance(status, str) and "Detector" in status


@pytest.mark.slow
def test_analyze_smart_single_vs_none_vs_bad(app_module, fixtures_dir, tmp_path):
    # none
    outs = list(app_module.analyze_smart([], folder=""))
    assert "Upload" in outs[0][0]
    # bad file
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    outs = list(app_module.analyze_smart([str(bad)]))
    assert "Couldn't open" in outs[-1][0]
    # single good photo -> detailed analysis with a downloadable share image
    outs = list(app_module.analyze_smart([str(fixtures_dir / "tower_defect.jpg")]))
    summary, rows, gallery, csv_path, dl = outs[-1]
    assert "defect" in summary.lower()
    assert dl is not None and os.path.exists(dl)


@pytest.mark.slow
def test_analyze_batch_records_unreadable_as_error(app_module, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "RUNS_DIR", tmp_path)
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "broken.jpg").write_text("not an image")
    last = None
    for out in app_module.analyze_batch([], folder=str(folder)):
        last = out
    import csv
    rows = list(csv.DictReader(open(tmp_path / "batch_report.csv", encoding="utf-8-sig")))
    assert rows[0]["status"] == "Error"
