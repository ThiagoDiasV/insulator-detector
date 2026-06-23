"""End-to-end pipeline tests for `src/pipeline/run.py`.

Real models only (no mocks): the supervised glass classifier from `models/`, the
`efficient_ad` anomaly model from `runs/anomaly/`, and the YOLO detector from
`models/detector.pt`. Every model-using test is marked @pytest.mark.slow.

Hand-derived expectations (measured once against the committed fixtures, then pinned):
  * glass `defect_vchain` -> label "missing-cap", non-good prob ~0.999
  * glass `healthy_chain` -> label "good",        non-good prob ~0.000
  * polymer `defect_vstring` -> anomaly route, algo "efficient_ad" (patchcore/padim
    have no model.ckpt on disk, so best_anomaly() falls through to efficient_ad)
  * detector on `tower_defect.jpg` @conf=0.25 -> >=1 box, first is "glass insulator"
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.pipeline import routing
from src.pipeline.run import Judges, run_detection
import src.pipeline.run as run_mod

ROOT = Path(__file__).resolve().parents[2]
DETECTOR = ROOT / "models" / "detector.pt"


# --------------------------------------------------------------------------- #
# Judges.judge — classifier route (the strong supervised path)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_judge_glass_classifier_shape_and_keys(img):
    """A glass-insulator crop is routed to the supervised classifier and yields a
    full verdict dict: judge=classifier, plus model/defect/label/confidence/probs."""
    j = Judges("cpu")
    r = j.judge("glass insulator", img("defect_vchain"))

    assert r["judge"] == "classifier"
    assert r["model"] == "glass-insulator"
    # probs is the softmax over the two trained classes; values sum to 1.
    assert set(r["probs"].keys()) == {"good", "missing-cap"}
    assert r["probs"]["good"] + r["probs"]["missing-cap"] == pytest.approx(1.0, abs=1e-5)
    # label is the argmax class; confidence is its (rounded) probability.
    assert r["label"] in {"good", "missing-cap"}
    assert r["confidence"] == pytest.approx(r["probs"][r["label"]], abs=1e-4)
    # defect == (label != "good")  — the contract used by the GUI.
    assert r["defect"] == (r["label"] != "good")
    # confidence is rounded to 4 dp by run.py (line 47).
    assert r["confidence"] == round(r["confidence"], 4)


@pytest.mark.slow
def test_judge_glass_defect_vs_healthy(img):
    """The known-defective V-chain must score a strictly higher non-good (missing-cap)
    probability than the healthy chain — the core behavior the pipeline exists to catch."""
    j = Judges("cpu")
    defect = j.judge("glass insulator", img("defect_vchain"))
    healthy = j.judge("glass insulator", img("healthy_chain"))

    def non_good(verdict):
        return sum(p for k, p in verdict["probs"].items() if k != "good")

    assert non_good(defect) > non_good(healthy)
    # Pin the actual measured verdicts, not just the ordering.
    assert defect["label"] == "missing-cap" and defect["defect"] is True
    assert healthy["label"] == "good" and healthy["defect"] is False
    assert non_good(defect) > 0.5      # confidently defective
    assert non_good(healthy) < 0.5     # confidently healthy


@pytest.mark.slow
def test_judge_classifier_model_cache(img):
    """Second judge() on the same component reuses the cached LoadedClassifier:
    `_clf` is populated after the first call and the object identity is stable."""
    j = Judges("cpu")
    assert j._clf == {}                       # nothing loaded yet

    j.judge("glass insulator", img("healthy_chain"))
    assert "glass-insulator" in j._clf        # cache key = Judge.model
    loaded_first = j._clf["glass-insulator"]

    j.judge("glass insulator", img("defect_vchain"))
    assert j._clf["glass-insulator"] is loaded_first   # same object, not reloaded
    assert len(j._clf) == 1                             # no extra entries created


# --------------------------------------------------------------------------- #
# Judges.judge — anomaly route
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_judge_polymer_anomaly_route(img):
    """`polymer insulator` is anomaly-routed. An efficient_ad model exists under
    runs/anomaly (patchcore/padim lack model.ckpt), so judge() takes the ANOMALY
    branch and returns a numeric anomaly_score. (Branch taken: anomaly-present.)"""
    j = Judges("cpu")
    # The anomaly model lives under runs/ (gitignored, not committed) -> absent on CI / a fresh
    # clone. Skip the present-branch assertion there; assert against whatever algo is on disk.
    algo, run = routing.judge_for("polymer insulator").best_anomaly()
    if run is None:
        pytest.skip("no polymer-insulator anomaly model on disk (runs/ not committed)")

    r = j.judge("polymer insulator", img("defect_vstring"))
    assert r["judge"] == "anomaly"
    assert r["model"] == "polymer-insulator"
    assert r["algo"] == algo
    assert isinstance(r["anomaly_score"], float)
    assert r["anomaly_score"] == round(r["anomaly_score"], 4)   # rounded to 4 dp
    assert r["anomaly_score"] >= 0.0
    assert "no calibrated threshold" in r["nota"]
    assert "status" not in r          # not the modelo-ausente shape


@pytest.mark.slow
def test_judge_anomaly_model_cache(img):
    """The anomaly model is cached in `_ano` under "<model>_<algo>" and reused."""
    j = Judges("cpu")
    algo, run = routing.judge_for("polymer insulator").best_anomaly()
    if run is None:
        pytest.skip("no polymer-insulator anomaly model on disk (runs/ not committed)")
    key = f"polymer-insulator_{algo}"
    assert j._ano == {}
    j.judge("polymer insulator", img("defect_vstring"))
    assert key in j._ano
    loaded = j._ano[key]

    j.judge("polymer insulator", img("healthy_chain"))
    assert j._ano[key] is loaded
    assert len(j._ano) == 1


def test_judge_anomaly_model_absent(img):
    """An anomaly-routed component whose weights are NOT on disk
    (`glass insulator big shackle`) returns the 'modelo ausente' status dict —
    no score, no crash. (Branch taken: anomaly-absent / run is None.)"""
    j = Judges("cpu")
    algo, run = routing.judge_for("glass insulator big shackle").best_anomaly()
    assert run is None, "fixture assumption: this shackle has no anomaly weights"

    r = j.judge("glass insulator big shackle", img("healthy_chain"))
    assert r == {"judge": "anomaly", "status": "modelo ausente",
                 "model": "glass-insulator-big-shackle"}


# --------------------------------------------------------------------------- #
# Judges.judge — classifier-missing and no-route branches
# --------------------------------------------------------------------------- #
def test_judge_classifier_model_absent(img, monkeypatch):
    """If the routed classifier checkpoint does not exist, judge() returns the
    'modelo ausente' status dict instead of loading a model (run.py line 42).
    We force the miss via set_classifier_ckpt -> a path that doesn't exist."""
    monkeypatch.setitem(routing._CKPT_OVERRIDE, "glass-insulator",
                        ROOT / "__definitely_missing__" / "best.pt")
    j = Judges("cpu")
    r = j.judge("glass insulator", img("healthy_chain"))
    assert r == {"judge": "classifier", "status": "modelo ausente",
                 "model": "glass-insulator"}
    assert j._clf == {}        # nothing was loaded into the cache


def test_judge_no_route(img):
    """A component with no defect judge ('sphere') and an unknown class both fall
    through routing.NONE -> judge() returns the 'localized only' dict (line 61)."""
    j = Judges("cpu")
    expected = {"judge": "none", "nota": "component only localized (no defect judge)"}
    assert j.judge("sphere", img("healthy_chain")) == expected
    assert j.judge("totally unknown class xyz", img("healthy_chain")) == expected
    # the no-route path must never touch a model cache
    assert j._clf == {} and j._ano == {}


# --------------------------------------------------------------------------- #
# run_detection — full detector + judge flow
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_run_detection_returns_component_bbox_dicts(fixtures_dir):
    """run_detection on a real drone image with models/detector.pt returns a list of
    per-component dicts; each has a string `component`, a 4-float `bbox`, a det_conf in
    (conf, 1], and a merged judge verdict (so a 'judge' key from Judges.judge)."""
    assert DETECTOR.exists(), "models/detector.pt is required for this test"
    j = Judges("cpu")
    conf = 0.25
    out = run_detection(fixtures_dir / "tower_defect.jpg", DETECTOR, j, conf=conf)

    assert isinstance(out, list) and len(out) >= 1
    for d in out:
        assert isinstance(d["component"], str) and d["component"]
        bbox = d["bbox"]
        assert isinstance(bbox, list) and len(bbox) == 4
        assert all(isinstance(v, float) for v in bbox)
        x1, y1, x2, y2 = bbox
        assert x2 > x1 and y2 > y1            # well-formed, non-empty box
        assert conf < d["det_conf"] <= 1.0    # YOLO filtered below conf
        assert d["det_conf"] == round(d["det_conf"], 3)
        assert "judge" in d                   # verdict was merged in

    # tower_defect contains a glass insulator -> it gets the classifier verdict shape.
    first = out[0]
    assert first["component"] == "glass insulator"
    assert first["judge"] == "classifier"
    assert set(first["probs"].keys()) == {"good", "missing-cap"}


@pytest.mark.slow
def test_run_detection_respects_conf_threshold(fixtures_dir):
    """A higher confidence threshold can only keep a subset of the boxes a lower one
    keeps (YOLO conf filter is monotonic), and every kept box clears the threshold."""
    j = Judges("cpu")
    low = run_detection(fixtures_dir / "tower_defect.jpg", DETECTOR, j, conf=0.10)
    high = run_detection(fixtures_dir / "tower_defect.jpg", DETECTOR, j, conf=0.90)
    assert len(high) <= len(low)
    assert all(d["det_conf"] > 0.90 for d in high)


# --------------------------------------------------------------------------- #
# main() — in-process via monkeypatched sys.argv, no server launched
# --------------------------------------------------------------------------- #
def test_main_no_mode_errors(monkeypatch, capsys):
    """With neither (--image+--detector) nor (--crop+--crop-class), main() calls
    ap.error -> SystemExit(2) and prints a usage message to stderr."""
    monkeypatch.setattr("sys.argv", ["run.py"])
    with pytest.raises(SystemExit) as exc:
        run_mod.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--image" in err and "--crop" in err


@pytest.mark.slow
def test_main_single_crop_judge_path(monkeypatch, capsys, fixtures_dir, tmp_path):
    """main() in single-crop judge mode (--crop + --crop-class) judges one crop,
    prints the JSON report and a summary line, and writes --out — all in-process,
    no server. The defective glass crop must report 1 component / 1 with defect."""
    out_file = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", [
        "run.py",
        "--crop", str(fixtures_dir / "defect_vchain.jpg"),
        "--crop-class", "glass insulator",
        "--out", str(out_file),
    ])
    run_mod.main()

    stdout = capsys.readouterr().out
    # The summary line is hand-derived: one crop in, classifier says missing-cap.
    assert "[summary] 1 components | 1 with defect" in stdout

    # The printed JSON is a 1-element report whose entry carries the crop class,
    # a null bbox (single-crop mode), and the classifier verdict.
    report = json.loads(stdout.split("\n[summary]")[0])
    assert isinstance(report, list) and len(report) == 1
    entry = report[0]
    assert entry["component"] == "glass insulator"
    assert entry["bbox"] is None
    assert entry["judge"] == "classifier"
    assert entry["defect"] is True and entry["label"] == "missing-cap"

    # --out was written with the same content that was printed.
    written = json.loads(out_file.read_text())
    assert written == report


@pytest.mark.slow
def test_main_full_image_detector_path(monkeypatch, capsys, fixtures_dir):
    """main() in full mode (--image + --detector) runs the detector then judges each
    crop, in-process. Exercises the run_detection branch of main() (run.py line 94)
    and asserts the printed report matches what run_detection would return."""
    monkeypatch.setattr("sys.argv", [
        "run.py",
        "--image", str(fixtures_dir / "tower_defect.jpg"),
        "--detector", str(DETECTOR),
        "--conf", "0.25",
    ])
    run_mod.main()
    out = capsys.readouterr().out

    report = json.loads(out.split("\n[summary]")[0])
    assert isinstance(report, list) and len(report) >= 1
    # full mode populates a real bbox (4 floats) per detection — not None like crop mode.
    assert all(isinstance(r["bbox"], list) and len(r["bbox"]) == 4 for r in report)
    assert report[0]["component"] == "glass insulator"
    n_def = sum(1 for r in report if r.get("defect"))
    assert f"[summary] {len(report)} components | {n_def} with defect" in out


@pytest.mark.slow
def test_main_crop_healthy_summary(monkeypatch, capsys, fixtures_dir):
    """A healthy crop through the single-crop path reports 0 defects in the summary
    (exercises the n_def==0 branch of the summary counter)."""
    monkeypatch.setattr("sys.argv", [
        "run.py",
        "--crop", str(fixtures_dir / "healthy_chain.jpg"),
        "--crop-class", "glass insulator",
    ])
    run_mod.main()
    out = capsys.readouterr().out
    assert "[summary] 1 components | 0 with defect" in out
    report = json.loads(out.split("\n[summary]")[0])
    assert report[0]["defect"] is False
