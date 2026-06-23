"""Defect-probability extraction and the plain-language status mapping.
These decide what the engineer sees ("DEFECT: ..." vs "OK") from a raw judge dict, so the
threshold and label-selection behavior must be pinned exactly."""
import pytest

import src.gui.app as app


# ----------------------------------------------------------------- _p_defect
def test_p_defect_from_softmax_is_one_minus_good():
    assert app._p_defect({"probs": {"good": 0.2, "missing-cap": 0.8}}) == pytest.approx(0.8)


def test_p_defect_good_one_is_zero():
    assert app._p_defect({"probs": {"good": 1.0}}) == 0.0


def test_p_defect_empty_probs_falls_back_to_zero():
    # an empty dict is falsy -> not used; no defect/confidence -> 0
    assert app._p_defect({"probs": {}}) == 0.0


def test_p_defect_uses_confidence_only_when_flagged_defect():
    assert app._p_defect({"confidence": 0.7, "defect": True}) == pytest.approx(0.7)
    assert app._p_defect({"confidence": 0.7, "defect": False}) == 0.0
    assert app._p_defect({"confidence": 0.7}) == 0.0          # no 'defect' key


def test_p_defect_empty_dict_is_zero():
    assert app._p_defect({}) == 0.0


# ----------------------------------------------------------------- user_status
def test_status_classifier_defect_above_threshold():
    det = {"judge": "classifier", "probs": {"good": 0.1, "missing-cap": 0.9}}
    color, text, problem = app.user_status(det)
    assert problem is True
    assert color == app.COLOR_DEFECT
    assert text == "DEFECT: missing cap (90%)"      # label mapped via DEFECT_LABELS, p as %


def test_status_classifier_ok_below_threshold():
    det = {"judge": "classifier", "probs": {"good": 0.95, "missing-cap": 0.05}}
    color, text, problem = app.user_status(det)
    assert problem is False
    assert text == "OK"
    assert color == app.COLOR_OK


def test_status_threshold_is_inclusive(monkeypatch):
    # p_defect exactly == ALARM_THRESHOLD must alarm (>=), one tick below must not
    monkeypatch.setattr(app, "ALARM_THRESHOLD", 0.50)
    at = {"judge": "classifier", "probs": {"good": 0.50, "rust": 0.50}}
    below = {"judge": "classifier", "probs": {"good": 0.51, "rust": 0.49}}
    assert app.user_status(at)[2] is True
    assert app.user_status(below)[2] is False


def test_status_classifier_error_is_not_checked():
    det = {"judge": "classifier", "status": "erro (RuntimeError)"}
    color, text, problem = app.user_status(det)
    assert (text, problem) == ("not checked", False)
    assert color == app.COLOR_NONE


def test_status_defect_label_picks_top_non_good_class():
    det = {"judge": "classifier", "probs": {"good": 0.1, "rust": 0.3, "missing-cap": 0.6}}
    _, text, _ = app.user_status(det)
    assert text.startswith("DEFECT: missing cap")     # 0.6 > 0.3 -> missing-cap wins


def test_status_anomaly_never_alarms():
    assert app.user_status({"judge": "anomaly"}) == (app.COLOR_OK, "OK", False)
    assert app.user_status({"judge": "anomaly", "status": "x"})[1] == "not checked"


def test_status_unjudged_component_is_located():
    assert app.user_status({"judge": "none"}) == (app.COLOR_NONE, "located", False)


# ----------------------------------------------------------------- _row_status
@pytest.mark.parametrize("det,expected", [
    ({"judge": "classifier", "probs": {"good": 0.0, "rust": 1.0}}, "🔴 DEFECT: rust (100%)"),
    ({"judge": "classifier", "probs": {"good": 1.0}}, "✅ OK"),
    ({"judge": "none"}, "⬜ located"),
    ({"judge": "classifier", "status": "erro"}, "➖ not checked"),
])
def test_row_status_prefixes(det, expected):
    assert app._row_status(det) == expected


# ----------------------------------------------------------------- comp_label
def test_comp_label_maps_known_and_passes_through_unknown():
    assert app.comp_label("stockbridge damper") == "Stockbridge damper"
    assert app.comp_label("glass insulator") == "glass insulator"
    assert app.comp_label("totally unknown thing") == "totally unknown thing"
