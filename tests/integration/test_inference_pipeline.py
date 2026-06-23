"""Real detector + classifier on fixture images: shapes/invariants of the inference path.
No mocks — the actual models from models/ run on CPU."""
import pytest

pytestmark = pytest.mark.slow


def test_detector_finds_a_glass_chain(det, app_module, img):
    raw = det.detect(img("tower_defect"), app_module.CONF_DEFAULT)
    glass = [r for r in app_module._merge_same_class(raw) if r[0] == "glass insulator"]
    assert len(glass) >= 1
    for _, conf, (x1, y1, x2, y2) in glass:
        assert 0.0 <= conf <= 1.0
        assert x2 > x1 and y2 > y1                              # a valid, non-degenerate box


def test_tile_detect_only_emits_glass_within_canvas(det, app_module, img):
    im = img("tower_defect")
    W, H = im.size
    raw = det.tile_detect(im, (W, H), app_module.DET_TILE_CONF)
    for cls, conf, (x1, y1, x2, y2) in raw:
        assert cls in app_module.TILE_CLASSES                  # tiling restricted to glass (polymer FP fix)
        assert 0.0 <= conf <= 1.0
        assert x2 > x1 and y2 > y1
        assert -1 <= x1 and x2 <= W + 1 and -1 <= y1 and y2 <= H + 1   # mapped back into the canvas


def test_judge_returns_a_verdict_dict(judges, img):
    v = judges.judge("glass insulator", img("defect_vchain"))
    assert isinstance(v, dict)
    assert ("probs" in v) or ("defect" in v) or ("status" in v)


def test_analyze_returns_image_rows_and_summary(app_module, img):
    ann, rows, summary = app_module.analyze(img("tower_defect"), app_module.CONF_DEFAULT)
    assert ann is not None
    assert isinstance(rows, list) and rows
    assert isinstance(summary, str) and summary
    # every row is (component_label, status_text, det_conf%)
    for r in rows:
        assert len(r) == 3


def test_analyze_none_image_is_handled(app_module):
    ann, rows, summary = app_module.analyze(None)
    assert ann is None and rows == [] and "Upload" in summary
