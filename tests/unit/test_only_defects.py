"""The 'only defects' view hides OK/located components so the annotated image shows just the
problems (insulator defect + rust). Pure-logic tests — no model needed."""


def test_visible_dets_hides_ok_and_located(app_module):
    app = app_module
    defect = {"judge": "classifier", "probs": {"good": 0.1, "missing-cap": 0.9}, "label": "missing-cap"}
    ok = {"judge": "classifier", "probs": {"good": 0.95}, "label": "missing-cap"}
    rust = {"judge": "rust", "det_conf": 0.8}
    located = {"judge": "none"}
    dets = [defect, ok, rust, located]
    # only_defects on -> keep only the problems (defect + rust)
    assert app._visible_dets(dets, True) == [defect, rust]
    # only_defects off -> keep everything
    assert app._visible_dets(dets, False) == dets


def test_visible_dets_empty_when_all_ok(app_module):
    app = app_module
    ok = {"judge": "classifier", "probs": {"good": 0.99}, "label": "missing-cap"}
    located = {"judge": "anomaly"}
    assert app._visible_dets([ok, located], True) == []


def test_set_only_defects_toggles_global(app_module):
    app = app_module
    old = app.ONLY_DEFECTS
    try:
        msg = app.set_only_defects(False)
        assert app.ONLY_DEFECTS is False
        assert "off" in msg
        app.set_only_defects(True)
        assert app.ONLY_DEFECTS is True
    finally:
        app.set_only_defects(old)
