"""The dedicated rust detector overlays orange 'rust' findings on top of the (untouched) insulator
pipeline. These unit tests pin the pure status/label logic — no model needed."""


def test_user_status_rust_is_orange_and_a_problem(app_module):
    app = app_module
    color, text, problem = app.user_status({"judge": "rust", "det_conf": 0.83})
    assert color == app.COLOR_RUST
    assert problem is True
    assert "RUST" in text and "83%" in text


def test_row_status_rust_uses_the_orange_marker(app_module):
    app = app_module
    assert app._row_status({"judge": "rust", "det_conf": 0.5}).startswith("🟠")


def test_row_status_insulator_defect_stays_red(app_module):
    """Regression guard: a classifier defect must still render with the red marker, not the rust one."""
    app = app_module
    det = {"judge": "classifier", "probs": {"good": 0.1, "missing-cap": 0.9}, "label": "missing-cap"}
    assert app._row_status(det).startswith("🔴")


def test_set_rust_conf_updates_the_global(app_module):
    app = app_module
    old = app.RUST_DET_CONF
    try:
        msg = app.set_rust_conf(0.4)
        assert app.RUST_DET_CONF == 0.4
        assert "0.40" in msg
    finally:
        app.set_rust_conf(old)
