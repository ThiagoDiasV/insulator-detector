"""The engineer-feedback loop: a missed defect gets logged to feedback.csv (for retraining) and the
photo copied aside. This is the production safety net for the V-string / missing-disc cases the
model can't yet judge, so the row schema and the keep-the-image behavior are pinned."""
import csv

import src.gui.app as app


def _rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_save_feedback_logs_row_and_keeps_image(monkeypatch, tmp_path, fixtures_dir):
    monkeypatch.setattr(app, "FEEDBACK_CSV", tmp_path / "feedback.csv")
    monkeypatch.setattr(app, "FEEDBACK_DIR", tmp_path / "imgs")
    src = fixtures_dir / "defect_vchain.jpg"
    msg = app.save_feedback(str(src), ["missing disc", "rust"], "bottom disc\nmissing")
    assert "Saved" in msg
    rows = _rows(tmp_path / "feedback.csv")
    assert len(rows) == 1
    assert rows[0]["model_said"] == "OK (normal)"
    assert rows[0]["engineer_says"] == "defect"
    assert rows[0]["defect_types"] == "missing disc, rust"
    assert rows[0]["note"] == "bottom disc missing"          # newline collapsed to a space
    assert (tmp_path / "imgs" / "defect_vchain.jpg").exists()  # image kept for retraining


def test_save_feedback_requires_a_photo(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "FEEDBACK_CSV", tmp_path / "feedback.csv")
    monkeypatch.setattr(app, "FEEDBACK_DIR", tmp_path / "imgs")
    msg = app.save_feedback("", ["x"], "")
    assert "Add the photo" in msg
    assert not (tmp_path / "feedback.csv").exists()


def test_save_feedback_appends_and_counts(monkeypatch, tmp_path, fixtures_dir):
    monkeypatch.setattr(app, "FEEDBACK_CSV", tmp_path / "feedback.csv")
    monkeypatch.setattr(app, "FEEDBACK_DIR", tmp_path / "imgs")
    img = str(fixtures_dir / "healthy_chain.jpg")
    app.save_feedback(img, ["rust"], "a")
    msg2 = app.save_feedback(img, ["missing cap"], "b")
    assert "2 correction" in msg2                            # count reflects both rows
    assert len(_rows(tmp_path / "feedback.csv")) == 2


def test_set_alarm_updates_threshold(monkeypatch):
    monkeypatch.setattr(app, "ALARM_THRESHOLD", 0.15)
    msg = app.set_alarm(0.4)
    assert app.ALARM_THRESHOLD == 0.4
    assert "0.40" in msg
