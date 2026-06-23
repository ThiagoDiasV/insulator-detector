"""Review-tab persistence. The save path is deliberately loss-proof (read disk, update one row,
atomic rewrite) so an engineer can lose power mid-review without losing work — that contract is
what these tests pin."""
from pathlib import Path

from src.gui import review

FX = Path(__file__).resolve().parents[1] / "fixtures"


def test_tower_key_sorts_towers_numerically_then_others():
    assert review._tower_key("T5") == (0, 5)
    assert review._tower_key("T16") == (0, 16)
    assert review._tower_key("Real Data")[0] == 1        # non-tower sorts after all towers


def test_pf_safe_float():
    assert review._pf("1.5") == 1.5
    assert review._pf("") is None
    assert review._pf(None) is None
    assert review._pf("abc") is None


def test_save_then_load_label_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "LABELS", tmp_path / "labels.csv")
    review.save_label("T1", "DJI_1.JPG", True, "🔴 Has defect", ["missing cap", "rust"], "note here")
    row = review.load_labels()[("T1", "DJI_1.JPG")]
    assert row["verdict"] == "🔴 Has defect"
    assert row["model_alarmed"] == "1"
    assert row["defects"] == "missing cap, rust"
    assert row["note"] == "note here"


def test_save_label_updates_one_row_and_preserves_the_rest(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "LABELS", tmp_path / "labels.csv")
    review.save_label("T1", "A.JPG", False, "✅ OK", [], "")
    review.save_label("T1", "B.JPG", True, "🔴 Has defect", ["rust"], "")
    review.save_label("T1", "A.JPG", True, "🔴 Has defect", ["missing cap"], "changed")  # update A only
    labels = review.load_labels()
    assert len(labels) == 2
    assert labels[("T1", "A.JPG")]["verdict"] == "🔴 Has defect"
    assert labels[("T1", "B.JPG")]["defects"] == "rust"       # untouched


def test_write_is_atomic_no_tmp_left_behind(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "LABELS", tmp_path / "labels.csv")
    review.save_label("T1", "A.JPG", False, "✅ OK", [], "")
    assert (tmp_path / "labels.csv").exists()
    assert not (tmp_path / "labels.csv.tmp").exists()


def test_load_labels_missing_file_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "LABELS", tmp_path / "nope.csv")
    assert review.load_labels() == {}


def test_load_photos_groups_by_photo_and_flags_alarm(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "PREDS", FX / "predictions_sample.csv")
    monkeypatch.setattr(review, "ANNOT", tmp_path)            # no annotated jpgs -> annotated is None
    photos = review.load_photos()
    by = {(p["folder"], p["file"]): p for p in photos}
    assert len(photos) == 3                                   # 3 distinct (folder, file)
    assert by[("T28", "DJI_0579.JPG")]["alarmed"] is True     # has an alarm_today=1 row
    assert by[("T28", "DJI_0600.JPG")]["alarmed"] is False
    assert by[("T28", "DJI_0579.JPG")]["annotated"] is None


def test_model_summary_distinguishes_alarmed_from_quiet(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "PREDS", FX / "predictions_sample.csv")
    monkeypatch.setattr(review, "ANNOT", tmp_path)
    photos = {p["file"]: p for p in review.load_photos()}
    assert "ALARMED" in review.model_summary(photos["DJI_0579.JPG"])
    assert "no alarm" in review.model_summary(photos["DJI_0600.JPG"])


def test_build_review_tab_constructs_the_full_tab(monkeypatch, tmp_path):
    """The review tab builds from a predictions CSV (init render + component wiring). On CI runs/ is
    absent so the app's real predictions.csv is gone; the fixture stands in, keeping this covered."""
    import gradio as gr

    monkeypatch.setattr(review, "PREDS", FX / "predictions_sample.csv")
    monkeypatch.setattr(review, "ANNOT", tmp_path)
    monkeypatch.setattr(review, "LABELS", tmp_path / "labels.csv")
    with gr.Blocks():
        review.build_review_tab(gr)                  # builds the tab (no early-return) without raising
    assert (tmp_path / "labels.csv").exists()        # first load seeds an empty labels.csv


def test_build_review_tab_warns_when_no_predictions(monkeypatch, tmp_path):
    """No predictions.csv -> the tab shows the guidance message instead of crashing (the CI/runs-absent
    path)."""
    import gradio as gr

    monkeypatch.setattr(review, "PREDS", tmp_path / "missing.csv")
    with gr.Blocks():
        review.build_review_tab(gr)                  # early-return branch, must not raise
