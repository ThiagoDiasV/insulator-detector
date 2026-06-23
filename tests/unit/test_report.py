"""Scoreboard rendering + metrics loading (src/report.py).

The report is the user-facing "confidence" surface: it must show every defect row, the right
metric numbers, and degrade gracefully when a model is missing or a field is None — a crash here
would blank the whole scoreboard. These tests pin the Markdown structure and the exact values
that flow from a metrics.json dict through load_* into render_md, all hand-derived (no mocks).
"""
from __future__ import annotations

import json

import src.report as report


# --------------------------------------------------------------------- helpers
def _clf_row(component="glass-insulator", macro_f1=0.938, defects=None):
    """A single classifier row shaped exactly like load_classifiers() returns."""
    if defects is None:
        defects = [{
            "defect": "missing-cap",
            "recall": 0.907,
            "precision": 0.925,
            "ap": 0.973,
            "recall_at_p90": 0.907,
        }]
    return {
        "component": component,
        "model": "efficientnet_b0",
        "macro_f1": macro_f1,
        "split_mode": "clean",
        "val": {"good": 111, "missing-cap": 54},
        "defects": defects,
    }


def _ano_row(component="glass-insulator", defects=("missingcap",),
             auroc=0.741, f1=0.398):
    """A single anomaly row shaped exactly like load_anomaly() returns."""
    return {
        "component": component,
        "model": "padim",
        "defects": list(defects) if defects is not None else None,
        "image_auroc": auroc,
        "image_f1": f1,
    }


# ----------------------------------------------------------- render_md: tables
def test_render_md_supervised_header_present_even_with_empty_clf():
    """The supervised table header is always emitted, regardless of data."""
    md = report.render_md([], [])
    assert "| Component | Defect | macroF1 | Recall | Precision | AP | Recall@P≥0.9 |" in md
    assert "|---|---|---:|---:|---:|---:|---:|" in md


def test_render_md_emits_component_and_defect_metric_row():
    """A classifier row renders component, defect name, and each metric in the data row."""
    md = report.render_md([_clf_row()], [])
    line = "| glass-insulator | missing-cap | 0.938 | 0.907 | 0.925 | 0.973 | 0.907 |"
    assert line in md


def test_render_md_one_data_row_per_defect():
    """Two defects under one component produce two separate table data rows."""
    row = _clf_row(defects=[
        {"defect": "missing-cap", "recall": 0.9, "precision": 0.8, "ap": 0.7, "recall_at_p90": 0.6},
        {"defect": "broken", "recall": 0.5, "precision": 0.4, "ap": 0.3, "recall_at_p90": 0.2},
    ])
    md = report.render_md([row], [])
    assert "| glass-insulator | missing-cap |" in md
    assert "| glass-insulator | broken |" in md
    # exactly two data rows referencing this component (header has no value column for it)
    data_rows = [ln for ln in md.splitlines() if ln.startswith("| glass-insulator |")]
    assert len(data_rows) == 2


def test_render_md_empty_clf_has_no_data_rows_but_keeps_header():
    """Empty classifier list yields the header but zero data rows (no crash, no fake row)."""
    md = report.render_md([], [])
    # the only pipe-leading lines are the header + separator; no component data row
    assert "glass-insulator" not in md
    assert "## Supervised route (classifiers)" in md


# ----------------------------------------------------------- render_md: anomaly
def test_render_md_anomaly_placeholder_when_empty():
    """No anomaly models -> explicit placeholder, NOT an empty table."""
    md = report.render_md([_clf_row()], [])
    assert "_(no anomaly model trained yet)_" in md
    assert "| Component | Algorithm | Defect(s) | AUROC | F1 |" not in md


def test_render_md_anomaly_table_row_renders_values_and_basename():
    """An anomaly row renders the model, AUROC/F1, and the defect dir basename only."""
    md = report.render_md([], [_ano_row(defects=["data/abnormal/missingcap"])])
    # path is reduced to its last segment by d.split('/')[-1]
    line = "| glass-insulator | padim | missingcap | 0.741 | 0.398 |"
    assert line in md
    assert "_(no anomaly model trained yet)_" not in md


def test_render_md_anomaly_joins_multiple_defect_basenames():
    """Multiple abnormal dirs are joined with ', ' using only their basenames."""
    md = report.render_md([], [_ano_row(defects=["x/rust", "y/crack"])])
    assert "| glass-insulator | padim | rust, crack | 0.741 | 0.398 |" in md


def test_render_md_anomaly_none_defects_does_not_crash():
    """defects=None must render an empty defect cell, not raise (the `or []` guard)."""
    md = report.render_md([], [_ano_row(defects=None)])
    assert "| glass-insulator | padim |  | 0.741 | 0.398 |" in md


# ------------------------------------------------------- render_md: None values
def test_render_md_none_ap_renders_literal_none_without_crashing():
    """A None AP (small/degenerate class) renders as the literal 'None' cell, no exception."""
    row = _clf_row(defects=[
        {"defect": "missing-cap", "recall": 0.9, "precision": 0.8, "ap": None, "recall_at_p90": 0.6},
    ])
    md = report.render_md([row], [])
    assert "| glass-insulator | missing-cap | 0.938 | 0.9 | 0.8 | None | 0.6 |" in md


def test_render_md_all_empty_inputs_still_returns_well_formed_doc():
    """Both lists empty: title, both section headers, and confidence notes are all present."""
    md = report.render_md([], [])
    assert md.startswith("# Model scoreboard")
    assert "## Supervised route (classifiers)" in md
    assert "## Unsupervised route (anomaly)" in md
    assert "## Confidence notes" in md
    # notes bullets are static text and must survive empty data
    assert "defect recall" in md


# ----------------------------------------------- load_classifiers (real tmp file)
def _write_metrics(dir_path, payload):
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_load_classifiers_parses_skips_good_and_rounds(tmp_path, monkeypatch):
    """load_classifiers drops the 'good' class, rounds to 3 dp, and reads the p90 operating point."""
    runs = tmp_path / "runs"
    payload = {
        "component": "glass-insulator",
        "model": "efficientnet_b0",
        "best_macro_f1": 0.93776,          # -> 0.938
        "split_mode": "clean",
        "split": {"val": {"good": 10, "missing-cap": 5}},
        "per_class": {
            "good": {"precision": 0.9, "recall": 0.9, "ap": 0.99},
            "missing-cap": {"precision": 0.92453, "recall": 0.90740, "ap": 0.97327},
        },
        "defect_operating_points": {
            "missing-cap": {"recall_at_precision_0.9": 0.90740},
        },
    }
    _write_metrics(runs / "classifier" / "glass-insulator_efficientnet_b0", payload)
    monkeypatch.setattr(report, "RUNS_DIR", runs)

    rows = report.load_classifiers()
    assert len(rows) == 1
    r = rows[0]
    assert r["component"] == "glass-insulator"
    assert r["macro_f1"] == 0.938                 # round(0.93776, 3)
    # 'good' is excluded -> exactly one defect entry
    assert [d["defect"] for d in r["defects"]] == ["missing-cap"]
    d = r["defects"][0]
    assert d["precision"] == 0.925                # round(0.92453, 3)
    assert d["recall"] == 0.907                   # round(0.90740, 3)
    assert d["ap"] == 0.973                       # round(0.97327, 3)
    assert d["recall_at_p90"] == 0.907            # round(0.90740, 3)


def test_load_classifiers_missing_operating_point_defaults_p90_to_zero(tmp_path, monkeypatch):
    """When a defect has no operating-point entry, recall_at_p90 falls back to 0.0 (not KeyError)."""
    runs = tmp_path / "runs"
    payload = {
        "component": "vari-grip",
        "model": "efficientnet_b0",
        "best_macro_f1": 0.5,
        "split": {"val": {"good": 1, "bird-nest": 1}},
        "per_class": {
            "good": {"precision": 0.5, "recall": 0.5, "ap": 0.5},
            "bird-nest": {"precision": 0.5, "recall": 0.5, "ap": 0.5},
        },
        # no defect_operating_points key at all
    }
    _write_metrics(runs / "classifier" / "vari-grip_efficientnet_b0", payload)
    monkeypatch.setattr(report, "RUNS_DIR", runs)

    rows = report.load_classifiers()
    assert rows[0]["defects"][0]["recall_at_p90"] == 0.0


def test_load_classifiers_keeps_none_ap(tmp_path, monkeypatch):
    """A None ap in metrics.json is preserved as None (not rounded / not crashed)."""
    runs = tmp_path / "runs"
    payload = {
        "component": "yoke-suspension",
        "model": "efficientnet_b0",
        "best_macro_f1": 0.6,
        "split": {"val": {"good": 1, "rust": 1}},
        "per_class": {
            "good": {"precision": 0.5, "recall": 0.5, "ap": 0.5},
            "rust": {"precision": 0.5, "recall": 0.5, "ap": None},
        },
        "defect_operating_points": {},
    }
    _write_metrics(runs / "classifier" / "yoke-suspension_efficientnet_b0", payload)
    monkeypatch.setattr(report, "RUNS_DIR", runs)

    rows = report.load_classifiers()
    assert rows[0]["defects"][0]["ap"] is None


def test_load_classifiers_empty_when_no_files(tmp_path, monkeypatch):
    """No metrics.json under runs/classifier -> empty list, not an error."""
    monkeypatch.setattr(report, "RUNS_DIR", tmp_path / "runs")
    assert report.load_classifiers() == []


# ------------------------------------------------- load_anomaly (real tmp file)
def test_load_anomaly_parses_and_rounds(tmp_path, monkeypatch):
    """load_anomaly reads component/model/dirs and rounds AUROC & F1 to 3 dp."""
    runs = tmp_path / "runs"
    payload = {
        "component": "glass-insulator",
        "model": "padim",
        "abnormal_dirs": ["missingcap"],
        "metrics": {"image_AUROC": 0.74121, "image_F1Score": 0.39846},
    }
    _write_metrics(runs / "anomaly" / "glass-insulator_padim", payload)
    monkeypatch.setattr(report, "RUNS_DIR", runs)

    rows = report.load_anomaly()
    assert len(rows) == 1
    r = rows[0]
    assert r["component"] == "glass-insulator"
    assert r["model"] == "padim"
    assert r["defects"] == ["missingcap"]
    assert r["image_auroc"] == 0.741              # round(0.74121, 3)
    assert r["image_f1"] == 0.398                 # round(0.39846, 3)


def test_load_anomaly_skips_underscore_smoke_dir(tmp_path, monkeypatch):
    """Directories whose name starts with '_' (e.g. _smoke) are ignored."""
    runs = tmp_path / "runs"
    real = {
        "component": "glass-insulator", "model": "padim",
        "abnormal_dirs": ["missingcap"],
        "metrics": {"image_AUROC": 0.7, "image_F1Score": 0.4},
    }
    smoke = {
        "component": "smoke", "model": "padim",
        "abnormal_dirs": ["x"],
        "metrics": {"image_AUROC": 0.1, "image_F1Score": 0.1},
    }
    _write_metrics(runs / "anomaly" / "glass-insulator_padim", real)
    _write_metrics(runs / "anomaly" / "_smoke", smoke)
    monkeypatch.setattr(report, "RUNS_DIR", runs)

    rows = report.load_anomaly()
    assert [r["component"] for r in rows] == ["glass-insulator"]


def test_load_anomaly_missing_metrics_defaults_to_zero(tmp_path, monkeypatch):
    """Absent metrics block -> AUROC/F1 default to 0.0 instead of raising."""
    runs = tmp_path / "runs"
    payload = {
        "component": "polymer-insulator", "model": "padim",
        "abnormal_dirs": ["rust"],
        # no "metrics" key
    }
    _write_metrics(runs / "anomaly" / "polymer-insulator_padim", payload)
    monkeypatch.setattr(report, "RUNS_DIR", runs)

    rows = report.load_anomaly()
    assert rows[0]["image_auroc"] == 0.0
    assert rows[0]["image_f1"] == 0.0


def test_load_anomaly_empty_when_no_files(tmp_path, monkeypatch):
    """No metrics.json under runs/anomaly -> empty list."""
    monkeypatch.setattr(report, "RUNS_DIR", tmp_path / "runs")
    assert report.load_anomaly() == []


# ------------------------------------------- end-to-end: load -> render round trip
def test_load_then_render_produces_expected_rows(tmp_path, monkeypatch):
    """Loading real tmp metrics and rendering yields both the classifier and anomaly rows."""
    runs = tmp_path / "runs"
    clf_payload = {
        "component": "glass-insulator", "model": "efficientnet_b0",
        "best_macro_f1": 0.938, "split_mode": "clean",
        "split": {"val": {"good": 10, "missing-cap": 5}},
        "per_class": {
            "good": {"precision": 0.9, "recall": 0.9, "ap": 0.99},
            "missing-cap": {"precision": 0.925, "recall": 0.907, "ap": 0.973},
        },
        "defect_operating_points": {"missing-cap": {"recall_at_precision_0.9": 0.907}},
    }
    ano_payload = {
        "component": "glass-insulator", "model": "padim",
        "abnormal_dirs": ["missingcap"],
        "metrics": {"image_AUROC": 0.741, "image_F1Score": 0.398},
    }
    _write_metrics(runs / "classifier" / "glass-insulator_efficientnet_b0", clf_payload)
    _write_metrics(runs / "anomaly" / "glass-insulator_padim", ano_payload)
    monkeypatch.setattr(report, "RUNS_DIR", runs)

    md = report.render_md(report.load_classifiers(), report.load_anomaly())
    assert "| glass-insulator | missing-cap | 0.938 | 0.907 | 0.925 | 0.973 | 0.907 |" in md
    assert "| glass-insulator | padim | missingcap | 0.741 | 0.398 |" in md
