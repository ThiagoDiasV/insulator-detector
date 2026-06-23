"""Batch path: process a folder, split defect vs healthy, write batch_report.csv + a zip of
annotated photos. This is the bulk-inspection workflow the engineer runs over a tower's photos."""
import csv
import shutil

import pytest

pytestmark = pytest.mark.slow


def test_analyze_batch_writes_report_and_zip(app_module, fixtures_dir, tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    folder.mkdir()
    shutil.copy(fixtures_dir / "tower_defect.jpg", folder / "defect.jpg")
    shutil.copy(fixtures_dir / "healthy_chain.jpg", folder / "healthy.jpg")

    monkeypatch.setattr(app_module, "DET_TILED", True)
    monkeypatch.setattr(app_module, "RUNS_DIR", tmp_path)          # report/zip/annotated land here

    last = None
    for out in app_module.analyze_batch([], folder=str(folder)):
        last = out
    head, defect_rows, gallery, report_path, zip_path = last

    assert report_path == str(tmp_path / "batch_report.csv")
    rows = list(csv.DictReader(open(report_path, encoding="utf-8-sig")))
    status = {r["file"]: r["status"] for r in rows}
    assert status["defect.jpg"] == "Defect"                       # the real defect must be flagged
    assert set(status) == {"defect.jpg", "healthy.jpg"}
    assert "1 with defect" in head or "with defect" in head
    # annotated photos zipped
    assert zip_path is not None and (tmp_path / "processed_images.zip").exists()
    assert (tmp_path / "last_batch_annotated").is_dir()


def test_analyze_batch_no_input_yields_prompt(app_module):
    outs = list(app_module.analyze_batch([], folder=""))
    assert outs and "folder" in outs[0][0].lower()
