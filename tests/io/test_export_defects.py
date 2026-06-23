"""export_defects collects every CONFIRMED-defect photo into one folder. Two different towers can
share a DJI filename (T7/DJI_0323 vs T21/DJI_0323), so the tower-prefixed destination name must keep
them from overwriting each other — and only real defects (review 'has defect' + feedback 'defect')
get collected."""
import csv

import export_defects


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_collect_keeps_only_defects(monkeypatch, tmp_path):
    runs = tmp_path / "runs"
    monkeypatch.setattr(export_defects, "RUNS", runs)
    _write_csv(runs / "labels.csv",
               ["file", "folder", "model_alarmed", "verdict", "defects", "note"],
               [["a.jpg", "T1", "1", "🔴 Has defect", "rust", ""],
                ["b.jpg", "T1", "0", "✅ OK", "", ""],            # excluded
                ["c.jpg", "T1", "0", "❓ Cannot assess", "", ""]])  # excluded
    _write_csv(runs / "feedback.csv",
               ["file", "model_said", "engineer_says", "defect_types", "note"],
               [["d.jpg", "OK (normal)", "defect", "missing disc", ""],
                ["e.jpg", "OK (normal)", "ok", "", ""]])          # excluded
    files = sorted(f for _, f, _, _, _ in export_defects.collect())
    assert files == ["a.jpg", "d.jpg"]


def test_main_copies_with_tower_prefix_resolving_filename_collision(monkeypatch, tmp_path):
    runs, real, out = tmp_path / "runs", tmp_path / "real", tmp_path / "out"
    monkeypatch.setattr(export_defects, "RUNS", runs)
    monkeypatch.setattr(export_defects, "REAL", real)
    monkeypatch.setattr(export_defects, "OUT", out)
    _write_csv(runs / "labels.csv",
               ["file", "folder", "model_alarmed", "verdict", "defects", "note"],
               [["DJI_0323.JPG", "T7", "1", "🔴 Has defect", "missing cap", "right V"],
                ["DJI_0323.JPG", "T21", "1", "🔴 Has defect", "", "mid"],
                ["DJI_0600.JPG", "T28", "0", "✅ OK", "", ""]])
    _write_csv(runs / "feedback.csv",
               ["file", "model_said", "engineer_says", "defect_types", "note"],
               [["DJI_0866.JPG", "OK (normal)", "defect", "missing disc", "bottom"]])
    for rel in ("T7/DJI_0323.JPG", "T21/DJI_0323.JPG", "DJI_0866.JPG"):
        p = real / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"img-bytes")
    export_defects.main()
    names = sorted(p.name for p in out.glob("*.JPG"))
    assert names == ["DJI_0866.JPG", "T21_DJI_0323.JPG", "T7_DJI_0323.JPG"]   # no overwrite
    manifest = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8-sig")))
    assert len(manifest) == 3
    assert {m["source"] for m in manifest} == {"review", "feedback"}
    # the two same-name photos kept distinct content paths
    assert {m["tower"] for m in manifest if m["file"] == "DJI_0323.JPG"} == {"T7", "T21"}
