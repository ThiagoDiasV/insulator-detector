"""Collect every CONFIRMED-DEFECT photo into one folder, with a manifest.

Sources of truth (the engineer's records):
  - runs/labels.csv  : the per-tower Review verdicts; a defect = verdict contains "Has defect".
  - runs/feedback.csv: defects the model MISSED, reported in the GUI (engineer_says == "defect").

Each defect photo is copied to DEFECTS_DIR as "<tower>_<file>" (the tower prefix avoids collisions —
e.g. T7/DJI_0323 and T21/DJI_0323 are different photos). A manifest.csv documents tower, file,
source (review/feedback), defect note and the original path. Paths come from env (see below).

  REAL_DIR    source photos      (default D:\\Insplad\\Real Data)
  DEFECTS_DIR output folder      (default D:\\Insplad\\Defeitos)
Run again any time — it rebuilds the folder from the current CSVs.
"""
import csv
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
REAL = Path(os.environ.get("REAL_DIR", r"D:\Insplad\Real Data"))
OUT = Path(os.environ.get("DEFECTS_DIR", r"D:\Insplad\Defeitos"))


def _read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _find(folder, file):
    """Resolve a photo path: REAL/<folder>/<file>, else REAL/<file>, else search REAL."""
    for cand in ([REAL / folder / file] if folder else []) + [REAL / file]:
        if cand.exists():
            return cand
    hits = list(REAL.rglob(file))
    return hits[0] if hits else None


def collect():
    defects = []  # (tower, file, source, defect, note)
    for r in _read(RUNS / "labels.csv"):
        if "has defect" in (r.get("verdict") or "").lower():
            defects.append((r.get("folder", ""), r["file"], "review",
                            r.get("defects") or "", r.get("note") or ""))
    for r in _read(RUNS / "feedback.csv"):
        if (r.get("engineer_says") or "").strip().lower() == "defect":
            defects.append(("", r["file"], "feedback",
                            r.get("defect_types") or "", r.get("note") or ""))
    return defects


def main():
    defects = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, copied, missing = [], 0, []
    for tower, file, source, dtype, note in defects:
        src = _find(tower, file)
        dest_name = f"{tower}_{file}" if tower else file
        if src is None:
            missing.append(dest_name)
            continue
        shutil.copy2(src, OUT / dest_name)
        copied += 1
        manifest.append({"tower": tower or "(root)", "file": file, "source": source,
                         "defect_type": dtype, "note": note.replace("\n", " ").strip(),
                         "dest_filename": dest_name, "original_path": str(src)})
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["tower", "file", "source", "defect_type",
                                          "note", "dest_filename", "original_path"])
        w.writeheader(); w.writerows(manifest)

    print(f"defects listed : {len(defects)}")
    print(f"copied         : {copied} -> {OUT}")
    if missing:
        print(f"MISSING source : {len(missing)} -> {missing}")
    by_tower = {}
    for m in manifest:
        by_tower.setdefault(m["tower"], []).append(m["file"])
    for t in sorted(by_tower):
        print(f"  {t}: {len(by_tower[t])}  ({', '.join(sorted(by_tower[t]))})")


if __name__ == "__main__":
    main()
