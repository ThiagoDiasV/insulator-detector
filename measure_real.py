"""Production MEASUREMENT harness — Step 1 of the plan to adapt to the real domain.

Runs the EXACT production pipeline (same detector, same _judge_component, same
GUI 2560 downscale) over the real photos and PERSISTS, per component, the scores the
GUI discards today:
  - p_defect  : probability of the classifier's defect class(es) (1 - p_good)
  - anomaly_score : raw score from the anomaly route (today WITHOUT a threshold -> never alarms)

Does NOT change the product: read-only, zero weight updates. Outputs:
  - runs/predictions.csv         (one row per detected component, with scores)
  - runs/annotated/NN_*.jpg  (annotated photo, for the engineer to review in Step 2)

Usage:
  $env:GUI_DEVICE="cuda:0"
  $env:DETECTOR_WEIGHTS="...\\yolo11n_imgsz640\\weights\\best.pt"
  .venv\\Scripts\\python.exe measure_real.py
"""
from __future__ import annotations

import csv
import os
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import src.gui.app as app  # noqa: E402  (import after sys.path)

REAL_DIR = Path(os.environ.get("REAL_DIR", str(ROOT / "Real Data")))
_TAG = os.environ.get("OUT_TAG", "")                  # suffix to avoid overwriting (e.g.: "_heldout")
_ONLY = {t for t in os.environ.get("ONLY_TOWERS", "").split(",") if t}  # process only these towers
RUNS = ROOT / "runs"
OUT_CSV = RUNS / f"predictions{_TAG}.csv"
OUT_DIR = RUNS / f"annotated{_TAG}"
COLS = ["file", "folder", "component", "det_conf", "route", "label",
        "confidence", "p_defect", "anomaly_score", "alarm_today", "bbox", "annotated"]


def p_defect(verdict: dict):
    """Probability of ANY defect = 1 - p(good). Exact when the probability vector is present;
    exact-binary/approximate-multiclass fallback when only the argmax confidence is available."""
    probs = verdict.get("probs")
    if isinstance(probs, dict) and probs:
        return round(1.0 - float(probs.get("good", 0.0)), 4)
    c = verdict.get("confidence")
    if c is None:
        return None
    return round(float(c) if verdict.get("defect") else 1.0 - float(c), 4)


def judge_photo(pil: Image.Image) -> list[dict]:
    """Replicates the GUI's analyze() loop, returning the raw dets (with scores)."""
    if max(pil.size) > 2560:  # same downscale as the GUI (single photo == batch)
        pil = pil.copy()
        pil.thumbnail((2560, 2560))
    W, H = pil.size
    raw = app.DET.detect(pil, app.CONF_DEFAULT)  # multi-scale (consistent with the GUI)
    merged = app._merge_same_class(raw)
    dets = []
    # no "whole image" fallback (it generated false alarms on landscapes); photo with no detection -> no dets
    for cls, conf_, xy in merged:
        v = app._judge_component(cls, xy, pil, W, H)
        dets.append({"component": cls, "det_conf": round(conf_, 3),
                     "bbox": [round(t, 1) for t in xy], **v})
    return pil, dets


def main() -> None:
    if app.DET is None:
        sys.exit("Detector missing — check DETECTOR_WEIGHTS.")
    shutil.rmtree(OUT_DIR, ignore_errors=True)  # start clean (avoids mixing batches)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in REAL_DIR.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if _ONLY:
        photos = [p for p in photos if p.parent.name in _ONLY]
    print(f"detector : {app._WEIGHTS}")
    print(f"device   : {app.DEVICE} | {len(photos)} photos")

    rows: list[dict] = []
    for i, ph in enumerate(photos, 1):
        anot = f"{i:02d}_{ph.stem}.jpg"
        pil, dets = judge_photo(Image.open(ph).convert("RGB"))
        nd = 0
        for det in dets:
            problem = app.user_status(det)[2]
            nd += int(bool(problem))
            rows.append({
                "file": ph.name, "folder": ph.parent.name, "component": det["component"],
                "det_conf": det.get("det_conf"), "route": det.get("judge", ""),
                "label": det.get("label", ""), "confidence": det.get("confidence"),
                "p_defect": p_defect(det), "anomaly_score": det.get("anomaly_score"),
                "alarm_today": int(bool(problem)), "bbox": det["bbox"], "annotated": anot,
            })
        app.draw(pil, dets).save(OUT_DIR / anot, quality=88)
        print(f"[{i:02d}/{len(photos)}] {ph.name}: {len(dets)} comp, {nd} alarm(s) today")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    # ---- diagnostic summary ----
    by_route: dict[str, int] = {}
    for r in rows:
        by_route[r["route"]] = by_route.get(r["route"], 0) + 1
    fotos_alarm = len({r["file"] for r in rows if r["alarm_today"]})
    ano = [r for r in rows if r["route"] == "anomaly" and r["anomaly_score"] is not None]
    print("\n==== SUMMARY ====")
    print(f"photos={len(photos)}  components={len(rows)}")
    print(f"by route: {by_route}")
    print(f"components that ALARM today: {sum(r['alarm_today'] for r in rows)}  | photos with alarm: {fotos_alarm}/{len(photos)}")
    if ano:
        ss = sorted(r["anomaly_score"] for r in ano)
        print(f"ANOMALY route (today NEVER alarms): {len(ano)} blind components; "
              f"anomaly_score min/median/max = {ss[0]:.3f}/{ss[len(ss)//2]:.3f}/{ss[-1]:.3f}")
    print(f"\nCSV      : {OUT_CSV}")
    print(f"annotated : {OUT_DIR}")


if __name__ == "__main__":
    main()
