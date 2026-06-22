"""Extracts REAL glass-insulator crops from TOWER photos, labeled by the review.

  - OK photos      -> whole crop + tiles = 'good'   (includes the V-strings the model got wrong -> fixes the FPs)
  - defect photos  -> only the crop(s) the model marked 'missing-cap' = 'missing-cap'
                     (does not invent positives on the FNs, where the model did not detect the defect)
  - towers from the TEST set (held-out) -> IGNORED (never trained on)
  - no detection / undecidable -> ignored

Keyed by (tower, file) — names repeat across towers. Bbox comes from predictions.csv.
"""
from __future__ import annotations

import ast
import csv
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
REAL = Path(os.environ.get("REAL_DIR", str(ROOT / "Real Data")))
OUT = RUNS / "real_crops" / "glass-insulator"
DEFECT, OK = "🔴 Has defect", "✅ OK"
HELDOUT = {t for t in os.environ.get("HELDOUT", "T21,T5,T16,T24,T30,T35").split(",") if t}
_BASE_PAD, _ZOOM_PAD, _FRAC_TINY, _TILE_MIN = 0.2, 0.05, 0.04, 450


def _pad_box(xy, W, H, m):
    x1, y1, x2, y2 = xy
    bw, bh = x2 - x1, y2 - y1
    return [max(0, x1 - m * bw), max(0, y1 - m * bh), min(W, x2 + m * bw), min(H, y2 + m * bh)]


def _tiles(crop, fracs=((0.5, 0.25), (0.34, 0.17))):  # identical to app.py (train/inference consistency)
    w, h = crop.size
    out = []
    for frac, sfrac in fracs:
        tw, th = max(1, int(w * frac)), max(1, int(h * frac))
        sx, sy = max(1, int(w * sfrac)), max(1, int(h * sfrac))
        y = 0
        while True:
            x = 0
            while True:
                out.append(crop.crop((x, y, min(x + tw, w), min(y + th, h))))
                if x + tw >= w:
                    break
                x += sx
            if y + th >= h:
                break
            y += sy
    return out


def _pad_for(xy, W, H):
    bw, bh = xy[2] - xy[0], xy[3] - xy[1]
    if min(bw, bh) >= _TILE_MIN:
        return _ZOOM_PAD, True
    return (_BASE_PAD if (bw * bh) / float(W * H) >= _FRAC_TINY else _ZOOM_PAD), False


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


labels = {(r["folder"], r["file"]): r["verdict"] for r in read(RUNS / "labels.csv")}
glass = defaultdict(list)
for r in read(RUNS / "predictions.csv"):
    if r["component"].startswith("glass insulator") and "whole image" not in r["component"]:
        glass[(r["folder"], r["file"])].append(r)
orig = {(p.parent.name, p.name): p for p in REAL.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "good").mkdir(parents=True)
(OUT / "missing-cap").mkdir(parents=True)

n = Counter()
used = Counter()
for key, rows in glass.items():
    folder, file = key
    ver = labels.get(key)
    if ver not in (DEFECT, OK) or key not in orig:
        continue
    if folder in HELDOUT:                       # TEST tower -> does not enter training
        used["heldout_skip"] += 1
        continue
    img = Image.open(orig[key]).convert("RGB")
    if max(img.size) > 2560:
        img.thumbnail((2560, 2560))
    W, H = img.size
    stem = f"{folder}_{file.rsplit('.', 1)[0]}"
    if ver == OK:                              # all crops = good (includes V-strings the model got wrong)
        for j, r in enumerate(rows):
            xy = ast.literal_eval(r["bbox"])
            pad, large = _pad_for(xy, W, H)
            crop = img.crop(tuple(_pad_box(xy, W, H, pad)))
            pieces = [crop] + (_tiles(crop) if large else [])
            for k, c in enumerate(pieces):
                if min(c.size) < 32:
                    continue
                c.save(OUT / "good" / f"{stem}__{j}_{k}.jpg", quality=90)
                n["good"] += 1
        used["OK"] += 1
    else:                                      # defect -> only what the MODEL marked missing-cap (does not invent on FNs)
        mc = [r for r in rows if r.get("label") == "missing-cap"]
        if not mc:
            used["defect_FN_no_crop"] += 1
            continue
        best = max(mc, key=lambda r: float(r["p_defect"] or 0))
        xy = ast.literal_eval(best["bbox"])
        pad, _ = _pad_for(xy, W, H)
        crop = img.crop(tuple(_pad_box(xy, W, H, pad)))
        if min(crop.size) >= 32:
            crop.save(OUT / "missing-cap" / f"{stem}__mc.jpg", quality=90)
            n["missing-cap"] += 1
        used["defect"] += 1

print(f"HELDOUT (test, outside training): {sorted(HELDOUT)}")
print(f"real TRAINING crops: good={n['good']}  missing-cap={n['missing-cap']}")
print(f"photos used: OK={used['OK']}  defect={used['defect']}  "
      f"(FN without crop={used['defect_FN_no_crop']}, held-out skipped={used['heldout_skip']})")
print(f"-> {OUT}")
