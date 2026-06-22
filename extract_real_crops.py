"""Extrai recortes REAIS de isolador de vidro das fotos de TORRE, rotulados pela revisão.

  - fotos OK      -> recorte inteiro + tiles = 'good'   (inclui os V-strings que o modelo errou -> conserta os FP)
  - fotos defeito -> só o(s) recorte(s) que o modelo marcou 'missing-cap' = 'missing-cap'
                     (não inventa positivo nos FN, onde o modelo não detectou o defeito)
  - torres do conjunto de TESTE (held-out) -> IGNORADAS (nunca treinam)
  - sem detecção / indecidível -> ignorado

Chaveia por (torre, arquivo) — nomes repetem entre torres. Bbox vem de preds_producao.csv.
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
DEFECT, OK = "🔴 Tem defeito", "✅ Está OK"
HELDOUT = {t for t in os.environ.get("HELDOUT", "T21,T5,T16,T24,T30,T35").split(",") if t}
_BASE_PAD, _ZOOM_PAD, _FRAC_TINY, _TILE_MIN = 0.2, 0.05, 0.04, 450


def _pad_box(xy, W, H, m):
    x1, y1, x2, y2 = xy
    bw, bh = x2 - x1, y2 - y1
    return [max(0, x1 - m * bw), max(0, y1 - m * bh), min(W, x2 + m * bw), min(H, y2 + m * bh)]


def _tiles(crop, fracs=((0.5, 0.25), (0.34, 0.17))):  # idêntico ao app.py (consistência treino/inferência)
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


labels = {(r["pasta"], r["arquivo"]): r["veredito_real"] for r in read(RUNS / "labels_producao.csv")}
glass = defaultdict(list)
for r in read(RUNS / "preds_producao.csv"):
    if r["componente"].startswith("glass insulator") and "imagem inteira" not in r["componente"]:
        glass[(r["pasta"], r["arquivo"])].append(r)
orig = {(p.parent.name, p.name): p for p in REAL.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "good").mkdir(parents=True)
(OUT / "missing-cap").mkdir(parents=True)

n = Counter()
used = Counter()
for key, rows in glass.items():
    pasta, arquivo = key
    ver = labels.get(key)
    if ver not in (DEFECT, OK) or key not in orig:
        continue
    if pasta in HELDOUT:                       # torre de TESTE -> não entra no treino
        used["heldout_skip"] += 1
        continue
    img = Image.open(orig[key]).convert("RGB")
    if max(img.size) > 2560:
        img.thumbnail((2560, 2560))
    W, H = img.size
    stem = f"{pasta}_{arquivo.rsplit('.', 1)[0]}"
    if ver == OK:                              # todos os recortes = good (inclui V-strings que o modelo errou)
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
    else:                                      # defeito -> só o que o MODELO marcou missing-cap (não inventa nos FN)
        mc = [r for r in rows if r.get("label") == "missing-cap"]
        if not mc:
            used["defeito_FN_sem_recorte"] += 1
            continue
        best = max(mc, key=lambda r: float(r["p_defeito"] or 0))
        xy = ast.literal_eval(best["bbox"])
        pad, _ = _pad_for(xy, W, H)
        crop = img.crop(tuple(_pad_box(xy, W, H, pad)))
        if min(crop.size) >= 32:
            crop.save(OUT / "missing-cap" / f"{stem}__mc.jpg", quality=90)
            n["missing-cap"] += 1
        used["defeito"] += 1

print(f"HELDOUT (teste, fora do treino): {sorted(HELDOUT)}")
print(f"recortes reais de TREINO: good={n['good']}  missing-cap={n['missing-cap']}")
print(f"fotos usadas: OK={used['OK']}  defeito={used['defeito']}  "
      f"(FN sem recorte={used['defeito_FN_sem_recorte']}, held-out puladas={used['heldout_skip']})")
print(f"-> {OUT}")
