"""Harness de MEDIÇÃO de produção — Passo 1 do plano de adaptação ao domínio real.

Roda o pipeline de produção EXATO (mesmo detector, mesmo _judge_component, mesmo
downscale 2560 da GUI) sobre as fotos reais e PERSISTE, por componente, os scores que
a GUI hoje descarta:
  - p_defeito  : probabilidade da(s) classe(s) de defeito do classificador (1 - p_good)
  - anomaly_score : score bruto da rota de anomalia (hoje SEM threshold -> nunca alarma)

NÃO altera o produto: só lê, zero atualização de pesos. Saídas:
  - runs/preds_producao.csv         (uma linha por componente detectado, com scores)
  - runs/medicao_producao/NN_*.jpg  (foto anotada, p/ o engenheiro revisar no Passo 2)

Uso:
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

import src.gui.app as app  # noqa: E402  (import após sys.path)

REAL_DIR = Path(os.environ.get("REAL_DIR", str(ROOT / "Real Data")))
_TAG = os.environ.get("OUT_TAG", "")                  # sufixo p/ não sobrescrever (ex: "_heldout")
_ONLY = {t for t in os.environ.get("ONLY_TOWERS", "").split(",") if t}  # processa só estas torres
RUNS = ROOT / "runs"
OUT_CSV = RUNS / f"preds_producao{_TAG}.csv"
OUT_DIR = RUNS / f"medicao_producao{_TAG}"
COLS = ["arquivo", "pasta", "componente", "det_conf", "rota", "label",
        "confidence", "p_defeito", "anomaly_score", "alarma_hoje", "bbox", "anotada"]


def p_defeito(verdict: dict):
    """Probabilidade de QUALQUER defeito = 1 - p(good). Exato quando há o vetor de probs;
    fallback binário-exato/multiclasse-aproximado quando só há a confiança do argmax."""
    probs = verdict.get("probs")
    if isinstance(probs, dict) and probs:
        return round(1.0 - float(probs.get("good", 0.0)), 4)
    c = verdict.get("confidence")
    if c is None:
        return None
    return round(float(c) if verdict.get("defect") else 1.0 - float(c), 4)


def judge_photo(pil: Image.Image) -> list[dict]:
    """Replica o laço de analyze() da GUI, devolvendo os dets crus (com scores)."""
    if max(pil.size) > 2560:  # mesmo downscale da GUI (foto única == lote)
        pil = pil.copy()
        pil.thumbnail((2560, 2560))
    W, H = pil.size
    raw = app.DET.detect(pil, app.CONF_DEFAULT)  # multi-escala (consistente com a GUI)
    merged = app._merge_same_class(raw)
    dets = []
    # sem fallback "imagem inteira" (gerava falso alarme em paisagem); foto sem detecção -> sem dets
    for cls, conf_, xy in merged:
        v = app._judge_component(cls, xy, pil, W, H)
        dets.append({"component": cls, "det_conf": round(conf_, 3),
                     "bbox": [round(t, 1) for t in xy], **v})
    return pil, dets


def main() -> None:
    if app.DET is None:
        sys.exit("Detector ausente — verifique DETECTOR_WEIGHTS.")
    shutil.rmtree(OUT_DIR, ignore_errors=True)  # começa limpo (evita misturar lotes)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in REAL_DIR.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if _ONLY:
        photos = [p for p in photos if p.parent.name in _ONLY]
    print(f"detector : {app._WEIGHTS}")
    print(f"device   : {app.DEVICE} | {len(photos)} fotos")

    rows: list[dict] = []
    for i, ph in enumerate(photos, 1):
        anot = f"{i:02d}_{ph.stem}.jpg"
        pil, dets = judge_photo(Image.open(ph).convert("RGB"))
        nd = 0
        for det in dets:
            problem = app.user_status(det)[2]
            nd += int(bool(problem))
            rows.append({
                "arquivo": ph.name, "pasta": ph.parent.name, "componente": det["component"],
                "det_conf": det.get("det_conf"), "rota": det.get("judge", ""),
                "label": det.get("label", ""), "confidence": det.get("confidence"),
                "p_defeito": p_defeito(det), "anomaly_score": det.get("anomaly_score"),
                "alarma_hoje": int(bool(problem)), "bbox": det["bbox"], "anotada": anot,
            })
        app.draw(pil, dets).save(OUT_DIR / anot, quality=88)
        print(f"[{i:02d}/{len(photos)}] {ph.name}: {len(dets)} comp, {nd} alarme(s) hoje")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    # ---- resumo do diagnóstico ----
    by_route: dict[str, int] = {}
    for r in rows:
        by_route[r["rota"]] = by_route.get(r["rota"], 0) + 1
    fotos_alarm = len({r["arquivo"] for r in rows if r["alarma_hoje"]})
    ano = [r for r in rows if r["rota"] == "anomaly" and r["anomaly_score"] is not None]
    print("\n==== RESUMO ====")
    print(f"fotos={len(photos)}  componentes={len(rows)}")
    print(f"por rota: {by_route}")
    print(f"componentes que ALARMAM hoje: {sum(r['alarma_hoje'] for r in rows)}  | fotos com alarme: {fotos_alarm}/{len(photos)}")
    if ano:
        ss = sorted(r["anomaly_score"] for r in ano)
        print(f"rota ANOMALY (hoje NUNCA alarma): {len(ano)} componentes cegos; "
              f"anomaly_score min/mediana/max = {ss[0]:.3f}/{ss[len(ss)//2]:.3f}/{ss[-1]:.3f}")
    print(f"\nCSV      : {OUT_CSV}")
    print(f"anotadas : {OUT_DIR}")


if __name__ == "__main__":
    main()
