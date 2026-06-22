"""Pipeline end-to-end (Fase 4) — fluxo tipo Scopito.

    imagem de drone -> [detector YOLO] localiza componentes -> recorta
                    -> [roteamento] cada recorte vai ao juiz certo
                    -> classificador (defeito supervisionado) OU anomalia (score)
                    -> relatório (componente, bbox, defeito, confiança)

O detector é OPCIONAL: se não houver pesos (ainda virão da nuvem), roda em modo "julgar
recortes" — recebe recortes já com a classe do componente e aplica o juiz. Isso já demonstra
toda a etapa de julgamento (a parte forte: classificadores supervisionados).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src.anomaly.predict import load_anomaly, anomaly_score
from src.classifier.predict import load_classifier, predict as classify
from src.common.config import device
from src.pipeline.routing import judge_for

# tamanho de entrada por algoritmo de anomalia (deve casar com o usado no treino)
_ANO_IMG_SIZE = {"patchcore": 224, "efficient_ad": 256, "padim": 256}


class Judges:
    """Carrega e cacheia os modelos de defeito sob demanda, conforme o roteamento."""

    def __init__(self, dev: str | None = None):
        self.dev = dev or device()
        self._clf: dict[str, object] = {}
        self._ano: dict[str, object] = {}

    def judge(self, component_class: str, image: Image.Image) -> dict:
        j = judge_for(component_class)
        if j.kind == "classifier":
            ckpt = j.classifier_ckpt()
            if not ckpt.exists():
                return {"judge": "classifier", "status": "modelo ausente", "model": j.model}
            if j.model not in self._clf:
                self._clf[j.model] = load_classifier(ckpt, self.dev)
            r = classify(self._clf[j.model], image)
            return {"judge": "classifier", "model": j.model, "defect": r["is_defect"],
                    "label": r["label"], "confidence": round(r["confidence"], 4),
                    "probs": r["probs"]}  # vetor softmax p/ medição/calibração (GUI ignora chave extra)
        if j.kind == "anomaly":
            # usa o modelo de anomalia mais forte que tenha peso (patchcore > efficient_ad > padim)
            algo, run = j.best_anomaly()
            if run is None:
                return {"judge": "anomaly", "status": "modelo ausente", "model": j.model}
            key = f"{j.model}_{algo}"
            if key not in self._ano:
                self._ano[key] = load_anomaly(run, algo, image_size=_ANO_IMG_SIZE.get(algo, 256),
                                              device=self.dev)
            return {"judge": "anomaly", "model": j.model, "algo": algo,
                    "anomaly_score": round(anomaly_score(self._ano[key], image), 4),
                    "nota": f"score bruto ({algo}); sem threshold calibrado"}
        return {"judge": "none", "nota": "componente só localizado (sem juiz de defeito)"}


def run_detection(image_path: Path, detector_weights: Path, judges: Judges, conf: float = 0.25) -> list[dict]:
    from ultralytics import YOLO

    model = YOLO(str(detector_weights))
    res = model.predict(str(image_path), conf=conf, verbose=False)[0]
    names = res.names
    img = Image.open(image_path).convert("RGB")
    out = []
    for b in res.boxes:
        cls = names[int(b.cls)]
        xyxy = [round(float(v), 1) for v in b.xyxy[0].tolist()]
        crop = img.crop((xyxy[0], xyxy[1], xyxy[2], xyxy[3]))
        verdict = judges.judge(cls, crop)
        out.append({"component": cls, "det_conf": round(float(b.conf), 3), "bbox": xyxy, **verdict})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="imagem de drone (modo completo, requer --detector)")
    ap.add_argument("--detector", help="pesos YOLO (best.pt) — virão da nuvem")
    ap.add_argument("--crop", help="recorte único (modo julgar)")
    ap.add_argument("--crop-class", help="classe do componente do recorte (ex.: 'glass insulator')")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    judges = Judges()

    if args.image and args.detector:
        report = run_detection(Path(args.image), Path(args.detector), judges, args.conf)
    elif args.crop and args.crop_class:
        report = [{"component": args.crop_class, "bbox": None,
                   **judges.judge(args.crop_class, Image.open(args.crop).convert("RGB"))}]
    else:
        ap.error("use --image+--detector (completo) ou --crop+--crop-class (julgar 1 recorte)")

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    n_def = sum(1 for r in report if r.get("defect"))
    print(f"\n[resumo] {len(report)} componentes | {n_def} com defeito")


if __name__ == "__main__":
    main()
