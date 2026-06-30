"""End-to-end pipeline (Phase 4) — Scopito-style flow.

    drone image -> [YOLO detector] locates components -> crops
                -> [routing] each crop goes to the right judge
                -> classifier (supervised defect) OR anomaly (score)
                -> report (component, bbox, defect, confidence)

The detector is OPTIONAL: if there are no weights (still coming from the cloud), it runs in "judge
crops" mode — it receives crops that already have the component class and applies the judge. This already demonstrates
the whole judging stage (the strong part: supervised classifiers).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src.classifier.predict import load_classifier, predict as classify
from src.common.config import device
from src.pipeline.routing import judge_for

# input size per anomaly algorithm (must match the one used in training)
_ANO_IMG_SIZE = {"patchcore": 224, "efficient_ad": 256, "padim": 256}


class Judges:
    """Loads and caches the defect models on demand, according to the routing."""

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
                    "probs": r["probs"]}  # softmax vector for measurement/calibration (GUI ignores extra key)
        if j.kind == "anomaly":
            # use the strongest anomaly model that has weights (patchcore > efficient_ad > padim)
            algo, run = j.best_anomaly()
            if run is None:
                return {"judge": "anomaly", "status": "modelo ausente", "model": j.model}
            # Lazy import: anomalib is heavy and only needed when an anomaly model is present on disk.
            # The packaged desktop build ships no anomaly models and excludes anomalib from the bundle.
            from src.anomaly.predict import load_anomaly, anomaly_score
            key = f"{j.model}_{algo}"
            if key not in self._ano:
                self._ano[key] = load_anomaly(run, algo, image_size=_ANO_IMG_SIZE.get(algo, 256),
                                              device=self.dev)
            return {"judge": "anomaly", "model": j.model, "algo": algo,
                    "anomaly_score": round(anomaly_score(self._ano[key], image), 4),
                    "nota": f"raw score ({algo}); no calibrated threshold"}
        return {"judge": "none", "nota": "component only localized (no defect judge)"}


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
    ap.add_argument("--image", help="drone image (full mode, requires --detector)")
    ap.add_argument("--detector", help="YOLO weights (best.pt) — will come from the cloud")
    ap.add_argument("--crop", help="single crop (judge mode)")
    ap.add_argument("--crop-class", help="component class of the crop (e.g.: 'glass insulator')")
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
        ap.error("use --image+--detector (full) or --crop+--crop-class (judge 1 crop)")

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    n_def = sum(1 for r in report if r.get("defect"))
    print(f"\n[summary] {len(report)} components | {n_def} with defect")


if __name__ == "__main__":
    main()
