"""Treino do detector YOLO11 (18 classes) sobre o dataset de detecção.

Protótipo local (MPS) só para provar o pipeline:
    poetry run python -m src.detector.train --model yolo11n --epochs 5 --imgsz 640 --device mps

Corrida real (GPU NVIDIA na nuvem):
    poetry run python -m src.detector.train --model yolo11s --epochs 100 --imgsz 960 --device 0

Os objetos são grandes (bbox mediana ~12-13% da imagem) -> NÃO usar tiling de início.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from src.common.config import DET_DIR, RUNS_DIR

DATA_YAML = DET_DIR / "dataset.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n", help="yolo11n|yolo11s|yolo11m|...")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps", help="mps|cpu|0 (cuda)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default=None, help="ram|disk|None — cache de imagens p/ acelerar epochs (disk recomendado no Windows)")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(f"{args.model}.pt")
    name = args.name or f"{args.model}_imgsz{args.imgsz}"
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=args.cache,
        project=str(RUNS_DIR / "detector"),
        name=name,
        patience=20,
        seed=42,
    )


if __name__ == "__main__":
    main()
