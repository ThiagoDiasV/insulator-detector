"""Train the YOLO11 detector (18 classes) on the detection dataset.

Local prototype (MPS) just to prove the pipeline:
    poetry run python -m src.detector.train --model yolo11n --epochs 5 --imgsz 640 --device mps

Real run (cloud NVIDIA GPU):
    poetry run python -m src.detector.train --model yolo11s --epochs 100 --imgsz 960 --device 0

The objects are large (median bbox ~12-13% of the image) -> do NOT use tiling at first.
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
    ap.add_argument("--cache", default=None, help="ram|disk|None — image cache to speed up epochs (disk recommended on Windows)")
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
