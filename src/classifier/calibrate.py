"""Calibrates a trained classifier via temperature scaling (Phase 5 — confidence).

Rebuilds the SAME val split as training (deterministic split), collects logits, fits the temperature
and saves: the temperature, ECE before/after and the reliability diagrams.

    poetry run python -m src.classifier.calibrate --component glass-insulator
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.common import calibration
from src.common.config import RUNS_DIR
from src.common.datasets import CropDataset, get_spec
from src.common.splits import get_split


def eval_transform(size: int, mean, std) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(size * 1.15)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


@torch.no_grad()
def collect_logits(model, loader, dev) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(dev)).float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", default="glass-insulator")
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--device", default="cpu", help="cpu (safe) | mps")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_dir = RUNS_DIR / "classifier" / f"{args.component}_{args.arch}"
    ckpt = torch.load(run_dir / "best.pt", map_location=args.device)
    split_mode = json.loads((run_dir / "metrics.json").read_text()).get("split_mode", "clean")

    classes = list(ckpt["classes"])
    model = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(args.device).eval()

    _, val_samples = get_split(args.component, mode=split_mode, seed=args.seed)
    tf = eval_transform(ckpt["img_size"], ckpt["mean"], ckpt["std"])
    val_ds = CropDataset(val_samples, get_spec(args.component).classes, tf)
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    logits, labels = collect_logits(model, loader, args.device)
    probs_before = torch.softmax(torch.tensor(logits), 1).numpy()
    ece_before = calibration.expected_calibration_error(probs_before, labels)

    scaler = calibration.TemperatureScaler()
    temperature = scaler.fit(logits, labels)
    probs_after = scaler.transform(logits)
    ece_after = calibration.expected_calibration_error(probs_after, labels)

    calibration.reliability_diagram(probs_before, labels, run_dir / "reliability_before.png",
                                    title=f"{args.component} (no calib.)")
    calibration.reliability_diagram(probs_after, labels, run_dir / "reliability_after.png",
                                    title=f"{args.component} (T={temperature:.2f})")

    payload = {"component": args.component, "temperature": round(temperature, 4),
               "ece_before": round(ece_before, 4), "ece_after": round(ece_after, 4),
               "n_val": int(len(labels))}
    (run_dir / "calibration.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[{args.component}] T={temperature:.3f}  ECE {ece_before:.4f} -> {ece_after:.4f}  "
          f"(n_val={len(labels)})")


if __name__ == "__main__":
    main()
