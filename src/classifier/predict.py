"""Inference for a trained defect classifier (loads checkpoint -> predicts on a crop).

Block reused by the end-to-end pipeline (Phase 4).

    poetry run python -m src.classifier.predict \
        --ckpt runs/classifier/glass-insulator_efficientnet_b0/best.pt --image <crop.jpg>
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import timm
import torch
from PIL import Image
from torchvision import transforms

from src.common.config import device


@dataclass
class LoadedClassifier:
    model: torch.nn.Module
    classes: list[str]
    transform: transforms.Compose  # center crop (same as training) for ~square crops
    device: str
    transform_square: "transforms.Compose | None" = None  # preserves elongated crops (insulator string)


def load_classifier(ckpt_path: str | Path, dev: str | None = None) -> LoadedClassifier:
    dev = dev or device()
    ckpt = torch.load(ckpt_path, map_location=dev)
    model = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()
    size = ckpt["img_size"]
    tf = transforms.Compose([
        transforms.Resize(int(size * 1.15)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    tf_square = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return LoadedClassifier(model=model, classes=list(ckpt["classes"]), transform=tf,
                            device=dev, transform_square=tf_square)


@torch.no_grad()
def predict(clf: LoadedClassifier, image: Image.Image | str | Path) -> dict:
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    # very elongated crop (e.g. insulator string) -> resize whole thing (square), so we don't
    # lose the ends in the center crop; ~square crop -> center crop (same as training).
    w, h = image.size
    tf = clf.transform
    if clf.transform_square is not None and max(w, h) / max(1, min(w, h)) > 1.3:
        tf = clf.transform_square
    x = tf(image).unsqueeze(0).to(clf.device)
    logits = clf.model(x)
    probs = torch.softmax(logits.float(), 1)[0].cpu().numpy()
    idx = int(probs.argmax())
    return {
        "label": clf.classes[idx],
        "confidence": float(probs[idx]),
        "probs": {c: float(p) for c, p in zip(clf.classes, probs)},
        "is_defect": clf.classes[idx] != "good",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    args = ap.parse_args()
    clf = load_classifier(args.ckpt)
    import json
    print(json.dumps(predict(clf, args.image), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
