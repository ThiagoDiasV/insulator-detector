"""Inferência de um modelo de anomalia treinado (Anomalib): pontua um recorte.

Bloco reutilizado pelo pipeline (Fase 4). Carrega o checkpoint Lightning salvo pelo Engine
e devolve a pontuação de anomalia (pred_score) — e, opcionalmente, o heatmap (anomaly_map).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from PIL import Image
from torchvision import transforms

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _model_class(algo: str):
    from anomalib.models import EfficientAd, Padim, Patchcore

    return {"padim": Padim, "patchcore": Patchcore, "efficient_ad": EfficientAd}[algo]


def find_ckpt(run_dir: Path) -> Path:
    cks = sorted(Path(run_dir).rglob("model.ckpt"))
    if not cks:
        raise FileNotFoundError(f"Nenhum model.ckpt em {run_dir}")
    return cks[-1]  # versão mais recente (vN)


@dataclass
class LoadedAnomaly:
    model: torch.nn.Module
    transform: transforms.Compose
    device: str
    algo: str


def load_anomaly(run_dir: str | Path, algo: str, image_size: int = 256,
                 device: str = "cpu") -> LoadedAnomaly:
    ckpt = find_ckpt(Path(run_dir))
    model = _model_class(algo).load_from_checkpoint(str(ckpt), map_location=device)
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])
    return LoadedAnomaly(model=model, transform=tf, device=device, algo=algo)


@torch.no_grad()
def anomaly_score(loaded: LoadedAnomaly, image: Image.Image | str | Path) -> float:
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    x = loaded.transform(image.convert("RGB")).unsqueeze(0).to(loaded.device)
    out = loaded.model(x)
    return float(out.pred_score.squeeze())
