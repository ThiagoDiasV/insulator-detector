"""Datasets de recortes para classificação supervisionada de defeitos.

Cada "componente" tem suas próprias classes. Os nomes das pastas de rótulo NÃO são
consistentes no dataset original (ex.: o upper-shackle usa `corrosão`/`normal` no train
mas `rust`/`good` no val) — então normalizamos via `label_map` para um conjunto canônico.

A varredura de arquivos é separada do `Dataset` para que o módulo de splits possa
reorganizar as amostras (split por frame, anti-leakage) sem reabrir o disco.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .config import SUPERVISED_DIR

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
# Frame único = data + nº do DJI. O contador DJI reinicia por voo/cartão, então o nº
# sozinho NÃO identifica o frame — a data é obrigatória para agrupar corretamente.
_FRAME_RE = re.compile(r"(\d{2}-\d{2}-\d{4})[_ ]?DJI[_-]?(\d+)", re.IGNORECASE)
_DJI_RE = re.compile(r"DJI[_-]?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class ComponentSpec:
    """Define um classificador por componente: pasta, classes canônicas e o mapa de rótulos."""

    name: str
    folder: str
    classes: tuple[str, ...]  # ordem importa: índice 0..N; defeito != 'good'
    label_map: dict[str, str] = field(default_factory=dict)

    def canonical(self, folder_label: str) -> str:
        return self.label_map.get(folder_label, folder_label)


# Componentes com dados balanceados o suficiente para a rota SUPERVISIONADA.
SUPERVISED_COMPONENTS: dict[str, ComponentSpec] = {
    "glass-insulator": ComponentSpec(
        name="glass-insulator",
        folder="glass-insulator",
        classes=("good", "missing-cap"),
    ),
    "polymer-insulator-upper-shackle": ComponentSpec(
        name="polymer-insulator-upper-shackle",
        folder="polymer-insulator-upper-shackle",
        classes=("good", "rust"),
        label_map={"normal": "good", "corrosão": "rust", "corrosao": "rust"},
    ),
    "lightning-rod-suspension": ComponentSpec(
        name="lightning-rod-suspension",
        folder="lightning-rod-suspension",
        classes=("good", "rust"),
    ),
    "yoke-suspension": ComponentSpec(
        name="yoke-suspension",
        folder="yoke-suspension",
        classes=("good", "rust"),
    ),
    "vari-grip": ComponentSpec(
        name="vari-grip",
        folder="vari-grip",
        classes=("good", "rust", "bird-nest"),
    ),
}


def parse_frame_group(filename: str) -> str:
    """Chave de agrupamento anti-leakage: o frame de voo (data + DJI_xxxx).

    Recortes do mesmo frame são quase-duplicatas e não podem cruzar train/val.
    """
    m = _FRAME_RE.search(filename)
    if m:
        return f"{m.group(1)}_DJI_{m.group(2)}"
    m = _DJI_RE.search(filename)
    return f"DJI_{m.group(1)}" if m else filename


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    group: str


def get_spec(component: str | ComponentSpec) -> ComponentSpec:
    if isinstance(component, ComponentSpec):
        return component
    if component not in SUPERVISED_COMPONENTS:
        raise KeyError(f"Componente desconhecido: {component}")
    return SUPERVISED_COMPONENTS[component]


def scan_split(component: str | ComponentSpec, split: str) -> list[Sample]:
    """Varre uma pasta de split oficial (`train`/`val`) e devolve as amostras rotuladas."""
    spec = get_spec(component)
    split_dir = SUPERVISED_DIR / spec.folder / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split não encontrado: {split_dir}")
    cls_to_idx = {c: i for i, c in enumerate(spec.classes)}
    samples: list[Sample] = []
    for label_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        canon = spec.canonical(label_dir.name)
        if canon not in cls_to_idx:
            raise ValueError(
                f"Rótulo '{label_dir.name}' -> '{canon}' não está em classes={spec.classes} "
                f"para o componente {spec.name}"
            )
        idx = cls_to_idx[canon]
        for f in label_dir.iterdir():
            if f.suffix.lower() in IMG_EXTS:
                samples.append(Sample(path=f, label=idx, group=parse_frame_group(f.name)))
    if not samples:
        raise ValueError(f"Nenhuma imagem encontrada em {split_dir}")
    return samples


class CropDataset(Dataset):
    """Dataset apoiado por uma lista de `Sample` já varrida (desacoplado do disco)."""

    def __init__(self, samples: list[Sample], classes: tuple[str, ...], transform=None):
        self.samples = samples
        self.classes = tuple(classes)
        self.transform = transform

    def class_counts(self) -> dict[str, int]:
        counts = {c: 0 for c in self.classes}
        for s in self.samples:
            counts[self.classes[s.label]] += 1
        return counts

    def labels(self) -> list[int]:
        return [s.label for s in self.samples]

    def groups(self) -> list[str]:
        return [s.group for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, s.label
