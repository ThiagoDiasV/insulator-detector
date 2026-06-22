"""Converte o dataset de detecção (COCO) para o formato YOLO e monta o dataset.yaml.

Não copia as imagens (4 GB): cria symlinks para as pastas train/ e val/ existentes.
As 18 classes ficam na ordem do category_id (YOLO class = category_id - 1), idêntica à
usada por `convert_coco(cls91to80=False)`.

Uso:
    poetry run python -m src.detector.prepare
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml
from ultralytics.data.converter import convert_coco

from src.common.config import DET_ANN_TRAIN, DET_DIR, DET_TRAIN_IMAGES, DET_VAL_IMAGES

YOLO_DIR = DET_DIR / "yolo"


def class_names_by_id() -> list[str]:
    cats = json.loads(DET_ANN_TRAIN.read_text())["categories"]
    cats = sorted(cats, key=lambda c: c["id"])
    # YOLO usa índice 0-based = id-1; confirma que os ids são 1..N contíguos
    assert [c["id"] for c in cats] == list(range(1, len(cats) + 1)), "category_id não é 1..N contíguo"
    return [c["name"] for c in cats]


def link_images(copy: bool = False) -> None:
    """Expõe as imagens em yolo/images/{train,val}. Symlink (rápido) ou cópia (Windows)."""
    images = YOLO_DIR / "images"
    images.mkdir(parents=True, exist_ok=True)
    for split, src in (("train", DET_TRAIN_IMAGES), ("val", DET_VAL_IMAGES)):
        dst = images / split
        if dst.is_symlink() or dst.exists():
            continue
        if copy:
            shutil.copytree(src, dst)  # Windows sem Modo Desenvolvedor
        else:
            dst.symlink_to(src.resolve(), target_is_directory=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-images", action="store_true",
                    help="copia as imagens em vez de symlink (use no Windows sem Modo Desenvolvedor)")
    args = ap.parse_args()

    names = class_names_by_id()
    print(f"[classes] {len(names)} classes: {names}")

    tmp = DET_DIR / "_yolo_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    # converte os 2 JSONs (instances_train.json, instances_val.json)
    convert_coco(labels_dir=str(DET_DIR / "annotations"), save_dir=str(tmp), cls91to80=False)

    # convert_coco salva em labels/<split>/ (tira o prefixo 'instances_')
    labels_out = YOLO_DIR / "labels"
    labels_out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        src = tmp / "labels" / split
        dst = labels_out / split
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        n = len(list(dst.glob("*.txt")))
        print(f"[labels] {split}: {n} arquivos .txt")
    shutil.rmtree(tmp)

    link_images(copy=args.copy_images)

    yaml_path = DET_DIR / "dataset.yaml"
    cfg = {
        "path": str(YOLO_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(names)},
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"[yaml] {yaml_path}")
    print(yaml_path.read_text())


if __name__ == "__main__":
    main()
