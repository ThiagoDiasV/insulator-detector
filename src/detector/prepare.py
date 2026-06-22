"""Converts the detection dataset (COCO) to YOLO format and builds the dataset.yaml.

Does not copy the images (4 GB): creates symlinks to the existing train/ and val/ folders.
The 18 classes follow the category_id order (YOLO class = category_id - 1), identical to the
one used by `convert_coco(cls91to80=False)`.

Usage:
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
    # YOLO uses 0-based index = id-1; confirm that the ids are a contiguous 1..N
    assert [c["id"] for c in cats] == list(range(1, len(cats) + 1)), "category_id is not a contiguous 1..N"
    return [c["name"] for c in cats]


def link_images(copy: bool = False) -> None:
    """Exposes the images under yolo/images/{train,val}. Symlink (fast) or copy (Windows)."""
    images = YOLO_DIR / "images"
    images.mkdir(parents=True, exist_ok=True)
    for split, src in (("train", DET_TRAIN_IMAGES), ("val", DET_VAL_IMAGES)):
        dst = images / split
        if dst.is_symlink() or dst.exists():
            continue
        if copy:
            shutil.copytree(src, dst)  # Windows without Developer Mode
        else:
            dst.symlink_to(src.resolve(), target_is_directory=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-images", action="store_true",
                    help="copy the images instead of symlinking (use on Windows without Developer Mode)")
    args = ap.parse_args()

    names = class_names_by_id()
    print(f"[classes] {len(names)} classes: {names}")

    tmp = DET_DIR / "_yolo_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    # converts the 2 JSONs (instances_train.json, instances_val.json)
    convert_coco(labels_dir=str(DET_DIR / "annotations"), save_dir=str(tmp), cls91to80=False)

    # convert_coco saves under labels/<split>/ (drops the 'instances_' prefix)
    labels_out = YOLO_DIR / "labels"
    labels_out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        src = tmp / "labels" / split
        dst = labels_out / split
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        n = len(list(dst.glob("*.txt")))
        print(f"[labels] {split}: {n} .txt files")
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
