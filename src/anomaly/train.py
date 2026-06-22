"""Unsupervised per-component anomaly detection (Anomalib) — MEMORY-SAFE.

Trains ONLY on `train/good` crops; uses `test/good` + `test/<defect>` for scoring.
Main metric: image-level AUROC. Generates localization heatmaps (useful to the inspector).

⚠️ MEMORY: PatchCore collects the embeddings of ALL "good" images before subsampling
(coreset). On a 16 GB Mac, running this over ~2,400 images blows up the RAM and freezes the system
(watchdog panic). That is why `--max-train` limits the number of "good" images — PatchCore needs
only a few hundred normal samples. Conservative default: 400.

Examples:
    poetry run python -m src.anomaly.train --component polymer-insulator --model patchcore
    poetry run python -m src.anomaly.train --component glass-insulator --model padim
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from src.common.config import ROOT, RUNS_DIR, UNSUPERVISED_DIR

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def discover_dirs(component: str) -> tuple[Path, list[Path], Path]:
    """Returns (good_dir, abnormal_dirs, normal_test_dir) as ABSOLUTE paths."""
    root = UNSUPERVISED_DIR / component
    good = root / "train" / "good"
    if not good.is_dir():
        raise FileNotFoundError(f"Expected {good} — invalid component?")
    test_dir = root / "test"
    defects = sorted(d for d in test_dir.iterdir() if d.is_dir() and d.name != "good")
    if not defects:
        raise ValueError(f"No defect folder in {test_dir}")
    return good.resolve(), [d.resolve() for d in defects], (test_dir / "good").resolve()


def capped_good_dir(component: str, good_dir: Path, max_train: int, seed: int) -> Path:
    """Creates a directory with symlinks to a random subset of the 'good' images.

    Keeps PatchCore's peak memory under control without copying images.
    """
    imgs = sorted(f for f in good_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
    if len(imgs) <= max_train:
        return good_dir
    subset = random.Random(seed).sample(imgs, max_train)
    dst = RUNS_DIR / "anomaly" / "_capped" / component / "good"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in subset:
        (dst / f.name).symlink_to(f)
    return dst.resolve()


def build_model(name: str, backbone: str | None, coreset: float, imagenet_dir):
    from anomalib.models import EfficientAd, Padim, Patchcore

    # visualizer=False: do not keep each test image's heatmap in RAM (blows past 16 GB).
    if name == "patchcore":
        # ⚠️ PatchCore holds all patch embeddings + greedy coreset -> heavy on RAM.
        # On a 16 GB Mac use a low cap (--max-train ~100) and low coreset; ideally run in the cloud.
        return Patchcore(backbone=backbone or "wide_resnet50_2", layers=("layer2", "layer3"),
                         coreset_sampling_ratio=coreset, visualizer=False)
    if name == "padim":
        # PaDiM: BOUNDED memory (Gaussian per position), no coreset loop -> safe/fast locally.
        return Padim(backbone=backbone or "resnet18", layers=["layer1", "layer2", "layer3"],
                     visualizer=False)
    if name == "efficient_ad":
        # EfficientAd: lightweight student-teacher. Downloads imagenette (penalty) + teacher weights.
        # Requires train_batch_size=1. Strong where PaDiM fails (subtle defects).
        return EfficientAd(imagenet_dir=str(imagenet_dir), model_size="small", visualizer=False)
    raise ValueError(f"unknown model: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", default="polymer-insulator")
    ap.add_argument("--model", default="patchcore", choices=["patchcore", "padim", "efficient_ad"])
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-train", type=int, default=400,
                    help="max number of 'good' images in training (0 = no limit; BE CAREFUL with RAM)")
    ap.add_argument("--coreset", type=float, default=0.1, help="PatchCore's coreset_sampling_ratio")
    ap.add_argument("--max-epochs", type=int, default=0,
                    help="epochs (0 = model default; efficient_ad needs several)")
    ap.add_argument("--accelerator", default="auto", help="auto|mps|cpu|gpu")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # EfficientAd requires batch_size=1 (the paper's penalty dataloader) and trains for several epochs.
    if args.model == "efficient_ad":
        args.batch_size = 1
        if args.max_epochs == 0:
            args.max_epochs = 20

    from anomalib.data import Folder
    from anomalib.engine import Engine

    good_dir, abnormal, normal_test = discover_dirs(args.component)
    n_good = sum(1 for f in good_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
    normal_dir = good_dir
    if args.max_train > 0 and n_good > args.max_train:
        normal_dir = capped_good_dir(args.component, good_dir, args.max_train, args.seed)
        print(f"[memory] 'good' capped to {args.max_train} of {n_good} images (symlinks)")
    print(f"[data] normal_dir={normal_dir}")
    print(f"[data] abnormal={[d.name for d in abnormal]}  normal_test={normal_test.parent.name}/good")

    datamodule = Folder(
        name=args.component,
        root=None,  # absolute paths -> no root needed
        normal_dir=normal_dir,
        abnormal_dir=abnormal,
        normal_test_dir=normal_test,
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
        val_split_mode="same_as_test",  # don't steal samples from test (defects are few)
        seed=args.seed,
    )

    model = build_model(args.model, args.backbone, args.coreset, ROOT / "datasets" / "imagenette")
    run_dir = Path(args.out) if args.out else RUNS_DIR / "anomaly" / f"{args.component}_{args.model}"
    run_dir.mkdir(parents=True, exist_ok=True)

    engine_kw = {"accelerator": args.accelerator, "devices": 1}
    if args.max_epochs > 0:
        engine_kw["max_epochs"] = args.max_epochs
    engine = Engine(default_root_dir=str(run_dir), **engine_kw)
    engine.fit(model, datamodule=datamodule)
    results = engine.test(model, datamodule=datamodule)

    metrics = results[0] if results else {}
    metrics = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in metrics.items()}
    payload = {"component": args.component, "model": args.model, "max_train": args.max_train,
               "abnormal_dirs": [d.name for d in abnormal], "metrics": metrics}
    (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n[done] {args.component}/{args.model}  ->  {run_dir}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
