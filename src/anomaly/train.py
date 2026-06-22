"""Detecção de anomalia não supervisionada por componente (Anomalib) — MEMORY-SAFE.

Treina SÓ com recortes `train/good`; usa `test/good` + `test/<defeito>` para pontuar.
Métrica principal: AUROC nível-imagem. Gera heatmaps de localização (úteis ao inspetor).

⚠️ MEMÓRIA: o PatchCore coleta os embeddings de TODAS as imagens "good" antes de subamostrar
(coreset). Em Mac de 16 GB, rodar isso sobre ~2.400 imagens estoura a RAM e trava o sistema
(watchdog panic). Por isso `--max-train` limita o nº de imagens "good" — PatchCore precisa de
poucas centenas de amostras normais. Default conservador: 400.

Exemplos:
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
    """Retorna (good_dir, abnormal_dirs, normal_test_dir) em caminhos ABSOLUTOS."""
    root = UNSUPERVISED_DIR / component
    good = root / "train" / "good"
    if not good.is_dir():
        raise FileNotFoundError(f"Esperado {good} — componente inválido?")
    test_dir = root / "test"
    defects = sorted(d for d in test_dir.iterdir() if d.is_dir() and d.name != "good")
    if not defects:
        raise ValueError(f"Nenhuma pasta de defeito em {test_dir}")
    return good.resolve(), [d.resolve() for d in defects], (test_dir / "good").resolve()


def capped_good_dir(component: str, good_dir: Path, max_train: int, seed: int) -> Path:
    """Cria um diretório com symlinks para um subconjunto aleatório das imagens 'good'.

    Mantém o pico de memória do PatchCore sob controle sem copiar imagens.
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

    # visualizer=False: não guardar heatmap de cada imagem de teste na RAM (estoura 16 GB).
    if name == "patchcore":
        # ⚠️ PatchCore segura todos os embeddings de patches + coreset guloso -> pesado em RAM.
        # Em Mac de 16 GB use cap baixo (--max-train ~100) e coreset baixo; ideal é rodar na nuvem.
        return Patchcore(backbone=backbone or "wide_resnet50_2", layers=("layer2", "layer3"),
                         coreset_sampling_ratio=coreset, visualizer=False)
    if name == "padim":
        # PaDiM: memória LIMITADA (Gaussiana por posição), sem loop de coreset -> seguro/rápido local.
        return Padim(backbone=backbone or "resnet18", layers=["layer1", "layer2", "layer3"],
                     visualizer=False)
    if name == "efficient_ad":
        # EfficientAd: student-teacher leve. Baixa imagenette (penalidade) + pesos do teacher.
        # Exige train_batch_size=1. Forte onde o PaDiM falha (defeitos sutis).
        return EfficientAd(imagenet_dir=str(imagenet_dir), model_size="small", visualizer=False)
    raise ValueError(f"modelo desconhecido: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", default="polymer-insulator")
    ap.add_argument("--model", default="patchcore", choices=["patchcore", "padim", "efficient_ad"])
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-train", type=int, default=400,
                    help="nº máx. de imagens 'good' no treino (0 = sem limite; CUIDADO com a RAM)")
    ap.add_argument("--coreset", type=float, default=0.1, help="coreset_sampling_ratio do PatchCore")
    ap.add_argument("--max-epochs", type=int, default=0,
                    help="épocas (0 = default do modelo; efficient_ad precisa de várias)")
    ap.add_argument("--accelerator", default="auto", help="auto|mps|cpu|gpu")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # EfficientAd exige batch_size=1 (dataloader de penalidade do paper) e treina por várias épocas.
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
        print(f"[memória] 'good' limitado a {args.max_train} de {n_good} imagens (symlinks)")
    print(f"[dados] normal_dir={normal_dir}")
    print(f"[dados] abnormal={[d.name for d in abnormal]}  normal_test={normal_test.parent.name}/good")

    datamodule = Folder(
        name=args.component,
        root=None,  # caminhos absolutos -> não precisa de root
        normal_dir=normal_dir,
        abnormal_dir=abnormal,
        normal_test_dir=normal_test,
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
        val_split_mode="same_as_test",  # não rouba amostras do test (defeitos são poucos)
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
