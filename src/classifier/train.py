"""Treino de um classificador de defeitos por componente (transfer learning com timm).

Exemplo:
    poetry run python -m src.classifier.train --component glass-insulator --epochs 15

Começa pelo `glass-insulator` (good vs missing-cap): dado limpo e balanceado, ideal para
aprender o loop. Seleção de modelo por MACRO-F1 no val (nunca accuracy).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from PIL import Image, ImageFilter
from torchvision import transforms

from src.common import metrics
from src.common.config import RUNS_DIR, device
from src.common.datasets import CropDataset, Sample, get_spec, parse_frame_group
from src.common.splits import get_split, summarize_split


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _ZoomOutContext:
    """Cola o recorte (objeto 0.4-0.8 do quadro) num canvas maior com fundo de céu/vegetação
    seca/blur — simula o recorte FOLGADO e o contexto que o detector entrega numa foto de drone
    (vs. o recorte fechado da base). Ataca os falsos positivos no enquadramento real."""

    def __init__(self, p: float = 0.4, scale: tuple = (0.4, 0.8)):
        self.p, self.scale = p, scale

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale)
        cw, ch = max(w + 1, round(w / s)), max(h + 1, round(h / s))
        r = random.random()
        if r < 0.4:                                   # céu claro
            bg = Image.new("RGB", (cw, ch), (random.randint(150, 200), random.randint(180, 215), random.randint(205, 240)))
        elif r < 0.7:                                 # vegetação seca / cerrado
            bg = Image.new("RGB", (cw, ch), (random.randint(115, 160), random.randint(105, 140), random.randint(70, 105)))
        else:                                         # blur ampliado do próprio recorte
            bg = img.resize((cw, ch)).filter(ImageFilter.GaussianBlur(8))
        bg.paste(img, (random.randint(0, cw - w), random.randint(0, ch - h)))
        return bg


class _DownscaleBlur:
    """Reduz para 96-160px e re-amplia (+ blur leve): simula a perda de textura do disco
    num isolador pequeno/distante na foto de drone. Ataca os falsos negativos."""

    def __init__(self, p: float = 0.3, lo: int = 96, hi: int = 160):
        self.p, self.lo, self.hi = p, lo, hi

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        t = random.randint(self.lo, self.hi)
        sw, sh = max(1, round(w * t / max(w, h))), max(1, round(h * t / max(w, h)))
        out = img.resize((sw, sh)).resize((w, h))
        if random.random() < 0.5:
            out = out.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
        return out


def build_transforms(img_size: int, mean, std, prod_aug: bool = False):
    if prod_aug:
        # "enquadramento real": simula escala/contexto/perspectiva/textura de foto de drone,
        # SEM mudar imagens/labels da base (forgetting ~zero — duplo-val protege a base).
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.7, 1.4)),
            _ZoomOutContext(p=0.4),
            _DownscaleBlur(p=0.3),
            transforms.Resize((img_size, img_size)),
            transforms.RandomPerspective(distortion_scale=0.25, p=0.3),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(0.3, 0.3, 0.25, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.6, 1.4)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def make_sampler(labels: list[int], n_classes: int) -> WeightedRandomSampler:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    per_class_w = 1.0 / counts
    weights = [per_class_w[y] for y in labels]
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True)


def scan_extra(root: Path, classes) -> list:
    """Varre recortes extra (subpastas = classes canônicas) p/ misturar no train (dado real)."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    idx = {c: i for i, c in enumerate(classes)}
    out = []
    for c, i in idx.items():
        d = root / c
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in exts:
                out.append(Sample(path=f, label=i, group=parse_frame_group(f.name)))
    return out


def set_backbone_frozen(model: nn.Module, frozen: bool) -> None:
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = not frozen


@torch.no_grad()
def evaluate(model, loader, dev) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, trues = [], []
    for x, y in loader:
        logits = model(x.to(dev))
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(probs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", default="glass-insulator")
    ap.add_argument("--split-mode", default="clean", choices=["clean", "official"],
                    help="clean = re-split por frame anti-leakage; official = pastas do dataset")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--freeze-epochs", type=int, default=2, help="épocas só com a cabeça")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="subamostra cada classe de treino até N (0 = sem limite); o sampler já balanceia")
    ap.add_argument("--img-size", type=int, default=0, help="0 = usa o default do modelo timm")
    ap.add_argument("--prod-aug", action="store_true",
                    help="augmentation 'enquadramento real' (zoom-out+contexto+perspectiva+blur) p/ adaptar ao drone")
    ap.add_argument("--init-from", default="", help="ckpt p/ inicializar pesos (fine-tune) em vez de só ImageNet")
    ap.add_argument("--extra-train-dir", default="", help="dir com recortes reais (subpastas=classes) p/ misturar no train")
    ap.add_argument("--extra-repeat", type=int, default=1, help="replica os recortes extra N vezes (oversample do dado real)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--precision-floor", type=float, default=0.9)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    seed_everything(args.seed)
    dev = device()
    print(f"[device] {dev}")

    train_samples, val_samples = get_split(args.component, mode=args.split_mode, seed=args.seed)
    if args.max_per_class > 0:
        from collections import defaultdict
        rng = random.Random(args.seed)
        by_cls: dict[int, list] = defaultdict(list)
        for s in train_samples:
            by_cls[s.label].append(s)
        capped = []
        for items in by_cls.values():
            capped.extend(rng.sample(items, args.max_per_class) if len(items) > args.max_per_class else items)
        train_samples = capped
    if args.extra_train_dir:
        extra = scan_extra(Path(args.extra_train_dir), get_spec(args.component).classes)
        train_samples = train_samples + extra * args.extra_repeat
        from collections import Counter
        print(f"[extra] +{len(extra)} recortes reais x{args.extra_repeat} "
              f"(por classe: {dict(Counter(s.label for s in extra))}) -> train total={len(train_samples)}")
    summary = summarize_split(args.component, train_samples, val_samples)
    if summary["leakage"]:
        print(f"[AVISO] vazamento de frames entre train/val: {summary['overlapping_frames']}")
    else:
        print(f"[ok] sem vazamento (train={summary['train_frames']} val={summary['val_frames']} frames, "
              f"modo={args.split_mode})")

    model = timm.create_model(args.model, pretrained=True, num_classes=0)
    cfg = timm.data.resolve_model_data_config(model)
    img_size = args.img_size or cfg["input_size"][-1]
    mean, std = cfg["mean"], cfg["std"]

    train_tf, eval_tf = build_transforms(img_size, mean, std, prod_aug=args.prod_aug)
    classes = list(get_spec(args.component).classes)
    n_classes = len(classes)
    train_ds = CropDataset(train_samples, classes, train_tf)
    val_ds = CropDataset(val_samples, classes, eval_tf)
    print(f"[dados] classes={classes}")
    print(f"[dados] train={train_ds.class_counts()} val={val_ds.class_counts()} (img_size={img_size})")

    # recria o modelo com a cabeça do nº certo de classes
    model = timm.create_model(args.model, pretrained=True, num_classes=n_classes).to(dev)
    if args.init_from:
        ck = torch.load(args.init_from, map_location=dev)
        model.load_state_dict(ck["state_dict"])
        print(f"[init] fine-tune a partir de {args.init_from}")

    sampler = make_sampler(train_ds.labels(), n_classes)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, persistent_workers=args.workers > 0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = Path(args.out) if args.out else RUNS_DIR / "classifier" / f"{args.component}_{args.model}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / "history.csv"
    best_f1, best_path = -1.0, run_dir / "best.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        set_backbone_frozen(model, frozen=epoch <= args.freeze_epochs)
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        scheduler.step()
        train_loss = running / len(train_ds)

        y_true, y_prob = evaluate(model, val_loader, dev)
        ev = metrics.evaluate_classification(y_true, y_prob, classes,
                                             precision_floor=args.precision_floor, beta=args.beta)
        macro_f1 = ev["macro_f1"]
        defect_recalls = {c: round(ev["per_class"][c]["recall"], 3) for c in classes if c != "good"}
        print(f"[ep {epoch:>2}/{args.epochs}] loss={train_loss:.4f} "
              f"macroF1={macro_f1:.4f} acc={ev['accuracy']:.4f} recall_defeito={defect_recalls}")
        history.append({"epoch": epoch, "train_loss": train_loss, "macro_f1": macro_f1,
                        "accuracy": ev["accuracy"]})

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save({"model": args.model, "classes": classes, "img_size": img_size,
                        "mean": mean, "std": std, "state_dict": model.state_dict()}, best_path)

    with history_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "macro_f1", "accuracy"])
        w.writeheader()
        w.writerows(history)

    # avaliação final com o melhor checkpoint + plots
    ckpt = torch.load(best_path, map_location=dev)
    model.load_state_dict(ckpt["state_dict"])
    y_true, y_prob = evaluate(model, val_loader, dev)
    final = metrics.evaluate_classification(y_true, y_prob, classes, out_dir=run_dir,
                                            precision_floor=args.precision_floor, beta=args.beta)
    final["best_macro_f1"] = best_f1
    final["component"] = args.component
    final["model"] = args.model
    final["split_mode"] = args.split_mode
    final["split"] = summary
    (run_dir / "metrics.json").write_text(json.dumps(final, indent=2, ensure_ascii=False))
    print(f"\n[done] melhor macroF1={best_f1:.4f}  ->  {run_dir}")
    print(f"[done] pontos de operação por defeito: "
          f"{json.dumps(final['defect_operating_points'], indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
