"""Métricas de avaliação focadas em detecção de defeitos raros.

Regra de ouro: NUNCA usar accuracy como barra de sucesso. Para defeito, o que importa é
recall por classe, PR-AUC e recall@(precisão mínima aceitável pelo inspetor).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem GUI
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def recall_at_precision(y_true_bin: np.ndarray, y_score: np.ndarray, precision_floor: float):
    """Maior recall alcançável mantendo precisão >= piso. Retorna (recall, threshold)."""
    prec, rec, thr = precision_recall_curve(y_true_bin, y_score)
    # precision_recall_curve devolve len(thr) = len(prec)-1; alinha pelo prefixo
    prec, rec = prec[:-1], rec[:-1]
    ok = prec >= precision_floor
    if not ok.any():
        return 0.0, 1.0
    best = np.argmax(rec * ok)
    return float(rec[best]), float(thr[best])


def threshold_for_fbeta(y_true_bin: np.ndarray, y_score: np.ndarray, beta: float = 2.0):
    """Threshold que maximiza F-beta (beta>1 favorece recall). Retorna (fbeta, threshold)."""
    prec, rec, thr = precision_recall_curve(y_true_bin, y_score)
    prec, rec = prec[:-1], rec[:-1]
    b2 = beta * beta
    denom = b2 * prec + rec
    fbeta = np.where(denom > 0, (1 + b2) * prec * rec / denom, 0.0)
    if len(fbeta) == 0:
        return 0.0, 0.5
    best = int(np.argmax(fbeta))
    return float(fbeta[best]), float(thr[best])


def evaluate_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
    out_dir: Path | None = None,
    precision_floor: float = 0.9,
    beta: float = 2.0,
) -> dict:
    """Avalia um classificador. `y_prob` tem shape [N, C] (softmax)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob.argmax(1)
    n_classes = len(classes)

    per_class = {}
    for i, c in enumerate(classes):
        yt = (y_true == i).astype(int)
        per_class[c] = {
            "support": int(yt.sum()),
            "precision": float(precision_score(yt, (y_pred == i).astype(int), zero_division=0)),
            "recall": float(recall_score(yt, (y_pred == i).astype(int), zero_division=0)),
            "ap": float(average_precision_score(yt, y_prob[:, i])) if yt.sum() else None,
        }

    out: dict = {
        "n": int(len(y_true)),
        "classes": classes,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float((y_pred == y_true).mean()),  # reportado, NÃO usado como barra
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(n_classes)).tolist(),
        "per_class": per_class,
    }

    # Para defeito: trata cada classe != 'good' como "positiva" e reporta operação por recall.
    defect_idxs = [i for i, c in enumerate(classes) if c != "good"]
    defect_ops = {}
    for i in defect_idxs:
        yt = (y_true == i).astype(int)
        if yt.sum() == 0:
            continue
        score = y_prob[:, i]
        r_at_p, thr_p = recall_at_precision(yt, score, precision_floor)
        fbeta, thr_fb = threshold_for_fbeta(yt, score, beta)
        defect_ops[classes[i]] = {
            "ap": float(average_precision_score(yt, score)),
            f"recall_at_precision_{precision_floor}": r_at_p,
            "threshold_at_precision": thr_p,
            f"best_f{beta:g}": fbeta,
            "threshold_best_fbeta": thr_fb,
        }
    out["defect_operating_points"] = defect_ops

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _plot_confusion(out["confusion_matrix"], classes, out_dir / "confusion_matrix.png")
        for i in defect_idxs:
            yt = (y_true == i).astype(int)
            if yt.sum():
                _plot_pr(yt, y_prob[:, i], classes[i], out_dir / f"pr_curve_{classes[i]}.png")
    return out


def _plot_confusion(cm, classes, path: Path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4 + len(classes), 3 + len(classes)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predito")
    ax.set_ylabel("verdadeiro")
    for r in range(len(classes)):
        for c in range(len(classes)):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="white" if cm[r, c] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_pr(y_true_bin, y_score, label, path: Path):
    prec, rec, _ = precision_recall_curve(y_true_bin, y_score)
    ap = average_precision_score(y_true_bin, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(f"PR — {label} (AP={ap:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
