"""Confidence calibration — so the confidence number means something to the inspector.

Temperature scaling (Guo et al., 2017): learns a single scalar T that divides the logits
before the softmax, minimizing the NLL on the validation set. It does not change accuracy (the
order of the logits is preserved), it only calibrates the probabilities.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


class TemperatureScaler:
    """Learns and applies a temperature scalar over logits."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
        z = torch.tensor(np.asarray(logits), dtype=torch.float32)
        y = torch.tensor(np.asarray(labels), dtype=torch.long)
        log_t = torch.zeros(1, requires_grad=True)  # T = exp(log_t) > 0
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(z / log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(log_t.exp().item())
        return self.temperature

    def transform(self, logits: np.ndarray) -> np.ndarray:
        z = torch.tensor(np.asarray(logits), dtype=torch.float32)
        return F.softmax(z / self.temperature, dim=1).numpy()


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """ECE: average (weighted) error between confidence and accuracy, across confidence bins."""
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_diagram(probs: np.ndarray, labels: np.ndarray, path: Path, n_bins: int = 15,
                        title: str = "Reliability") -> None:
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    centers, accs = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            centers.append((lo + hi) / 2)
            accs.append(correct[m].mean())
    ece = expected_calibration_error(probs, labels, n_bins)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.plot(centers, accs, "o-", label="model")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{title} (ECE={ece:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
