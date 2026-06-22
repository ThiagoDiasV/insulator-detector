"""Routing: detector class -> defect "judge" (classifier or anomaly).

The YOLO detector emits class names with spaces (e.g., "glass insulator"). Each one is
routed to the correct defect model. Components without a defect model (dampers, spacer,
sphere, plate...) are only localized, with no judgment.

Decision per component (from the plan):
  - glass: defect "missing-cap" uses a SUPERVISED route (balanced data) -> classifier
  - polymer (string): "torn" only exists as anomaly (22 positives) -> anomaly
  - hardware with balanced data (upper-shackle, suspensions, yoke, vari-grip) -> classifier
  - hardware with anomaly only (lower-shackle, glass shackles) -> anomaly
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.common.config import MODELS_DIR, RUNS_DIR

# Optional per-component checkpoint override — used by the app's --model (A/B of models).
_CKPT_OVERRIDE: dict[str, Path] = {}


def set_classifier_ckpt(model: str, path) -> None:
    """Point a component's classifier (e.g., 'glass-insulator') to a specific checkpoint."""
    _CKPT_OVERRIDE[model] = Path(path)


@dataclass(frozen=True)
class Judge:
    kind: str  # "classifier" | "anomaly" | "none"
    model: str  # component name (= subfolder in runs/)

    def classifier_ckpt(self, arch: str = "efficientnet_b0"):
        if self.model in _CKPT_OVERRIDE:               # the app's --model points here
            return _CKPT_OVERRIDE[self.model]
        packaged = MODELS_DIR / f"{self.model}_{arch}.pt"   # versioned production copy (Git LFS); preferred
        if packaged.exists():
            return packaged
        return RUNS_DIR / "classifier" / f"{self.model}_{arch}" / "best.pt"

    def anomaly_run(self, algo: str = "patchcore"):
        return RUNS_DIR / "anomaly" / f"{self.model}_{algo}"

    def best_anomaly(self, prefer: tuple[str, ...] = ("patchcore", "efficient_ad", "padim")):
        """Pick the strongest anomaly model that actually has a saved weight (model.ckpt)."""
        for algo in prefer:
            run = self.anomaly_run(algo)
            if run.exists() and any(run.rglob("model.ckpt")):
                return algo, run
        return None, None


NONE = Judge("none", "")

# Key = EXACT detector class name (dataset.yaml).
ROUTING: dict[str, Judge] = {
    "glass insulator": Judge("classifier", "glass-insulator"),
    "polymer insulator": Judge("anomaly", "polymer-insulator"),
    "polymer insulator upper shackle": Judge("classifier", "polymer-insulator-upper-shackle"),
    "polymer insulator lower shackle": Judge("anomaly", "polymer-insulator-lower-shackle"),
    "polymer insulator tower shackle": Judge("anomaly", "polymer-insulator-tower-shackle"),
    "lightning rod suspension": Judge("classifier", "lightning-rod-suspension"),
    "lightning rod shackle": Judge("anomaly", "lightning-rod-shackle"),
    "yoke suspension": Judge("classifier", "yoke-suspension"),
    "vari-grip": Judge("classifier", "vari-grip"),
    "glass insulator big shackle": Judge("anomaly", "glass-insulator-big-shackle"),
    "glass insulator small shackle": Judge("anomaly", "glass-insulator-small-shackle"),
    "glass insulator tower shackle": Judge("anomaly", "glass-insulator-tower-shackle"),
    # localized, with no defect judge:
    "yoke": NONE, "spacer": NONE, "stockbridge damper": NONE, "spiral damper": NONE,
    "tower id plate": NONE, "sphere": NONE,
}


def judge_for(detector_class: str) -> Judge:
    return ROUTING.get(detector_class, NONE)
