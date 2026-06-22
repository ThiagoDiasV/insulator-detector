"""Roteamento: classe do detector -> "juiz" de defeito (classificador ou anomalia).

O detector YOLO emite nomes de classe com espaço (ex.: "glass insulator"). Cada um é
roteado ao modelo de defeito correto. Componentes sem modelo de defeito (dampers, spacer,
esfera, placa…) são apenas localizados, sem julgamento.

Decisão por componente (do plano):
  - vidro: defeito "disco faltando" tem rota SUPERVISIONADA (dado balanceado) -> classifier
  - polímero (cadeia): "rasgado" só existe como anomalia (22 positivos) -> anomaly
  - ferragens com dado balanceado (upper-shackle, suspensões, yoke, vari-grip) -> classifier
  - ferragens só com anomalia (lower-shackle, glass shackles) -> anomaly
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.common.config import RUNS_DIR

# Override opcional do checkpoint por componente — usado pelo --model do app (A/B de modelos).
_CKPT_OVERRIDE: dict[str, Path] = {}


def set_classifier_ckpt(model: str, path) -> None:
    """Aponta o classificador de um componente (ex.: 'glass-insulator') para um checkpoint específico."""
    _CKPT_OVERRIDE[model] = Path(path)


@dataclass(frozen=True)
class Judge:
    kind: str  # "classifier" | "anomaly" | "none"
    model: str  # nome do componente (= subpasta em runs/)

    def classifier_ckpt(self, arch: str = "efficientnet_b0"):
        if self.model in _CKPT_OVERRIDE:               # --model do app aponta aqui
            return _CKPT_OVERRIDE[self.model]
        return RUNS_DIR / "classifier" / f"{self.model}_{arch}" / "best.pt"

    def anomaly_run(self, algo: str = "patchcore"):
        return RUNS_DIR / "anomaly" / f"{self.model}_{algo}"

    def best_anomaly(self, prefer: tuple[str, ...] = ("patchcore", "efficient_ad", "padim")):
        """Escolhe o modelo de anomalia mais forte que realmente tenha peso salvo (model.ckpt)."""
        for algo in prefer:
            run = self.anomaly_run(algo)
            if run.exists() and any(run.rglob("model.ckpt")):
                return algo, run
        return None, None


NONE = Judge("none", "")

# Chave = nome EXATO da classe no detector (dataset.yaml).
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
    # localizados, sem juiz de defeito:
    "yoke": NONE, "spacer": NONE, "stockbridge damper": NONE, "spiral damper": NONE,
    "tower id plate": NONE, "sphere": NONE,
}


def judge_for(detector_class: str) -> Judge:
    return ROUTING.get(detector_class, NONE)
