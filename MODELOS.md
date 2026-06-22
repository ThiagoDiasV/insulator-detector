# Modelos do classificador de disco-faltando (glass insulator)

## Trocar de modelo (simples)
```
python -m src.gui.app --model FT1        # padrão recomendado (pega defeitos)
python -m src.gui.app --model ft3        # alta precisão / cego pra defeito em V
python -m src.gui.app --model baseline   
python -m src.gui.app --model atual      # o que estiver no best.pt (default)
```
Reinicie o app com o `--model` desejado e compare. Sem `--model`, usa `atual`.

## Modelos disponíveis (`--model <nome>`)
| nome | checkpoint | treino |
|---|---|---|
| `atual` | `glass-insulator_efficientnet_b0/best.pt` | o vigente (default) |
| `FT1` | `glass-insulator_efficientnet_b0_ft/best.pt` | base + recortes das 44 primeiras fotos · recall alto, muitos FP em V |
| `FT2` | `glass-insulator_efficientnet_b0_ft2/best.pt` | tentativa intermediária (revertida) |
| `ft3` | `glass-insulator_efficientnet_b0_ft3/best.pt` | base + 4406 V das 460 · poucos FP, cego pra defeito em V |
| `prodaug` | `glass-insulator_efficientnet_b0_prodaug/best.pt` | augmentation sintética (regrediu) |
| `baseline` | `glass-insulator_efficientnet_b0/best.pt.baseline` | só a base (690 missing-cap verticais) |

## Onde está no código
- **Registro nome→checkpoint:** `GLASS_MODELS` em [`src/gui/app.py`](src/gui/app.py) (logo após `DET_SCALES`).
- **Argparse `--model`:** `main()` em [`src/gui/app.py`](src/gui/app.py) — chama `routing.set_classifier_ckpt("glass-insulator", ckpt)`.
- **Override aplicado:** [`src/pipeline/routing.py`](src/pipeline/routing.py) — `set_classifier_ckpt()` + `_CKPT_OVERRIDE`, lido em `Judge.classifier_ckpt()`.
- **Caminho default (sem override):** `RUNS_DIR/classifier/{model}_{arch}/best.pt`.
- **Carregamento real:** `Judges.judge()` em [`src/pipeline/run.py`](src/pipeline/run.py) → `load_classifier()` (`torch.load`) em [`src/classifier/predict.py`](src/classifier/predict.py). ⚠️ o modelo é cacheado por processo — trocar exige reiniciar.

## Resumo honesto (jun/2026)
- **FT1** erra "pra mais" (grita demais em V saudável) mas não perde defeito detectado → recomendado pelo "melhor FP que FN".
- **ft3** erra "pra menos" (não inventa defeito, mas fica cego em V).
- O conserto durável é **mais foto real de defeito** (V e vertical, enquadramento de drone). Ver `GUIA_COLETA.md`.
