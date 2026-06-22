# Missing-cap classifier models (glass insulator)

## Switch model (simple)
```
python -m src.gui.app --model FT1        # recommended default (catches defects)
python -m src.gui.app --model ft3        # high precision / blind to V defects
python -m src.gui.app --model baseline   
python -m src.gui.app --model current      # whatever is in best.pt (default)
```
Restart the app with the desired `--model` and compare. Without `--model`, it uses `current`.

## Available models (`--model <name>`)
| name | checkpoint | training |
|---|---|---|
| `current` | `glass-insulator_efficientnet_b0/best.pt` | the active one (default) |
| `FT1` | `glass-insulator_efficientnet_b0_ft/best.pt` | base + crops from the first 44 photos · high recall, many FP in V |
| `FT2` | `glass-insulator_efficientnet_b0_ft2/best.pt` | intermediate attempt (reverted) |
| `ft3` | `glass-insulator_efficientnet_b0_ft3/best.pt` | base + 4406 V from the 460 · few FP, blind to V defects |
| `prodaug` | `glass-insulator_efficientnet_b0_prodaug/best.pt` | synthetic augmentation (regressed) |
| `baseline` | `glass-insulator_efficientnet_b0/best.pt.baseline` | base only (690 vertical missing-cap) |

## Where it lives in the code
- **Name→checkpoint registry:** `GLASS_MODELS` in [`src/gui/app.py`](src/gui/app.py) (right after `DET_SCALES`).
- **Argparse `--model`:** `main()` in [`src/gui/app.py`](src/gui/app.py) — calls `routing.set_classifier_ckpt("glass-insulator", ckpt)`.
- **Override applied:** [`src/pipeline/routing.py`](src/pipeline/routing.py) — `set_classifier_ckpt()` + `_CKPT_OVERRIDE`, read in `Judge.classifier_ckpt()`.
- **Default path (no override):** `RUNS_DIR/classifier/{model}_{arch}/best.pt`.
- **Actual loading:** `Judges.judge()` in [`src/pipeline/run.py`](src/pipeline/run.py) → `load_classifier()` (`torch.load`) in [`src/classifier/predict.py`](src/classifier/predict.py). ⚠️ the model is cached per process — switching requires a restart.

## Honest summary (Jun/2026)
- **FT1** errs "high" (over-alarms on healthy V) but doesn't miss a detected defect → recommended under the "better FP than FN" principle.
- **ft3** errs "low" (doesn't invent defects, but goes blind on V).
- The durable fix is **more real defect photos** (V and vertical, drone framing). See `GUIA_COLETA.md`.
