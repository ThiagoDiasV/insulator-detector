# Production model weights (Git LFS)

Curated copies of the two weights the app runs in production, versioned via **Git LFS** so a fresh
clone is runnable out of the box (the `runs/` training tree is git-ignored and not distributed).

| file | model | role |
|---|---|---|
| `detector.pt` | YOLO11n | locates insulator chains (multi-scale + tiled detection) |
| `glass-insulator_efficientnet_b0.pt` | EfficientNet-B0 | judges glass insulators for missing-cap (FT1) |

**Resolution:** the code prefers these files (`MODELS_DIR`, default `./models`) and falls back to the
`runs/` checkpoints on a dev machine that still has them. The detector also honors `DETECTOR_WEIGHTS`.

**Updating after a retrain:** copy the new `best.pt` over the file here and commit — LFS versions it.
```
cp runs/detector/<run>/weights/best.pt              models/detector.pt
cp runs/classifier/glass-insulator_efficientnet_b0/best.pt  models/glass-insulator_efficientnet_b0.pt
```
