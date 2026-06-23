# Tests

Real, behavior-pinning tests for the insulator-inspection app. **No mocks** — the real detector +
classifier (`models/*.pt`) run on small real fixture images; CSV/IO tests use real temp files.
Inference is forced onto **CPU** and RNGs are seeded (`conftest.py`) so results are deterministic
run-to-run — the whole point is to catch *behavior* regressions like the missing-disc one, where
defects silently flipped to "OK" between two runs.

## Running

```bash
# fast loop for TDD (skips the real-model inference tests) — seconds
python -m pytest -m "not slow"

# everything, with the 90% coverage gate (real models, ~minutes on CPU)
python -m pytest --cov --cov-report=term-missing
```

Run from the repo root (`C:\insulator-detector`) so coverage paths resolve.

## Layout

- `conftest.py` — CPU/determinism setup, session model fixtures (`app_module`, `det`, `judges`), `img(stem)`.
- `fixtures/` — committed small real images (`defect_vchain`, `defect_vstring`, `healthy_chain`, `tower_defect`) + curated CSVs. Rebuild with `fixtures/_build_fixtures.py` (needs D:\ Real Data); it prints each fixture's p_defect so you can confirm the signal before committing.
- `unit/` — pure logic (geometry, merging, p_defect, routing, metrics, calibration, splits, datasets, report, script helpers, config).
- `io/` — CSV/filesystem behavior on temp dirs (review save/load, feedback, export_defects, metrics).
- `integration/` — real-model pipeline + the **regression guard** (`test_regression_defects.py`), marked `slow`.

## Coverage scope

`fail_under = 90` measured on product code. The four model-**training** entrypoints
(`classifier/train.py`, `classifier/calibrate.py`, `anomaly/train.py`, `detector/train.py`) are
omitted in `pyproject.toml` with the reason: they need a GPU + the multi-GB D:\ datasets + hours,
so there is no honest way to unit-test them.

## TDD going forward

New feature/fix → write the failing test first (red), implement (green), refactor. Put pure logic
in `unit/`, anything touching the models in `integration/` (mark `slow`). If a bug is found in the
field, add a fixture + a test that reproduces it before fixing.
