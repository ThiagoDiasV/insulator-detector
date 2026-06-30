# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec — one-folder Windows bundle of the insulator-inspection desktop app.

Build (from the repo root, inside the venv):
    .venv\\Scripts\\python.exe -m PyInstaller InsulatorInspection.spec --noconfirm

Output: dist\\InsulatorInspection\\InsulatorInspection.exe (+ _internal\\ ). Zip that folder
to ship it. CUDA (cu121) torch is bundled; the anomaly stack (anomalib/lightning) is excluded
because the shipped models only cover the glass missing-cap / missing-disc path.
"""
from PyInstaller.utils.hooks import collect_all, copy_metadata

datas, binaries, hiddenimports = [], [], []

# Packages that load data files / dynamic submodules at runtime (Gradio frontend, YOLO assets...).
for _pkg in ["gradio", "gradio_client", "safehttpx", "groovy",
             "ultralytics", "ultralytics_thop", "timm"]:
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hiddenimports += _h

# Runtime metadata some libraries query via importlib.metadata.
for _pkg in ["gradio", "gradio_client", "safehttpx", "groovy", "torch",
             "timm", "ultralytics", "numpy", "tqdm"]:
    try:
        datas += copy_metadata(_pkg)
    except Exception:
        pass

# Production weights -> bundled into _internal\\models, read at runtime via MODELS_DIR.
datas += [
    ("models/detector.pt", "models"),
    ("models/glass-insulator_efficientnet_b0.pt", "models"),
    # rust classifiers (metal hardware) — used by the UI 'Rust' toggle
    ("models/vari-grip_efficientnet_b0.pt", "models"),
    ("models/yoke-suspension_efficientnet_b0.pt", "models"),
    ("models/lightning-rod-suspension_efficientnet_b0.pt", "models"),
    ("models/polymer-insulator-upper-shackle_efficientnet_b0.pt", "models"),
]

# The anomaly stack is intentionally left out (lazy-imported, never hit in this build).
excludes = [
    "anomalib", "lightning", "pytorch_lightning", "lightning_fabric",
    "lightning_utilities", "jsonargparse", "wandb", "tensorboard", "tensorboardX",
    "FrEIA", "open_clip", "comet_ml", "mlflow",
    # native window now uses Edge/Chrome --app mode; drop the pywebview/.NET stack entirely
    "webview", "pythonnet", "clr", "clr_loader", "bottle", "proxy_tools",
]

a = Analysis(
    ["desktop.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="InsulatorInspection",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # windowed ship: no console window (stdout/stderr go to app.log next to the exe).
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="InsulatorInspection",
)
