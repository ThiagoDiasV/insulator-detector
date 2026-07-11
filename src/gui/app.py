"""Graphical interface (Gradio) for inspecting insulator strings.

UX for a non-ML user (an electrical engineer): they upload the photo of the string and see,
in plain language, whether there is a defect (missing cap, missing disc). The models run
"under the hood": the detector locates the components -> merges overlapping boxes -> each component
is assessed by a defect checker. Technical controls live in the "Advanced" panel.

Usage:
    python -m src.gui.app                   # CPU, http://127.0.0.1:7860
    $env:DETECTOR_WEIGHTS="...best.pt"      # pin a specific detector model
    $env:GUI_DEVICE=0                        # use the GPU
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.common.config import DET_VAL_IMAGES, MODELS_DIR, RUNS_DIR
from src.pipeline.routing import ROUTING, Judge, judge_for
from src.pipeline.run import Judges

DEVICE = os.environ.get("GUI_DEVICE", "cpu")
PORT = int(os.environ.get("GUI_PORT", "7860"))
CONF_DEFAULT = float(os.environ.get("CONF_DEFAULT", "0.10"))        # HIGH-RECALL deploy: low conf boxes every insulator (more false positives, never miss one)
ALARM_THRESHOLD = float(os.environ.get("ALARM_THRESHOLD", "0.15"))  # flag a defect at low p_defect (recall-favoring; raise toward 0.5 for fewer false alarms)
DET_IMGSZ = int(os.environ.get("DET_IMGSZ", "1280"))  # 1280 catches the defects more consistently (1536 made defects disappear)
DET_SCALES = tuple(int(s) for s in os.environ.get("DET_SCALES", "1280,2048").split(","))  # multi-scale detection (the same insulator disappears at a single scale)

# SAHI-style TILED detection — recovers chains the full-frame pass NEVER boxes. Vertical suspension
# chains (small-in-frame against busy dark tower steel) don't fire at any single full-frame scale/conf;
# native-res local tiles fix it. Measured on Real Data: prod boxes 0 chains on 8000px photos that
# clearly contain 2-4 -> silently passed. Tiling recovers them at ~14 passes/photo (use a GPU).
DET_TILED = os.environ.get("DET_TILED", "1") != "0"
DET_TILE = int(os.environ.get("DET_TILE", "1536"))                  # tile side (px) on the capped full-res image
DET_TILE_OVERLAP = float(os.environ.get("DET_TILE_OVERLAP", "0.30"))
DET_TILE_IMGSZ = int(os.environ.get("DET_TILE_IMGSZ", "1536"))
DET_TILE_CONF = float(os.environ.get("DET_TILE_CONF", "0.05"))      # low: the classifier filters non-insulator crops downstream
DET_TILE_MAXSIDE = int(os.environ.get("DET_TILE_MAXSIDE", "4096"))  # cap full-res so the tile grid stays bounded

# Rust hardware (clamps/shackles) is TINY in a wide drone shot -> a dedicated, more aggressive tile pass
# (full-res, finer tiles) runs ONLY when rust is being analyzed; the glass pass keeps its validated knobs.
RUST_TILE = int(os.environ.get("RUST_TILE", "1280"))
RUST_TILE_CONF = float(os.environ.get("RUST_TILE_CONF", "0.10"))
RUST_TILE_MAXSIDE = int(os.environ.get("RUST_TILE_MAXSIDE", "8192"))

# DEDICATED rust DETECTOR (yolo11s, single class "rust") — a SECOND model that localizes rust directly
# on the full photo, in parallel with the 18-class insulator detector (which it never touches). The
# detection IS the verdict (no downstream classifier). RUST_DET_CONF is the UI "Rust sensitivity" slider.
RUST_DETECTOR_CLASS = "rust"
RUST_DET_CONF = float(os.environ.get("RUST_DET_CONF", "0.5"))   # v2 detector: confianca comprimida -> deploy ~0.5 (abaixo disso e ruidoso)
ONLY_DEFECTS = os.environ.get("ONLY_DEFECTS", "1") != "0"       # so mostrar defeito + ferrugem; esconder componentes OK/localizados


def _best_device() -> str:
    """Detection default: GPU if present (tiled detection is ~14 passes/photo — too slow on CPU)."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return DEVICE


DET_DEVICE = os.environ.get("DET_DEVICE") or _best_device()  # detector device (classifier still uses GUI_DEVICE)

# Only these detector classes are analyzed AND drawn — everything else (shackles, dampers, yokes,
# lightning-rod hardware, spacer, sphere, plate) is dropped so the view stays focused on the insulators.
# Override: ANALYSIS_CLASSES="glass insulator" for glass-only, or ANALYSIS_CLASSES="" to show every component.
ANALYSIS_CLASSES = {c.strip() for c in os.environ.get(
    "ANALYSIS_CLASSES", "glass insulator, polymer insulator").split(",") if c.strip()}

# Tiling exists to recover small-in-frame GLASS chains. Other classes (esp. polymer insulator) are
# large and detected fine in the full-frame pass; on a glass V-string the tiles mislabel disc-stack
# fragments as "polymer" — measured: tiles produced 39 of 43 polymer boxes (91% false). So the tile
# pass contributes ONLY these classes (empty = all classes, the old flooding behavior).
TILE_CLASSES = {c.strip() for c in os.environ.get("TILE_CLASSES", "glass insulator").split(",") if c.strip()}

# Per-class detection-confidence FLOOR, applied after merge. Glass stays lenient (high recall — never
# miss a glass defect); polymer is raised to suppress residual low-confidence false detections.
CLASS_MIN_CONF = {"polymer insulator": float(os.environ.get("POLYMER_MIN_CONF", "0.20"))}

# UI detector toggles -> the YOLO classes each one analyzes. Insulators = glass/polymer strings
# (missing cap / disc). Rust = the metal-hardware components whose classifier has a 'rust' class.
INSULATOR_CLASSES = {"glass insulator", "polymer insulator"}
RUST_CLASSES = {"vari-grip", "yoke suspension", "lightning rod suspension",
                "polymer insulator upper shackle"}


def _classes_for_toggles(insulators: bool, rust: bool) -> set:
    """Map the two UI toggles to the set of detector classes to analyze (union when both on).

    Rust ON pulls in BOTH the legacy hardware classes (RUST_CLASSES, judged by their rust classifier)
    AND the sentinel RUST_DETECTOR_CLASS ("rust"), which switches on the dedicated rust detector overlay.
    """
    classes = set()
    if insulators:
        classes |= INSULATOR_CLASSES
    if rust:
        classes |= RUST_CLASSES
        classes.add(RUST_DETECTOR_CLASS)
    return classes

# Missing-cap classifier models, for --model (A/B). 'current' = the active best.pt.
_CLS_DIR = RUNS_DIR / "classifier"
_GLASS_PACKAGED = MODELS_DIR / "glass-insulator_efficientnet_b0.pt"   # versioned production copy (Git LFS)
GLASS_MODELS = {
    "current":  _GLASS_PACKAGED if _GLASS_PACKAGED.exists() else _CLS_DIR / "glass-insulator_efficientnet_b0" / "best.pt",
    "FT1":      _CLS_DIR / "glass-insulator_efficientnet_b0_ft" / "best.pt",
    "FT2":      _CLS_DIR / "glass-insulator_efficientnet_b0_ft2" / "best.pt",
    "ft3":      _CLS_DIR / "glass-insulator_efficientnet_b0_ft3" / "best.pt",
    "prodaug":  _CLS_DIR / "glass-insulator_efficientnet_b0_prodaug" / "best.pt",
    "baseline": _CLS_DIR / "glass-insulator_efficientnet_b0" / "best.pt.baseline",
}

# Colors (RGB)
COLOR_DEFECT = (220, 40, 40)   # red: defect
COLOR_OK = (40, 175, 75)       # green: no defect
COLOR_NONE = (140, 140, 140)   # gray: located / not checked
COLOR_RUST = (230, 120, 20)    # orange: rust (dedicated detector) — visually distinct from red defect

# Engineer feedback (defects the model MISSED) -> collected for retraining
FEEDBACK_CSV = RUNS_DIR / "feedback.csv"
FEEDBACK_DIR = RUNS_DIR / "feedback_images"
FEEDBACK_COLS = ["file", "model_said", "engineer_says", "defect_types", "note"]

# Labels shown to the user (English). Adjustable per the team's terminology.
DEFECT_LABELS = {"rust": "rust", "missing-cap": "missing cap", "bird-nest": "bird nest"}
COMPONENT_LABELS = {
    "glass insulator": "glass insulator",
    "polymer insulator": "polymer insulator",
    "spacer": "spacer",
    "stockbridge damper": "Stockbridge damper",
    "spiral damper": "spiral damper",
    "sphere": "marker sphere",
    "tower id plate": "tower ID plate",
    "yoke": "yoke",
    "yoke suspension": "yoke suspension",
    "vari-grip": "vari-grip",
    "lightning rod suspension": "lightning rod suspension",
    "lightning rod shackle": "lightning rod shackle",
    "polymer insulator lower shackle": "polymer insulator lower shackle",
    "polymer insulator upper shackle": "polymer insulator upper shackle",
    "polymer insulator tower shackle": "polymer insulator tower shackle",
    "glass insulator big shackle": "glass insulator big shackle",
    "glass insulator small shackle": "glass insulator small shackle",
    "glass insulator tower shackle": "glass insulator tower shackle",
}


def comp_label(name: str) -> str:
    return COMPONENT_LABELS.get(name, name)


# --------------------------------------------------------------------------- model
def resolve_detector_weights() -> Path | None:
    """Detector model: uses DETECTOR_WEIGHTS if set, otherwise the most recent best.pt."""
    env = os.environ.get("DETECTOR_WEIGHTS")
    if env and Path(env).exists():
        return Path(env)
    packaged = MODELS_DIR / "detector.pt"      # versioned production copy (Git LFS); preferred over runs/
    if packaged.exists():
        return packaged
    cands = sorted(RUNS_DIR.glob("detector/*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def resolve_rust_detector_weights() -> Path | None:
    """Dedicated rust detector: RUST_DETECTOR_WEIGHTS if set, else models/rust_detector.pt, else newest run."""
    env = os.environ.get("RUST_DETECTOR_WEIGHTS")
    if env and Path(env).exists():
        return Path(env)
    packaged = MODELS_DIR / "rust_detector.pt"      # versioned production copy (Git LFS); preferred over runs/
    if packaged.exists():
        return packaged
    cands = sorted(RUNS_DIR.glob("rust*/**/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


class Detector:
    def __init__(self, weights: Path, device: str):
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.device = device
        self.model = YOLO(str(weights))

    def predict(self, image: Image.Image, conf: float):
        isz = DET_IMGSZ if max(image.size) > 3000 else 1280  # photos are downscaled to 2560 first -> always 1280 (prioritizes catching the defect)
        return self.model.predict(image, conf=conf, device=self.device, imgsz=isz, verbose=False)[0]

    def detect(self, image: Image.Image, conf: float):
        """MULTI-SCALE detection -> union of the raw boxes (cls, conf, xyxy).

        The detector was trained at imgsz 640 on tight crops, so it is hypersensitive to
        scale in drone panoramas: the SAME insulator shows up at different resolutions
        depending on the frame (e.g.: DJI_0317 only at 1536/2048; DJI_0319 at 1280/2048). Running at
        {1280, 2048} and merging recovers detections that a single resolution misses; the classifier
        (robust after fine-tuning) filters the candidates.
        """
        scales = DET_SCALES if max(image.size) >= 2000 else (1280,)
        raw = []
        for isz in scales:
            res = self.model.predict(image, conf=conf, device=self.device, imgsz=isz, verbose=False)[0]
            names = res.names
            raw.extend((names[int(b.cls)], float(b.conf), [float(v) for v in b.xyxy[0].tolist()])
                       for b in res.boxes)
        return raw

    def tile_detect(self, full: Image.Image, target_wh, conf: float, tile_classes=None,
                    tile=None, maxside=None, imgsz=None):
        """SAHI-style: detect on overlapping NATIVE-RES tiles of the full image; boxes are returned in
        TARGET (analysis-canvas) coordinates so they union cleanly with detect()'s full-frame boxes.

        Why: a small-in-frame component (a vertical string OR a tiny rusty fitting deep in a drone
        panorama) is never boxed by the full-frame pass at any scale/conf. In a native-res tile it FILLS
        the frame and the detector fires. `tile_classes` picks which classes the tiles keep (glass always;
        the rust hardware too when rust is being analyzed). Cost ≈ (grid + 1) passes.
        """
        tcs = TILE_CLASSES if tile_classes is None else tile_classes
        tile = DET_TILE if tile is None else tile
        maxside = DET_TILE_MAXSIDE if maxside is None else maxside
        imgsz = DET_TILE_IMGSZ if imgsz is None else imgsz
        work = full
        if max(full.size) > maxside:
            work = full.copy(); work.thumbnail((maxside, maxside))
        W, H = work.size
        sx, sy = target_wh[0] / W, target_wh[1] / H        # map capped-full-res coords -> analysis canvas
        step = max(1, int(tile * (1 - DET_TILE_OVERLAP)))
        xs = sorted({*range(0, max(1, W - tile) + 1, step), max(0, W - tile)})
        ys = sorted({*range(0, max(1, H - tile) + 1, step), max(0, H - tile)})
        raw = []
        for y0 in ys:
            for x0 in xs:
                crop = work.crop((x0, y0, min(x0 + tile, W), min(y0 + tile, H)))
                res = self.model.predict(crop, conf=conf, device=self.device, imgsz=imgsz, verbose=False)[0]
                names = res.names
                for b in res.boxes:
                    cls = names[int(b.cls)]
                    if tcs and cls not in tcs:        # keep only the classes worth tiling (glass + active rust hardware)
                        continue
                    x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                    raw.append((cls, float(b.conf),
                                [(x1 + x0) * sx, (y1 + y0) * sy, (x2 + x0) * sx, (y2 + y0) * sy]))
        return raw


# Global state (loaded once)
_WEIGHTS = resolve_detector_weights()
_RUST_WEIGHTS = resolve_rust_detector_weights()
# info-only commands (--help/--list-models) don't need the detector -> fast response
_CLI_INFO = any(a in ("--list-models", "--help", "-h") for a in sys.argv)
DET: Detector | None = None if _CLI_INFO else (Detector(_WEIGHTS, DET_DEVICE) if _WEIGHTS else None)
# Second, independent model for rust. None if its weight isn't installed -> the rust overlay silently
# no-ops and the insulator pipeline is unaffected.
RUST_DET: Detector | None = None if _CLI_INFO else (Detector(_RUST_WEIGHTS, DET_DEVICE) if _RUST_WEIGHTS else None)
JUDGES = Judges(dev=DEVICE)


def judges_status() -> str:
    """Technical banner (only in the Advanced panel)."""
    have_clf, have_ano, pending = [], [], []
    for det_class, j in ROUTING.items():
        if j.kind == "classifier":
            (have_clf if j.classifier_ckpt().exists() else pending).append(det_class)
        elif j.kind == "anomaly":
            algo, run = j.best_anomaly()
            (have_ano.append(f"{det_class} [{algo}]") if run is not None else pending.append(det_class))
    parts = [f"**Detector:** `{_WEIGHTS}`" if _WEIGHTS else "⚠️ Detector missing."]
    if have_clf:
        parts.append(f"Active checkers: {', '.join(sorted(have_clf))}")
    if have_ano:
        parts.append(f"Active anomaly: {', '.join(sorted(have_ano))}")
    if pending:
        parts.append(f"Pending ({len(pending)}): {', '.join(sorted(pending)[:4])}…")
    return "  \n".join(parts)


# ------------------------------------------------------------------- status/annotation
def _p_defect(det: dict) -> float:
    """Probability the component is defective = 1 - p(good) (exact when the softmax vector exists)."""
    pr = det.get("probs")
    if isinstance(pr, dict) and pr:
        return 1.0 - float(pr.get("good", 0.0))
    c = det.get("confidence")
    return float(c) if det.get("defect") and c is not None else 0.0


def user_status(det: dict) -> tuple[tuple[int, int, int], str, bool]:
    """Plain-language status -> (color, text, is_problem). Recall-favoring: alarms at p_defect >= ALARM_THRESHOLD."""
    j = det.get("judge")
    if j == "rust":                        # dedicated rust detector: the detection itself IS the finding
        return COLOR_RUST, f"RUST ({det.get('det_conf', 0.0):.0%})", True
    if j == "classifier":
        if det.get("status"):
            return COLOR_NONE, "not checked", False
        p = _p_defect(det)
        if p >= ALARM_THRESHOLD:
            pr = det.get("probs") or {}
            label = max((k for k in pr if k != "good"), key=lambda k: pr[k], default=det.get("label", "")) if pr else det.get("label", "")
            lab = DEFECT_LABELS.get(label, label)
            return COLOR_DEFECT, f"DEFECT: {lab} ({p:.0%})", True
        return COLOR_OK, "OK", False
    if j == "anomaly":
        # the anomaly score is not calibrated -> does not raise an alarm for the everyday user
        if det.get("status"):
            return COLOR_NONE, "not checked", False
        return COLOR_OK, "OK", False
    return COLOR_NONE, "located", False


def _row_status(det: dict) -> str:
    _, st, problem = user_status(det)
    if det.get("judge") == "rust":
        return "🟠 " + st
    if problem:
        return "🔴 " + st
    if st == "OK":
        return "✅ OK"
    if st == "located":
        return "⬜ located"
    return "➖ " + st


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _label_x(x1: float, tw: int, w: int) -> int:
    """Left-x for a label so the WHOLE label stays inside the image [0, w] — a box near the right edge
    would otherwise draw its text off-canvas (e.g. '... — DEFECT: rust (85%)' cut off)."""
    return int(max(0, min(x1, w - tw - 6)))


def draw(image: Image.Image, dets: list[dict]) -> Image.Image:
    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    thick = max(2, round(min(w, h) / 320))
    font = _font(max(14, round(min(w, h) / 42)))
    for det in dets:
        x1, y1, x2, y2 = det["bbox"]
        color, st, _ = user_status(det)
        d.rectangle([x1, y1, x2, y2], outline=color, width=thick)
        label = f"{comp_label(det['component'])} — {st}"
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 5)
        tx = _label_x(x1, tw, w)          # keep the whole label inside the image (no cut-off at edges)
        d.rectangle([tx, ty, tx + tw + 6, ty + th + 5], fill=color)
        d.text((tx + 3, ty + 1), label, fill=(255, 255, 255), font=font)
    return img


# -------------------------------------------------------------------------- analysis
# Rule by SCALE (px): large=wide photo->zoom; small+fills frame=training->base; tiny=no false alarm.
_BASE_PAD = 0.2      # crop at training scale -> larger margin (preserves the ~70% base)
_ZOOM_PAD = 0.05     # wide photo -> small margin (does not dilute the defect)
_FRAC_TINY = 0.04    # insulator < 4% of the image = tiny/distant -> assess without generating a false positive


def _pad_box(xy, W, H, m):
    x1, y1, x2, y2 = xy
    bw, bh = x2 - x1, y2 - y1
    return [max(0, x1 - m * bw), max(0, y1 - m * bh), min(W, x2 + m * bw), min(H, y2 + m * bh)]


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _merge_same_class(items):
    """Merges overlapping boxes of the SAME component (e.g.: an insulator string detected in pieces)."""
    from collections import defaultdict
    by = defaultdict(list)
    for cls, conf, xy in items:
        by[cls].append([conf, list(xy)])
    out = []
    for cls, lst in by.items():
        clusters = []
        for conf, xy in lst:
            for c in clusters:
                if _overlap(c[1], xy):
                    c[0] = max(c[0], conf)
                    c[1] = [min(c[1][0], xy[0]), min(c[1][1], xy[1]), max(c[1][2], xy[2]), max(c[1][3], xy[3])]
                    break
            else:
                clusters.append([conf, list(xy)])
        changed = True
        while changed:
            changed = False
            for i in range(len(clusters)):
                for k in range(i + 1, len(clusters)):
                    if _overlap(clusters[i][1], clusters[k][1]):
                        a, b = clusters[i][1], clusters[k][1]
                        clusters[i][0] = max(clusters[i][0], clusters[k][0])
                        clusters[i][1] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        clusters.pop(k); changed = True; break
                if changed: break
        out.extend((cls, c[0], c[1]) for c in clusters)
    return out


_TILE_MIN = 450  # tile medium/large ones (finds missing cap); tiny ones not (avoids false positive)


def _tiles(crop, fracs=((0.5, 0.25), (0.34, 0.17))):
    """Generates overlapping segments of the crop (to give resolution to each cap)."""
    w, h = crop.size
    out = []
    for frac, sfrac in fracs:
        tw, th = max(1, int(w * frac)), max(1, int(h * frac))
        sx, sy = max(1, int(w * sfrac)), max(1, int(h * sfrac))
        y = 0
        while True:
            x = 0
            while True:
                out.append(crop.crop((x, y, min(x + tw, w), min(y + th, h))))
                if x + tw >= w:
                    break
                x += sx
            if y + th >= h:
                break
            y += sy
    return out


def _judge_component(cls, xy, img, W, H):
    """Adaptive: a crop that FILLS the frame (training) uses the base; a WIDE photo applies zoom (tiling).

    Preserves the training-data performance as a base, and only "zooms in" when the insulator is small
    in the frame (a wide drone photo) — where the fault needs to be magnified to show up.
    """
    if cls != "glass insulator":
        return JUDGES.judge(cls, img.crop(tuple(_pad_box(xy, W, H, _BASE_PAD))))
    bw, bh = xy[2] - xy[0], xy[3] - xy[1]
    # V-string / balanced bbox (BOTH dims large) -> tile: a localized missing-CAP shows up in a tile,
    # and judging the whole V-string at once FALSE-ALARMS (its geometry is out of the training distn).
    if min(bw, bh) >= _TILE_MIN:
        crop = img.crop(tuple(_pad_box(xy, W, H, _ZOOM_PAD)))
        verdicts = [JUDGES.judge(cls, t) for t in _tiles(crop)]
        verdicts.append(JUDGES.judge(cls, crop))
        return max(verdicts, key=_p_defect)   # most-defective tile wins (recall-favoring)
    # THIN straight chain (a vertical suspension string is narrow) -> judge the WHOLE chain at training
    # scale (BASE pad). A missing-DISC makes the whole chain read defective here, and this is the ONLY
    # view that catches a missing bottom/end disc — zoom/tiling dilutes it away (regression seen on
    # T28/DJI_0578, where the old tiny->zoom downgrade returned p=0). High-recall: never downgrade.
    return JUDGES.judge(cls, img.crop(tuple(_pad_box(xy, W, H, _BASE_PAD))))


def _detect_rust(src: Image.Image, pil: Image.Image, W: int, H: int) -> list[dict]:
    """Dedicated rust DETECTOR overlay: run the second model on the full photo (+ full-res tiles for the
    tiny fittings) and return rust det dicts in analysis-canvas coords. The detection IS the verdict —
    no classifier. Returns [] when the rust weight isn't installed (RUST_DET is None)."""
    if RUST_DET is None:
        return []
    conf = RUST_DET_CONF
    raw = RUST_DET.detect(pil, conf)
    if DET_TILED:                                   # rust is tiny in wide shots -> aggressive full-res tiles
        raw += RUST_DET.tile_detect(src, (W, H), max(0.05, conf * 0.6), {RUST_DETECTOR_CLASS},
                                    tile=RUST_TILE, maxside=RUST_TILE_MAXSIDE, imgsz=RUST_TILE)
    merged = _merge_same_class(raw)
    merged = [m for m in merged if m[0] == RUST_DETECTOR_CLASS and m[1] >= conf]
    return [{"component": RUST_DETECTOR_CLASS, "det_conf": c, "bbox": [round(v, 1) for v in xy],
             "judge": "rust"} for _, c, xy in merged]


def _visible_dets(dets: list[dict], only_defects: bool) -> list[dict]:
    """When only_defects is on, keep only the PROBLEMS (insulator defect or rust) — hides the OK/located
    components so the annotated image + table show just what needs attention."""
    return [d for d in dets if user_status(d)[2]] if only_defects else list(dets)


def analyze(image: Image.Image | None, conf: float = CONF_DEFAULT, classes: set | None = None):
    """Core GUI function. Returns (annotated image, table rows, summary).

    `classes` = the detector classes to analyze (from the UI toggles); None -> the env default."""
    if image is None:
        return None, [], "Upload a photo and click **Analyze**."
    if DET is None:
        return image, [], "⚠️ Detection model not found on this machine."
    try:
        pil = image.convert("RGB")
        src = pil  # keep the FULL-RES source for tiling (the 2560 downscale hides small-in-frame chains)
        if max(pil.size) > 2560:  # downscale a wide photo -> a single photo like the batch (makes the checker catch the V's defect)
            pil = pil.copy(); pil.thumbnail((2560, 2560))
        W, H = pil.size
        active = ANALYSIS_CLASSES if classes is None else classes   # UI toggles pass the active set
        raw = DET.detect(pil, float(conf))  # multi-scale (finds insulators a single resolution misses)
        if DET_TILED:
            raw += DET.tile_detect(src, (W, H), DET_TILE_CONF)       # glass chains (validated tiling params)
            rust_active = set(active) & RUST_CLASSES
            if rust_active:                                         # rust hardware is tiny -> aggressive full-res tiles
                raw += DET.tile_detect(src, (W, H), RUST_TILE_CONF, rust_active,
                                       tile=RUST_TILE, maxside=RUST_TILE_MAXSIDE, imgsz=RUST_TILE)
        merged = _merge_same_class(raw)
        if active:                          # analyze only the selected classes (insulators / rust)
            merged = [m for m in merged if m[0] in active]
        merged = [m for m in merged if m[1] >= CLASS_MIN_CONF.get(m[0], 0.0)]  # per-class conf floor (polymer precision)

        # dedicated rust detector overlay — independent of insulator detection (runs even with no insulator)
        rust_dets = _detect_rust(src, pil, W, H) if RUST_DETECTOR_CLASS in active else []

        if not merged and not rust_dets:
            # the detector located no component -> does NOT invent a defect on the whole image
            # (it used to false-alarm on landscape/distant tower, e.g. DJI_0566). Reports honestly.
            summary = ("## ⚠️ No insulator clearly located\n"
                       "Couldn't locate components in this photo (probably **too far / "
                       "panoramic**). **Not assessed** — review manually.  \n"
                       "💡 Tip: frame the **insulator string** closer.")
            return pil, [], summary

        dets, n_def = [], 0
        for cls, conf_, xy in merged:
            try:
                verdict = _judge_component(cls, xy, pil, W, H)
            except Exception as e:
                verdict = {"judge": judge_for(cls).kind, "status": f"erro ({type(e).__name__})"}
            det = {"component": cls, "det_conf": conf_, "bbox": [round(v, 1) for v in xy], **verdict}
            dets.append(det)
            n_def += user_status(det)[2]
        dets.extend(rust_dets)                        # rust overlay (orange)
        n_rust = len(rust_dets)
        # ONLY_DEFECTS: draw/report just the problems (defect + rust); hide OK/located components
        show = _visible_dets(dets, ONLY_DEFECTS)
        rows = [[comp_label(d["component"]), _row_status(d), f"{d.get('det_conf', 0):.0%}"] for d in show]
        annotated = draw(pil, show)
        if n_def or n_rust:
            bits = []
            if n_def:
                bits.append(f"🔴 {n_def} insulator defect(s)")
            if n_rust:
                bits.append(f"🟠 {n_rust} rust spot(s)")
            summary = (f"## {' · '.join(bits)} found\n"
                       f"across {len(dets)} component(s) analyzed. Red = defect · Orange = rust.")
        else:
            summary = (f"## ✅ No defects found\n"
                       f"{len(dets)} component(s) analyzed — all OK.")
        return annotated, rows, summary
    except Exception:
        traceback.print_exc()
        return image, [], "❌ Couldn't analyze this image. Try another photo."


def reload_model():
    global _WEIGHTS, DET, _RUST_WEIGHTS, RUST_DET
    _WEIGHTS = resolve_detector_weights()
    DET = Detector(_WEIGHTS, DET_DEVICE) if _WEIGHTS else None
    _RUST_WEIGHTS = resolve_rust_detector_weights()
    RUST_DET = Detector(_RUST_WEIGHTS, DET_DEVICE) if _RUST_WEIGHTS else None
    return judges_status()


def _list_images(folder: str) -> list[str]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif")
    p = Path(folder)
    if not p.is_dir():
        return []
    return sorted(str(x) for x in p.rglob("*") if x.is_file() and x.suffix.lower() in exts)


def analyze_batch(files, folder: str = "", conf: float = CONF_DEFAULT, classes: set | None = None):
    """Processes many images (one at a time, without blowing up memory) separating defective from healthy.

    Generator: yields partial results (streaming) and saves a complete CSV report. Reads from a
    FOLDER on disk (recommended for thousands) or from uploaded files (a few).
    """
    import csv
    import gc
    import shutil

    if folder and folder.strip():
        paths = _list_images(folder.strip())
    else:
        paths = [str(f) for f in files] if files else []
    if not paths:
        yield ("Provide the **folder** with the photos (recommended for many) or upload files.", [], None, None, None)
        return

    total = len(paths)
    out_dir = RUNS_DIR / "last_batch_annotated"      # each annotated photo is saved here (see them all)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = RUNS_DIR / "batch_report.csv"
    GALLERY_UI = 300                                # how many to show in the gallery (all stay on disk)
    n_bad = n_ok = n_err = 0
    defect_rows, gal_bad, gal_ok = [], [], []
    fh = open(report, "w", newline="", encoding="utf-8-sig")
    writer = csv.writer(fh)
    writer.writerow(["file", "status", "defects"])
    try:
        for i, path in enumerate(paths, 1):
            name = os.path.basename(path)
            try:
                img = Image.open(path).convert("RGB")
                # NOTE: do NOT pre-downscale — analyze() shrinks its own canvas to 2560 but tiles the
                # FULL-RES source; pre-shrinking here would cripple tiled recovery of small-in-frame chains.
                annotated, rows, _ = analyze(img, conf, classes)
                defects = [f"{r[0]}: {r[1].replace('🔴 DEFECT: ', '').replace('🟠 ', '')}"
                           for r in rows if ("🔴" in str(r[1]) or "🟠" in str(r[1]))]
                outp = out_dir / f"{i:05d}_{Path(name).stem}.jpg"   # saves the ANNOTATED photo
                (annotated if annotated is not None else img).convert("RGB").save(outp, quality=85)
                if defects:
                    n_bad += 1
                    defect_rows.append([name, "🔴 Defect", ", ".join(defects)])
                    if len(gal_bad) < GALLERY_UI:
                        gal_bad.append((str(outp), f"🔴 {name} — {', '.join(defects)}"))
                    writer.writerow([name, "Defect", "; ".join(defects)])
                else:
                    n_ok += 1
                    if len(gal_ok) < GALLERY_UI:
                        gal_ok.append((str(outp), f"✅ {name}"))
                    writer.writerow([name, "Healthy", ""])
                del img, annotated
            except Exception as e:
                n_err += 1
                writer.writerow([name, "Error", type(e).__name__])
            if i % 50 == 0 or i == total:          # streaming + frees memory periodically
                gc.collect(); fh.flush()
                head = (f"### Processing… {i}/{total}  \n"
                        f"🔴 {n_bad} with defect · ✅ {n_ok} healthy"
                        + (f" · ⚠️ {n_err} unreadable" if n_err else ""))
                yield head, defect_rows, gal_bad[:GALLERY_UI], None, None
    finally:
        fh.close()
    gallery = (gal_bad + gal_ok)[:GALLERY_UI]       # defective first, then healthy
    import zipfile
    zip_path = str(RUNS_DIR / "processed_images.zip")   # ZIP of ALL annotated photos (defect + healthy)
    annotated_files = sorted(out_dir.glob("*.jpg"))
    if annotated_files:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in annotated_files:
                try:
                    zf.write(p, p.name)
                except Exception:
                    pass
    else:
        zip_path = None
    extra = (f"  \n🖼️ {total} annotated photos saved in `{out_dir}` — "
             f"use **📥 Download** to download **all** (zip).")
    if total > GALLERY_UI:
        extra += f" The gallery shows {GALLERY_UI} (defective first)."
    head = (f"## ✅ Done — {total} images analyzed\n"
            f"🔴 **{n_bad} with defect** · ✅ {n_ok} healthy"
            + (f" · ⚠️ {n_err} unreadable" if n_err else "") + extra)
    yield head, defect_rows, gallery, str(report), zip_path


def _whatsapp_jpg(pil_img, name="inspecao"):
    """Lightweight version (downscaled + compressed) of the annotated image, to share on WhatsApp."""
    import re
    import tempfile
    out = pil_img.convert("RGB").copy()
    out.thumbnail((1600, 1600))                      # downscale the longer side to 1600px
    safe = re.sub(r"[^\w.-]", "_", str(name))[:60]
    p = os.path.join(tempfile.gettempdir(), f"{safe}_inspecao.jpg")
    out.save(p, quality=80, optimize=True)           # ~150-400 KB
    return p


def analyze_smart(files, folder: str = "", conf: float = CONF_DEFAULT, classes: set | None = None):
    """Smart: 1 photo -> detailed analysis; several photos / folder -> batch. Same button.

    Outputs: (summary, table, gallery, csv, file-to-download).
    """
    if folder and folder.strip():
        paths = _list_images(folder.strip())
    else:
        paths = [str(f) for f in files] if files else []
    if not paths:
        yield "Upload a photo, several photos, or provide a folder.", [], None, None, None
        return
    if len(paths) == 1:                      # only one -> detailed analysis of the photo
        try:
            img = Image.open(paths[0]).convert("RGB")
        except Exception:
            yield "❌ Couldn't open the image.", [], None, None, None
            return
        annotated, rows, summary = analyze(img, conf, classes)
        gallery = [(annotated, os.path.basename(paths[0]))] if annotated is not None else None
        dl = _whatsapp_jpg(annotated, Path(paths[0]).stem) if annotated is not None else None
        yield summary, rows, gallery, None, dl
        return
    yield from analyze_batch(paths, "", conf, classes)  # several -> batch (streaming + CSV + zip)


# ------------------------------------------------------------------------------ UI
def _example_images(n: int = 6) -> list[str]:
    if not DET_VAL_IMAGES.exists():
        return []
    out = []
    for p in sorted(DET_VAL_IMAGES.iterdir()):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            out.append(str(p))
        if len(out) >= n:
            break
    return out


def save_feedback(file_path, defect_types, note):
    """Engineer reports a defect the model MISSED (photo shown as normal) -> logged for retraining."""
    import csv
    import shutil
    if not file_path:
        return "⚠️ Add the photo with the missed defect first."
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    name = os.path.basename(str(file_path))
    try:
        shutil.copy(str(file_path), FEEDBACK_DIR / name)        # keep the image for retraining
    except Exception:
        pass
    is_new = not FEEDBACK_CSV.exists()
    with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FEEDBACK_COLS)
        if is_new:
            w.writeheader()
        w.writerow({"file": name, "model_said": "OK (normal)", "engineer_says": "defect",
                    "defect_types": ", ".join(defect_types or []),
                    "note": (note or "").replace("\n", " ").strip()})
    n = sum(1 for _ in open(FEEDBACK_CSV, encoding="utf-8-sig")) - 1
    return f"✅ Saved ({n} correction(s) logged in `feedback.csv`). The photo is kept for retraining."


RUST_INSPECT_THRESHOLD = float(os.environ.get("RUST_INSPECT_THRESHOLD", "0.5"))


def _rust_scores(image):
    """Run each rust classifier directly on the crop -> [(component, p_rust)] sorted high-to-low.
    On a TIGHT crop the classifiers are discriminative (only the matching component fires); the
    detector-first auto path can't deliver such crops for small hardware on wide photos."""
    out = []
    for rc in sorted(RUST_CLASSES):
        p = (JUDGES.judge(rc, image).get("probs") or {}).get("rust", 0.0)
        out.append((rc, round(float(p), 4)))
    out.sort(key=lambda t: -t[1])
    return out


def _rust_verdict_md(scores) -> str:
    """Format the per-classifier rust scores; flag rust when the best score clears the threshold."""
    top, p = scores[0]
    head = (f"## 🔴 Rust likely — {p:.0%} (best match: **{top}**)" if p >= RUST_INSPECT_THRESHOLD
            else f"## ✅ No clear rust (top score {p:.0%})")
    lines = [head, "", "Rust probability per component classifier:"]
    lines += [f"- {c}: {pp:.0%}" for c, pp in scores]
    lines.append("\n_Tip: crop tightly around the metal fitting. Review borderline scores manually._")
    return "\n".join(lines)


def inspect_rust(image):
    """Rust 'component inspector': judge a TIGHT crop of one fitting directly with the rust
    classifiers — reliable, unlike the detector-first auto path on wide drone photos. Accepts a PIL
    image or a gr.ImageEditor value (dict), using its cropped composite."""
    if isinstance(image, dict):                 # gr.ImageEditor -> {background, layers, composite}
        image = image.get("composite") or image.get("background")
    if image is None:
        return "Load a photo above and **crop tightly around one fitting**, then check."
    try:
        md = _rust_verdict_md(_rust_scores(image))
        if max(image.size) > 1500:              # likely uncropped -> the per-component verdict is unreliable
            md = "⚠️ _Large/uncropped image — crop tightly around ONE fitting for a reliable result._\n\n" + md
        return md
    except Exception:
        traceback.print_exc()
        return "❌ Couldn't analyze this crop. Try another image."


def set_alarm(v):
    global ALARM_THRESHOLD
    ALARM_THRESHOLD = float(v)
    return f"Alarm threshold = **{ALARM_THRESHOLD:.2f}** (lower = catch more defects, more false positives)"


def set_rust_conf(v):
    global RUST_DET_CONF
    RUST_DET_CONF = float(v)
    return f"Rust sensitivity = **{RUST_DET_CONF:.2f}** (lower = catch more rust, more false positives)"


def set_only_defects(v):
    global ONLY_DEFECTS
    ONLY_DEFECTS = bool(v)
    return f"Show only defects = **{'on' if ONLY_DEFECTS else 'off'}** (on = hide OK/normal components)"


def build_ui():
    import gradio as gr

    with gr.Blocks(title="Insulator Inspection", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🔌 Insulator String Inspection\n"
            "Upload **one photo** (detailed analysis) or **several photos / a folder** (batch) — "
            "the app detects automatically: **missing cap / disc** on insulator strings and **rust** on metal hardware."
        )
        with gr.Tabs():
            with gr.Tab("🔍 Analysis"):
                with gr.Row():
                    with gr.Column(scale=7):                      # left ~70%: upload form
                        inp = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                                      label="📷 Photo(s) — drag one or several")
                        folder = gr.Textbox(label="📂 …or a folder on the computer (for many photos)",
                                            placeholder="C:\\inspections\\tower_123")
                        gr.Markdown("**Detect:**")
                        with gr.Row():
                            tg_insul = gr.Checkbox(value=True, label="🔌 Insulators (missing cap / disc)")
                            tg_rust = gr.Checkbox(value=True, label="🟠 Rust (metal hardware)")
                        btn = gr.Button("🔍 Analyze", variant="primary", size="lg")

                    with gr.Column(scale=3, min_width=320):       # right ~30%: report a defect + advanced settings
                        with gr.Accordion("✍️ Report a missed defect", open=False):
                            gr.Markdown("See a defect the app **missed**? Add that photo here — it is logged "
                                        "(with the image) and used to **improve the model**.")
                            fb_img = gr.File(file_types=["image"], type="filepath", label="📷 Photo with the missed defect")
                            fb_type = gr.CheckboxGroup(["missing cap", "missing disc", "other"],
                                                       label="Defect type")
                            fb_note = gr.Textbox(label="Note (optional — where on the chain)")
                            fb_save = gr.Button("💾 Save correction (feedback)", variant="primary")
                            fb_msg = gr.Markdown()

                        with gr.Accordion("⚙️ Advanced", open=False):
                            conf = gr.Slider(0.05, 0.95, value=CONF_DEFAULT, step=0.05,
                                             label="Detector sensitivity",
                                             info="Lower catches more insulators (more false alarms). Deploy: 0.10")
                            alarm = gr.Slider(0.05, 0.90, value=ALARM_THRESHOLD, step=0.05,
                                              label="Defect alarm threshold",
                                              info="Lower catches more defects (more false alarms). Deploy: 0.15")
                            alarm_msg = gr.Markdown()
                            rustconf = gr.Slider(0.05, 0.90, value=RUST_DET_CONF, step=0.05,
                                                 label="🟠 Rust sensitivity",
                                                 info="Lower catches more rust (more false alarms). Deploy: 0.5")
                            rustconf_msg = gr.Markdown()
                            onlydef = gr.Checkbox(value=ONLY_DEFECTS,
                                                  label="🔴 Só defeitos (esconder componentes OK / normais)")
                            onlydef_msg = gr.Markdown()
                            reload_btn = gr.Button("♻️ Reload model")
                            status = gr.Markdown(judges_status())

                # results span the FULL width (100%) below the form + settings row
                out_sum = gr.Markdown("Upload photo(s) or provide a folder and click **Analyze**.")
                # results stay hidden until the analysis finishes (no empty placeholders while running)
                out_gal = gr.Gallery(label="🖼️ Analyzed photos — 🔴 defect / ✅ normal (click to enlarge)",
                                     columns=4, height=600, object_fit="contain", visible=False)
                out_dl = gr.DownloadButton("📥 Download", variant="secondary", visible=False)
                out_tbl = gr.Dataframe(headers=["Item", "Status", "Detail"],
                                       datatype=["str", "str", "str"], label="Details", wrap=True, visible=False)
                out_csv = gr.File(label="📄 Spreadsheet (CSV) — optional record", interactive=False, visible=False)

                gr.Markdown("**Legend:**  🔴 defect   ·   ✅ no defect   ·   ⬜ component located  ·  "
                            "_high-recall mode: flags generously — review and dismiss the false alarms_")

                with gr.Accordion("🟠 Rust — precise check of one fitting", open=False):
                    gr.Markdown("The scan above already flags rust automatically. For a **precise double-check** "
                                "of a single part, **load a photo, crop tightly around the fitting** (clamp, "
                                "shackle, vari-grip, suspension) and check it here.")
                    ri_img = gr.ImageEditor(type="pil", sources=["upload", "clipboard"],
                                            label="Load a photo, then crop the fitting")
                    ri_btn = gr.Button("🟠 Check this crop for rust", variant="primary")
                    ri_out = gr.Markdown()

                def _run(files, folder_, conf_, insulators_on, rust_on):
                    """Reads the Insulators/Rust toggles -> the classes to analyze. Warns if neither is on;
                    otherwise progress while running, then reveal results on the FINAL yield."""
                    classes = _classes_for_toggles(insulators_on, rust_on)
                    if not classes:
                        yield ("⚠️ **Enable at least one detector** (Insulators or Rust) before analyzing.",
                               gr.update(visible=False), gr.update(visible=False),
                               gr.update(visible=False), gr.update(visible=False))
                        return
                    yield ("⏳ **Analyzing…** (large photos take ~15–90 s each)",
                           gr.update(visible=False), gr.update(visible=False),
                           gr.update(visible=False), gr.update(visible=False))
                    prev, have = None, False
                    for cur in analyze_smart(files, folder_, conf_, classes):
                        if have:                                  # intermediate -> progress text only
                            yield cur[0], gr.update(), gr.update(), gr.update(), gr.update()
                        prev, have = cur, True
                    if not have:
                        return
                    summary, rows, gallery, csv, dl = prev        # final -> reveal only what has content
                    yield (summary,
                           gr.update(value=rows or [], visible=bool(rows)),
                           gr.update(value=gallery or [], visible=bool(gallery)),
                           gr.update(value=csv, visible=bool(csv)),
                           gr.update(value=dl, visible=bool(dl)))

                btn.click(_run, inputs=[inp, folder, conf, tg_insul, tg_rust],
                          outputs=[out_sum, out_tbl, out_gal, out_csv, out_dl])
                ri_btn.click(inspect_rust, inputs=ri_img, outputs=ri_out)
                reload_btn.click(reload_model, outputs=status)
                alarm.change(set_alarm, inputs=alarm, outputs=alarm_msg)
                rustconf.change(set_rust_conf, inputs=rustconf, outputs=rustconf_msg)
                onlydef.change(set_only_defects, inputs=onlydef, outputs=onlydef_msg)
                fb_save.click(save_feedback, inputs=[fb_img, fb_type, fb_note], outputs=fb_msg)

            # The Review tab is for the engineer's own labeling — hidden in the shipped exe.
            # Set SHOW_REVIEW=1 to bring it back.
            if os.environ.get("SHOW_REVIEW") == "1":
                from src.gui import review
                with gr.Tab("📋 Review of real photos"):
                    review.build_review_tab(gr)
    return demo


def _print_models() -> None:
    import filecmp
    current = GLASS_MODELS["current"]
    print("Missing-cap classifier models (use with  --model NAME):\n")
    for name, path in GLASS_MODELS.items():
        status = "ok   " if path.exists() else "MISSING"
        try:
            same = path.exists() and current.exists() and filecmp.cmp(str(path), str(current), shallow=False)
        except OSError:
            same = False
        tag = "  <-- loaded now (best.pt)" if same and name != "current" else ""
        print(f"  {name:9} [{status}]  {path}{tag}")


def main():
    import argparse

    from src.pipeline import routing

    ap = argparse.ArgumentParser(
        prog="python -m src.gui.app",
        description="Insulator-string inspection GUI (YOLO detector + defect classifiers).",
        epilog="examples:  python -m src.gui.app --model ft3   |   python -m src.gui.app --list-models",
    )
    ap.add_argument("--model", default="current", choices=list(GLASS_MODELS),
                    help="missing-cap classifier to use (default: current). See --list-models.")
    ap.add_argument("--list-models", action="store_true",
                    help="list available missing-cap models (showing which is active) and exit")
    args = ap.parse_args()

    if args.list_models:
        _print_models()
        return

    ckpt = GLASS_MODELS[args.model]
    if not ckpt.exists():
        raise SystemExit(f"[--model {args.model}] checkpoint not found: {ckpt}")
    routing.set_classifier_ckpt("glass-insulator", ckpt)
    print(f"[glass model] --model {args.model}  ->  {ckpt}")

    demo = build_ui()
    demo.queue()  # required for batch streaming
    demo.launch(server_name="127.0.0.1", server_port=PORT, inbrowser=False, show_error=True,
                allowed_paths=[str(RUNS_DIR)])  # lets the gallery serve the annotated photos from disk


if __name__ == "__main__":
    main()
