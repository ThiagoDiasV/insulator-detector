"""Prepare a disc-labeling dataset for training a per-DISC detector on Real Data.

For a diverse sample of real drone photos:
  - detect glass-insulator CHAINS (detector at max sensitivity),
  - crop each chain at FULL resolution (sharp discs),
  - write a ROUGH disc pre-annotation (boxes placed only over the glass band, evenly spaced) to
    speed up labeling — the engineer corrects it. Class 0 = "disc".
Output: YOLO format (images/ + labels/ + data.yaml) for LabelImg / Roboflow / CVAT / Label Studio.
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")
import cv2
import numpy as np
from PIL import Image
import src.gui.app as app

REAL = Path(os.environ.get("REAL_DIR", r"D:\Insplad\Real Data"))
OUT = Path("disc_labeling")
(OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "labels").mkdir(parents=True, exist_ok=True)
PER_TOWER = 2
PITCH_FRAC = 0.45     # disc spacing as a fraction of disc diameter (rough)
random.seed(42)


def glass_mask(bgr):
    b, g, r = cv2.split(bgr.astype(np.int16))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); _, S, V = cv2.split(hsv)
    glassy = (V > 130) & (S < 130) & (g >= r - 8) & (g >= b - 30) & (b - r < 55)
    m = (glassy.astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return m


def rough_disc_boxes(crop_bgr, vertical):
    """Boxes (crop coords) over the DENSE glass band only (excludes stray sky/hardware pixels)."""
    m = glass_mask(crop_bgr) > 0
    dens = m.sum(axis=1) if vertical else m.sum(axis=0)     # perpendicular pixel count per axis position
    if dens.max() < 5:
        return []
    band = np.where(dens > 0.30 * dens.max())[0]            # the chain = the dense run
    if len(band) < 12:
        return []
    lo, hi = int(band.min()), int(band.max())
    D = float(np.percentile(dens[lo:hi + 1], 75))           # disc diameter ~ chain's perpendicular extent
    pitch = max(8.0, PITCH_FRAC * D)
    nseg = max(1, round((hi - lo) / pitch))
    seg = (hi - lo) / nseg
    if vertical:
        cx = float(np.median(np.where(m[lo:hi + 1].any(axis=0))[0]))
        return [(cx, lo + (i + 0.5) * seg, D * 0.96, seg * 1.05) for i in range(nseg)]
    cy = float(np.median(np.where(m[:, lo:hi + 1].any(axis=1))[0]))
    return [(lo + (i + 0.5) * seg, cy, seg * 1.05, D * 0.96) for i in range(nseg)]


def sample_photos():
    by_tower = {}
    for p in REAL.rglob("*"):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png") or p.parent.name == "Real Data":
            continue
        by_tower.setdefault(p.parent.name, []).append(p)
    chosen = []
    for ps in by_tower.values():
        ps.sort(); chosen += random.sample(ps, min(PER_TOWER, len(ps)))
    return sorted(set(chosen))


def main():
    photos = sample_photos()
    print(f"sampled {len(photos)} photos")
    n = 0
    for ph in photos:
        full = cv2.imread(str(ph))
        if full is None:
            continue
        H0, W0 = full.shape[:2]
        scale = 2560.0 / max(H0, W0) if max(H0, W0) > 2560 else 1.0
        small = cv2.resize(full, (round(W0 * scale), round(H0 * scale))) if scale < 1 else full
        pil_small = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        for j, (cls, c, xy) in enumerate(app._merge_same_class(app.DET.detect(pil_small, 0.25))):
            if cls != "glass insulator":
                continue
            x1, y1, x2, y2 = [v / scale for v in xy]
            bw, bh = x2 - x1, y2 - y1
            pad = int(0.06 * max(bw, bh)) + 8
            cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
            crop = full[cy1:int(min(H0, y2 + pad)), cx1:int(min(W0, x2 + pad))]
            ch, cw = crop.shape[:2]
            if min(ch, cw) < 40:
                continue
            stem = f"{ph.parent.name}_{ph.stem}_{j}"
            cv2.imwrite(str(OUT / "images" / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            boxes = rough_disc_boxes(crop, bh >= bw)
            lines = [f"0 {bx / cw:.5f} {by / ch:.5f} {bxw / cw:.5f} {bxh / ch:.5f}"
                     for (bx, by, bxw, bxh) in boxes if 0 < bx < cw and 0 < by < ch]
            if not (1 <= len(lines) <= 26):     # implausible disc count -> ship no hint (label fresh)
                lines = []
            (OUT / "labels" / f"{stem}.txt").write_text("\n".join(lines))
            n += 1
    (OUT / "classes.txt").write_text("disc\n")
    (OUT / "data.yaml").write_text("path: .\ntrain: images\nval: images\nnames:\n  0: disc\n")
    print(f"wrote {n} chain crops + rough disc pre-labels -> {OUT}/")


if __name__ == "__main__":
    main()
