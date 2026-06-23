"""One-time builder for the committed test-image fixtures (run on a machine with D:\\ Real Data).

Derives SMALL real images (crops/downscales) from known real photos and PRINTS the model's
p_defect for each, so we can confirm a fixture actually carries the signal the test will assert
(defect crop -> high p, healthy crop -> low p) BEFORE committing it. Tests then use the committed
jpgs with NO D:\\ dependency. Kept in-repo for reproducibility; not collected by pytest.
"""
import os
import sys

os.environ["DET_DEVICE"] = "cpu"
os.environ["GUI_DEVICE"] = "cpu"
os.environ.setdefault("DET_TILED", "0")          # match the test default (judge boxes as detected, no tiling)
sys.path.insert(0, r"C:\insulator-detector")

from pathlib import Path
from PIL import Image
import src.gui.app as app

OUT = Path(r"C:\insulator-detector\tests\fixtures")
OUT.mkdir(parents=True, exist_ok=True)
REAL = Path(r"D:\Insplad\Real Data")


def canvas(path, maxdim=2560):
    im = Image.open(path).convert("RGB")
    if max(im.size) > maxdim:
        im = im.copy(); im.thumbnail((maxdim, maxdim))
    return im


def glass_boxes(im):
    merged = app._merge_same_class(app.DET.detect(im, app.CONF_DEFAULT))
    return sorted([m for m in merged if m[0] == "glass insulator"],
                  key=lambda m: -(m[2][2] - m[2][0]) * (m[2][3] - m[2][1]))


def crop_chain(im, xy, pad, maxdim=512):
    W, H = im.size
    c = im.crop(tuple(int(v) for v in app._pad_box(xy, W, H, pad)))
    if max(c.size) > maxdim:
        c = c.copy(); c.thumbnail((maxdim, maxdim))
    return c


def pj(im):
    return app._p_defect(app.JUDGES.judge("glass insulator", im))


def save(im, name):
    p = OUT / f"{name}.jpg"
    im.save(p, quality=88)
    print(f"  saved {name}.jpg  size={im.size}  {p.stat().st_size // 1024}KB")
    return p


def dims(xy):
    return int(xy[2] - xy[0]), int(xy[3] - xy[1])


print("=== DEFECT chains (want HIGH p_defect, thin box -> BASE branch) ===")
for src, name in [("T28/DJI_0579.JPG", "defect_vchain"), ("T28/DJI_0577.JPG", "defect_vchain2"),
                  ("T28/DJI_0578.JPG", "defect_vchain3"), ("T7/DJI_0323.JPG", "defect_vstring")]:
    im = canvas(REAL / src)
    gb = glass_boxes(im)
    if not gb:
        print(f"  {src}: NO glass detected"); continue
    bw, bh = dims(gb[0][2])
    c = crop_chain(im, gb[0][2], app._BASE_PAD)
    save(c, name)
    print(f"   {src}: box {bw}x{bh} (min={min(bw,bh)}) -> p_defect(crop)={pj(c):.3f}")

print("\n=== HEALTHY V-string (want big BALANCED box -> TILE branch; p high = known FT1 FP) ===")
im = canvas(REAL / "T5/DJI_0295.JPG")
gb = glass_boxes(im)
if gb:
    bw, bh = dims(gb[0][2])
    save(crop_chain(im, gb[0][2], app._ZOOM_PAD), "vstring")
    print(f"   T5/0295: box {bw}x{bh} (min={min(bw,bh)}, TILE if min>= {app._TILE_MIN})")

print("\n=== HEALTHY thin chain (want LOW p_defect) ===")
for src in ["T6/DJI_0299.JPG", "T9/DJI_0331.JPG", "T5/DJI_0287.JPG", "T28/DJI_0570.JPG",
            "T31/DJI_0510.JPG", "T34/DJI_0461.JPG"]:
    if not (REAL / src).exists():
        continue
    im = canvas(REAL / src)
    for b in glass_boxes(im):
        bw, bh = dims(b[2])
        if min(bw, bh) < app._TILE_MIN:
            c = crop_chain(im, b[2], app._BASE_PAD)
            p = pj(c)
            print(f"   {src}: thin box {bw}x{bh} p={p:.3f}")
            if p < 0.15:
                save(c, "healthy_chain")
                print(f"   -> chose healthy_chain (p={p:.3f})")
                break
    else:
        continue
    break

print("\n=== FULL-FRAME for analyze() end-to-end (downscaled) ===")
save(canvas(REAL / "T28/DJI_0579.JPG", maxdim=2048), "tower_defect")
print("done")
