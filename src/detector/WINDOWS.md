# Train on your NVIDIA GPU (Windows, i5, GTX 1650 Ti / 4 GB)

Your dedicated GPU replaces the cloud. Key difference vs the Mac: the VRAM is **separate** from RAM —
if it overflows, it's a clean CUDA error that kills only the process, it **does not freeze Windows**. Safer.

**GTX 1650 Ti notes (Turing, 4 GB, compute 7.5):**
- No Tensor Cores: AMP (already enabled in Ultralytics) saves VRAM but gives less of a speed
  boost than on an RTX. Even so, much faster than CPU/MPS for YOLO.
- A recent NVIDIA driver is enough (torch `cu121` ships the CUDA runtime with it).
- If it's a laptop card: on long training runs watch out for **thermal throttling** (a cooling stand helps).

What runs where:
- **Defect classifiers** (rust, missing disc, nest): **already trained on the Mac**, no
  need to redo them.
- **Windows/GPU:** the YOLO11 **detector** (and, optionally, the strong anomaly model for torn polymer).

## 1. Python 3.11
Install Python 3.11 (python.org or `pyenv-win`). Confirm: `py -3.11 --version`.

## 2. Environment + PyTorch with CUDA
In PowerShell, in the project folder:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# torch with CUDA (cu121 covers recent GPUs; see pytorch.org if yours is old)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics timm anomalib pycocotools scikit-learn pandas matplotlib pillow opencv-python pyyaml
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
```
The last line should print `CUDA: True` and the name of your GPU.

## 3. Bring over code + data
Copy to Windows:
- the `src/` folder (all the code);
- the detection dataset folder with `train/`, `val/` and `annotations/` (~4 GB; the detector only needs this).

(The defect `.zip` files and the `runs/` folder are not needed to train the detector.)

## 4. Prepare the YOLO data (Windows mode, no symlink)
```powershell
python -m src.detector.prepare --copy-images
```
`--copy-images` copies the images instead of creating a symlink (avoids Windows Developer Mode).
This generates `dataset.yaml` with the correct absolute path for your machine.

## 5. Train the detector (configs for 4 GB)
```powershell
python -m src.detector.train --model yolo11n --epochs 100 --imgsz 640 --batch 4 --device 0
```
- `yolo11n` (nano) fits in 4 GB; `imgsz 640` and `batch 4` are conservative. AMP (mixed precision)
  comes enabled in Ultralytics and saves VRAM.
- **If you get `CUDA out of memory`:** drop to `--batch 2` or `--imgsz 512`. As a last resort `--batch 1`.
- Start with `--epochs 50` to validate the workflow before the full 100.
- Time: on a 4 GB GPU + i5, expect ~5–10 h for 100 epochs. Run it overnight.
- Track it in `runs\detector\yolo11n_imgsz640\` (curves, `results.csv`, per-class matrix).
  Look at the **recall of the `polymer insulator` and `glass insulator` classes**, not just the global mAP.

## 6. Validate and use the weights
```powershell
yolo detect val data=dataset.yaml model=runs\detector\yolo11n_imgsz640\weights\best.pt device=0
```
`best.pt` ends up in `runs\detector\yolo11n_imgsz640\weights\best.pt`. Two options:
- **Run the pipeline on Windows:** also copy the `runs\classifier\` folder from the Mac over here, and run
  `python -m src.pipeline.run --image <foto.jpg> --detector runs\detector\...\weights\best.pt`.
- **Run the pipeline on the Mac:** copy just the `best.pt` back to the Mac, at the same path.

## 7. (Optional) Strong anomaly model — torn polymer
On 4 GB, PatchCore extracts features in VRAM (small batch) but keeps the memory bank in the **PC's
RAM** — so it depends more on RAM than on VRAM. Start with a moderate cap:
```powershell
python -m src.anomaly.train --component polymer-insulator --model patchcore ^
  --image-size 224 --max-train 300 --coreset 0.05 --accelerator gpu
# lightweight alternative (SOTA for subtle defects), automatic batch 1:
python -m src.anomaly.train --component polymer-insulator --model efficient_ad ^
  --image-size 256 --max-train 500 --max-epochs 30 --accelerator gpu
```
If you run out of RAM, reduce `--max-train`. The resulting `model.ckpt` is read automatically by the
pipeline in place of the weak PaDiM.

## Summary
i5 + 4 GB **can handle everything** — just slower and with smaller models. And, unlike the Mac,
a memory overflow here does not bring down the operating system.
