# Train the YOLO11 detector on the GPU (cloud)

The detector locates the insulator strings (and the other 17 assets) in the full drone
images (1920×1080). Training this well requires an NVIDIA GPU — on the Mac (MPS) it would be
far too slow for 100 epochs over ~8k HD images. The classifier and anomaly already ran on the
Mac; **only the detector goes to the cloud.**

## 0. Free GPU (recommended) — run the notebook

You do NOT need a paid GPU. A free **Google Colab T4 (16 GB)** or **Kaggle** trains this in ~2-4 h.
Use the ready notebook **`src/detector/train_detector_cloud.ipynb`** (upload to Colab → Runtime →
Change runtime type → GPU (T4) → Run all). It targets the **rust-hardware goal**: yolo11s, imgsz 1280,
and it reports the recall of `vari-grip` / `yoke suspension` / `lightning rod suspension` /
`polymer insulator upper shackle` — the classes the rust classifiers cover.

Package the dataset once (on your PC), then upload it to your Drive:
```
cd /d D:\Insplad\InsPLAD-det
tar -cf insplad_det_yolo.tar --exclude=*.npy yolo
```
Upload `insplad_det_yolo.tar` (~4 GB) to `MyDrive/`. The notebook mounts Drive, extracts it, writes
`dataset.yaml`, trains (checkpoints saved to Drive so a disconnect resumes via `model.train(resume=True)`),
validates, lets you visually check one of YOUR photos, and downloads `best.pt`. Back home, swap it into
`models/detector.pt` (keep a backup) — the new yolo11s still runs inference on your 4 GB GPU.

> The sections below are the manual / paid-pod reference (RunPod/Vast/Lambda) — same training, more control.

## 1. Choose the machine
Any machine with an NVIDIA GPU of ≥16 GB of VRAM (RTX 4090, A10, L4, A100…):
- **RunPod** / **Vast.ai** — on-demand pod, ~US$0.3–1.5/h. Recommended (full control, SSH).
- **Lambda Cloud** — A10/A100 by the hour.
- **Google Colab Pro** — simpler, but the session is volatile; save the weights to Drive.

Estimated cost: 100 epochs of `yolo11s` at `imgsz=960` ≈ **2–4 h on a 4090/A10 → ~US$2–6**.

## 2. Get the data onto the machine
Two options:

**(a) Upload the already-converted dataset (faster to get started).** Package it on the Mac:
```bash
cd ~/datasets/detection
# images + YOLO labels + yaml (resolve the symlink with -L)
tar -czhf detection-yolo.tar.gz train val yolo/labels dataset.yaml
```
Upload the `.tar.gz` (~4 GB) to the pod (scp/rsync or a bucket). On the machine, extract it and adjust the
`path:` in `dataset.yaml` to the directory where you extracted it, with `images/train` and `images/val`
pointing to `train/` and `val/` (or recreate the symlinks: `ln -s ../train yolo/images/train`).

**(b) Download the detection dataset (18 classes of transmission-line components) from
scratch** and run `src/detector/prepare.py` there. Useful if your upload bandwidth is poor.

## 3. Environment on the machine
```bash
pip install ultralytics            # already brings torch CUDA
python -c "import torch; print(torch.cuda.is_available())"   # True
```

## 4. Train
```bash
# device=0 = first CUDA GPU. Adjust batch according to the VRAM (4090≈16-24, A100≈32-48).
yolo detect train data=dataset.yaml model=yolo11s.pt \
  epochs=100 imgsz=960 batch=16 device=0 patience=20 \
  project=runs/detector name=yolo11s_cloud
```
(Or use our script, which has the same defaults: `python -m src.detector.train
--model yolo11s --epochs 100 --imgsz 960 --device 0`.)

Tips:
- Start with `yolo11s`; move up to `yolo11m` if the VRAM allows and you want more mAP.
- **Do not do tiling** at first — the objects are large (median bbox ~12–13% of the image).
- Track `runs/detector/yolo11s_cloud/` (curves, `results.csv`, per-class confusion matrix).
- Goal: watch the **recall of the `polymer insulator` and `glass insulator` classes**, not just the global mAP.

## 5. Validate and bring the weights back
```bash
yolo detect val data=dataset.yaml model=runs/detector/yolo11s_cloud/weights/best.pt device=0
```
Download `runs/detector/yolo11s_cloud/weights/best.pt` to the Mac, at
`runs/detector/yolo11s_cloud/weights/best.pt`. The Phase 4 pipeline points to this file
to locate the strings and then route each crop to the classifier/anomaly.

## Quality reference
Reference detectors in the literature reached Box AP ~0.67–0.72 (DetectoRS 0.72). A modern, well-trained
`yolo11s/m` should reach the same range or above.

---

## 6. Strong anomaly on the same machine (torn polymer)

On the 16 GB Mac, PatchCore/EfficientAD blow out the memory (PatchCore even froze the system).
On the cloud GPU (24 GB+) they run without a cap. Run the strong model here for the **torn polymer**
(and, if you want, for the rusts — although the supervised one already covers them well):

```bash
# no cap, on the GPU; PatchCore's memory bank fits with room to spare
python -m src.anomaly.train --component polymer-insulator --model patchcore \
  --image-size 256 --max-train 0 --coreset 0.1 --accelerator gpu
# SOTA alternative for the subtle defect:
python -m src.anomaly.train --component polymer-insulator --model efficient_ad \
  --image-size 256 --max-train 0 --max-epochs 30 --accelerator gpu
```
Reference (anomaly): CS-Flow/DifferNet ~0.90 AUROC; PatchCore typically strong.
Download `model.ckpt` back to `runs/anomaly/polymer-insulator_patchcore/...`; the pipeline
(`src/pipeline/run.py`) then uses it in place of the weak PaDiM.
