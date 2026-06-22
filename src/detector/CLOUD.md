# Treinar o detector YOLO11 na GPU (nuvem)

O detector localiza as cadeias de isoladores (e os outros 17 ativos) nas imagens cheias de
drone (1920×1080). Treinar isso bem exige uma GPU NVIDIA — no Mac (MPS) seria lento demais
para 100 épocas sobre ~8k imagens HD. Classificador e anomalia já rodaram no Mac; **só o
detector vai para a nuvem.**

## 1. Escolher a máquina
Qualquer uma com uma GPU NVIDIA de ≥16 GB de VRAM (RTX 4090, A10, L4, A100…):
- **RunPod** / **Vast.ai** — pod sob demanda, ~US$0,3–1,5/h. Recomendado (controle total, SSH).
- **Lambda Cloud** — A10/A100 por hora.
- **Google Colab Pro** — mais simples, mas sessão volátil; salve os pesos no Drive.

Custo estimado: 100 épocas de `yolo11s` a `imgsz=960` ≈ **2–4 h numa 4090/A10 → ~US$2–6**.

## 2. Levar os dados para a máquina
Duas opções:

**(a) Subir o dataset já convertido (mais rápido de começar).** Empacote no Mac:
```bash
cd ~/datasets/detection
# imagens + labels YOLO + yaml (resolve o symlink com -L)
tar -czhf detection-yolo.tar.gz train val yolo/labels dataset.yaml
```
Suba o `.tar.gz` (~4 GB) para o pod (scp/rsync ou um bucket). Na máquina, extraia e ajuste o
`path:` do `dataset.yaml` para o diretório onde extraiu, com `images/train` e `images/val`
apontando para `train/` e `val/` (ou recrie os symlinks: `ln -s ../train yolo/images/train`).

**(b) Baixar o dataset de detecção (18 classes de componentes de linha de transmissão) do
zero** e rodar `src/detector/prepare.py` lá. Útil se a banda de upload for ruim.

## 3. Ambiente na máquina
```bash
pip install ultralytics            # já traz torch CUDA
python -c "import torch; print(torch.cuda.is_available())"   # True
```

## 4. Treinar
```bash
# device=0 = primeira GPU CUDA. Ajuste batch conforme a VRAM (4090≈16-24, A100≈32-48).
yolo detect train data=dataset.yaml model=yolo11s.pt \
  epochs=100 imgsz=960 batch=16 device=0 patience=20 \
  project=runs/detector name=yolo11s_cloud
```
(Ou use o nosso script, que tem os mesmos defaults: `python -m src.detector.train
--model yolo11s --epochs 100 --imgsz 960 --device 0`.)

Dicas:
- Comece com `yolo11s`; suba para `yolo11m` se a VRAM permitir e quiser mais mAP.
- **Não fazer tiling** de início — os objetos são grandes (bbox mediana ~12–13% da imagem).
- Acompanhe `runs/detector/yolo11s_cloud/` (curvas, `results.csv`, matriz de confusão por classe).
- Alvo: olhar o **recall das classes `polymer insulator` e `glass insulator`**, não só o mAP global.

## 5. Validar e trazer os pesos de volta
```bash
yolo detect val data=dataset.yaml model=runs/detector/yolo11s_cloud/weights/best.pt device=0
```
Baixe `runs/detector/yolo11s_cloud/weights/best.pt` para o Mac, em
`runs/detector/yolo11s_cloud/weights/best.pt`. O pipeline da Fase 4 aponta para esse arquivo
para localizar as cadeias e então rotear cada recorte ao classificador/anomalia.

## Referência de qualidade
Detectores de referência na literatura alcançaram Box AP ~0,67–0,72 (DetectoRS 0,72). Um `yolo11s/m` moderno
bem treinado deve chegar à mesma faixa ou acima.

---

## 6. Anomalia forte na mesma máquina (polímero rasgado)

No Mac de 16 GB, PatchCore/EfficientAD estouram a memória (PatchCore chegou a travar o sistema).
Na GPU cloud (24 GB+) eles rodam sem cap. Rode aqui o modelo forte para o **polímero rasgado**
(e, se quiser, para as ferrugens — embora o supervisionado já as cubra bem):

```bash
# sem cap, na GPU; o memory bank do PatchCore cabe folgado
python -m src.anomaly.train --component polymer-insulator --model patchcore \
  --image-size 256 --max-train 0 --coreset 0.1 --accelerator gpu
# alternativa SOTA p/ defeito sutil:
python -m src.anomaly.train --component polymer-insulator --model efficient_ad \
  --image-size 256 --max-train 0 --max-epochs 30 --accelerator gpu
```
Referência (anomalia): CS-Flow/DifferNet ~0,90 AUROC; PatchCore tipicamente forte.
Baixe o `model.ckpt` de volta para `runs/anomaly/polymer-insulator_patchcore/...`; o pipeline
(`src/pipeline/run.py`) passa a usá-lo no lugar do PaDiM fraco.
