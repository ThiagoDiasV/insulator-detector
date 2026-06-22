# Treinar na sua GPU NVIDIA (Windows, i5, GTX 1650 Ti / 4 GB)

Sua GPU dedicada substitui a nuvem. Diferença-chave vs o Mac: a VRAM é **separada** da RAM —
se estourar, é um erro CUDA limpo que mata só o processo, **não trava o Windows**. Mais seguro.

**Notas da GTX 1650 Ti (Turing, 4 GB, compute 7.5):**
- Sem Tensor Cores: o AMP (já ligado no Ultralytics) economiza VRAM mas dá menos boost de
  velocidade que numa RTX. Ainda assim, muito mais rápida que CPU/MPS para YOLO.
- Driver NVIDIA recente é suficiente (o torch `cu121` traz o runtime CUDA junto).
- Se for placa de laptop: em treinos longos vigie o **throttling térmico** (base ventilada ajuda).

O que roda onde:
- **Classificadores de defeito** (ferrugem, disco faltando, ninho): **já treinados no Mac**, não
  precisa refazer.
- **Windows/GPU:** o **detector** YOLO11 (e, opcional, a anomalia forte do polímero rasgado).

## 1. Python 3.11
Instale o Python 3.11 (python.org ou `pyenv-win`). Confirme: `py -3.11 --version`.

## 2. Ambiente + PyTorch com CUDA
No PowerShell, na pasta do projeto:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# torch com CUDA (cu121 cobre as GPUs recentes; veja pytorch.org se a sua for antiga)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics timm anomalib pycocotools scikit-learn pandas matplotlib pillow opencv-python pyyaml
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
```
A última linha deve imprimir `CUDA: True` e o nome da sua GPU.

## 3. Levar código + dados
Copie para o Windows:
- a pasta `src/` (todo o código);
- a pasta do dataset de detecção com `train/`, `val/` e `annotations/` (~4 GB; o detector só precisa disso).

(Os `.zip` de defeito e a pasta `runs/` não são necessários para treinar o detector.)

## 4. Preparar os dados YOLO (modo Windows, sem symlink)
```powershell
python -m src.detector.prepare --copy-images
```
`--copy-images` copia as imagens em vez de criar symlink (evita o Modo Desenvolvedor do Windows).
Isso gera o `dataset.yaml` com o caminho absoluto correto da sua máquina.

## 5. Treinar o detector (configs para 4 GB)
```powershell
python -m src.detector.train --model yolo11n --epochs 100 --imgsz 640 --batch 4 --device 0
```
- `yolo11n` (nano) cabe em 4 GB; `imgsz 640` e `batch 4` são conservadores. AMP (mixed precision)
  já vem ligado no Ultralytics e economiza VRAM.
- **Se der `CUDA out of memory`:** baixe `--batch 2` ou `--imgsz 512`. Em último caso `--batch 1`.
- Comece com `--epochs 50` para validar o fluxo antes das 100 completas.
- Tempo: numa GPU de 4 GB + i5, espere ~5–10 h para 100 épocas. Rode de madrugada.
- Acompanhe em `runs\detector\yolo11n_imgsz640\` (curvas, `results.csv`, matriz por classe).
  Olhe o **recall das classes `polymer insulator` e `glass insulator`**, não só o mAP global.

## 6. Validar e usar os pesos
```powershell
yolo detect val data=dataset.yaml model=runs\detector\yolo11n_imgsz640\weights\best.pt device=0
```
O `best.pt` fica em `runs\detector\yolo11n_imgsz640\weights\best.pt`. Duas opções:
- **Rodar o pipeline no Windows:** copie também a pasta `runs\classifier\` do Mac para cá, e rode
  `python -m src.pipeline.run --image <foto.jpg> --detector runs\detector\...\weights\best.pt`.
- **Rodar o pipeline no Mac:** copie só o `best.pt` de volta para o Mac, no mesmo caminho.

## 7. (Opcional) Anomalia forte — polímero rasgado
Em 4 GB, o PatchCore extrai features na VRAM (batch pequeno) mas guarda o memory bank na **RAM do
PC** — então depende mais da RAM do que da VRAM. Comece com cap moderado:
```powershell
python -m src.anomaly.train --component polymer-insulator --model patchcore ^
  --image-size 224 --max-train 300 --coreset 0.05 --accelerator gpu
# alternativa leve (SOTA p/ defeito sutil), batch 1 automático:
python -m src.anomaly.train --component polymer-insulator --model efficient_ad ^
  --image-size 256 --max-train 500 --max-epochs 30 --accelerator gpu
```
Se faltar RAM, reduza `--max-train`. O `model.ckpt` resultante é lido automaticamente pelo
pipeline no lugar do PaDiM fraco.

## Resumo
i5 + 4 GB **dá conta de tudo** — só mais devagar e com modelos menores. E, ao contrário do Mac,
um estouro de memória aqui não derruba o sistema operacional.
