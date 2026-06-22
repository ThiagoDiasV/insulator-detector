@echo off
title Inspecao de Isoladores
cd /d "%~dp0"

REM GPU (rapido). Se um dia der erro de CUDA, troque a linha abaixo por: set GUI_DEVICE=cpu
set GUI_DEVICE=cuda:0
REM Modelo recomendado (50 epocas). Para usar o de 100, comente a linha abaixo.
set DETECTOR_WEIGHTS=runs\detector\yolo11n_imgsz640\weights\best.pt

echo ===================================================================
echo  Iniciando o app de inspecao de isoladores...
echo  Aguarde a mensagem "Running on local URL" (uns segundos).
echo  Depois abra no navegador:   http://127.0.0.1:7860
echo  Para PARAR: feche esta janela.
echo ===================================================================
echo.

.venv\Scripts\python.exe -m src.gui.app

echo.
echo O app encerrou. (Se foi erro, a mensagem esta acima.)
pause
