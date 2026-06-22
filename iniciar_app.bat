@echo off
title Insulator Inspection
cd /d "%~dp0"

REM GPU (fast). If you ever get a CUDA error, replace the line below with: set GUI_DEVICE=cpu
set GUI_DEVICE=cuda:0
REM Recommended model (50 epochs). To use the 100-epoch one, comment out the line below.
set DETECTOR_WEIGHTS=runs\detector\yolo11n_imgsz640\weights\best.pt

echo ===================================================================
echo  Starting the insulator inspection app...
echo  Wait for the "Running on local URL" message (a few seconds).
echo  Then open it in your browser:   http://127.0.0.1:7860
echo  To STOP: close this window.
echo ===================================================================
echo.

.venv\Scripts\python.exe -m src.gui.app

echo.
echo The app has stopped. (If it was an error, the message is above.)
pause
