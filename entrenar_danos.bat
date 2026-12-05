@echo off
rem Entrena el detector de danos (M3) con los datos de M1 v2: 20 epocas, StepLR cada 14, 3 workers.
rem Doble clic para iniciar. Mantener el cargador conectado y la tapa abierta.
rem Cerrar esta ventana o Ctrl+C detiene el entrenamiento.
chcp 65001 >nul
title Entrenamiento - detector de danos (M1 v2)
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\train_m1v2.ps1" ^
    -Model danos -Workers 3 -EpochsDanos 20 -LrStepDanos 14

echo.
if errorlevel 1 (echo El entrenamiento termino con error. Revisa los mensajes de arriba.) else (echo Entrenamiento terminado.)
pause
