@echo off
rem Abre la interfaz web del prototipo (src\app\streamlit_app_v2.py) con el codigo actual del repositorio.
rem Doble clic para iniciar; cerrar esta ventana detiene la interfaz.
chcp 65001 >nul
title Deteccion de danos vehiculares - interfaz web
cd /d "%~dp0"

if not exist "venv_cuda\Scripts\python.exe" (
    echo No se encontro venv_cuda\Scripts\python.exe. Crea el entorno segun el README.
    pause
    exit /b 1
)

echo Iniciando la interfaz... se abrira el navegador en unos segundos.
echo Para detenerla, cierra esta ventana o pulsa Ctrl+C.
echo.
"venv_cuda\Scripts\python.exe" -m streamlit run "src\app\streamlit_app_v2.py" ^
    --server.headless false --server.runOnSave true --browser.gatherUsageStats false

echo.
echo La interfaz se detuvo.
pause
