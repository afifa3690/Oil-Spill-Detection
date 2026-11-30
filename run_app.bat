@echo off
setlocal
title Oil Spill Detection - AI SAR
cd /d "%~dp0"

set "PORT=8501"
set "URL=http://127.0.0.1:%PORT%"

echo ============================================================
echo   AI-Based Oil Spill Detection Using Satellite SAR Images
echo ============================================================
echo.

if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] The virtual environment .venv was not found.
    echo Create it first, then install the requirements:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "outputs\models\best_model.pt" (
    echo [ERROR] Model checkpoint outputs\models\best_model.pt is missing.
    pause
    exit /b 1
)

echo Starting the web app on %URL%
echo Your browser should open automatically.
echo Keep THIS window open while you use the app - closing it stops the app.
echo.

".venv\Scripts\streamlit.exe" run app\app.py --server.address 127.0.0.1 --server.port %PORT% --server.headless false --browser.gatherUsageStats false

echo.
echo The app has stopped. If the message above says the port %PORT% is not available,
echo another copy of the app is probably still running - close its window and try again.
echo.
pause
