@echo off
cd /d "%~dp0"
if not exist ".venv" (
    echo Please run setup.bat first.
    pause
    exit /b 1
)

echo ===========================================
echo  Starting Water Contamination Source Tracing
echo ===========================================

echo Starting backend (port 8000)...
start "WaterNet-API" cmd /k ".venv\Scripts\activate.bat && uvicorn server.app:app --host 127.0.0.1 --port 8000 --reload"

timeout /t 2 >nul

echo Starting frontend (port 5173)...
cd frontend
start "WaterNet-UI" cmd /k "npm run dev"
cd ..

echo.
echo Backend   -> http://127.0.0.1:8000
echo Dashboard -> http://localhost:5173
echo.
echo Close the two command windows to stop.
pause
