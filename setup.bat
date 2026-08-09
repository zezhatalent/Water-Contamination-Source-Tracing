@echo off
cd /d "%~dp0"
echo ===========================================
echo  Water Contamination Source Tracing - Setup
echo ===========================================

echo.
echo [1/3] Creating Python virtual environment...
if not exist ".venv" (
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: python not found. Install Python 3.10+ first.
        pause
        exit /b 1
    )
)
call .venv\Scripts\activate.bat

echo.
echo [2/3] Installing Python dependencies...
pip install --upgrade pip -q
pip install -r requirements.txt -q
if errorlevel 1 (
    echo ERROR: pip install failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Installing frontend dependencies...
where node >nul 2>nul
if errorlevel 1 (
    echo WARNING: Node.js not found. Install from https://nodejs.org
    echo          The backend will work without the frontend.
) else (
    cd frontend
    if not exist "node_modules" call npm install
    cd ..
)

echo.
echo ===========================================
echo  Setup complete!
echo.
echo  Quick start:  double-click start.bat
echo  Or manually:
echo    1. .venv\Scripts\activate
echo    2. uvicorn server.app:app --reload --port 8000
echo    3. cd frontend ^& npm run dev
echo ===========================================
pause
