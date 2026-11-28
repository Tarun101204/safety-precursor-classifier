@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo  SIF Precursor Screening Command Center (SIH 2026 - SIH26165)
echo  Dashboard ^& API URL: http://localhost:8001
echo ======================================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found.
    echo Run: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo [INFO] Building React frontend...
    pushd frontend
    call npm run build
    popd
)

netstat -ano | findstr ":8001 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo [INFO] Server is already running on port 8001. Opening browser...
    start "" "http://localhost:8001"
    exit /b 0
)

echo [INFO] Launching FastAPI backend and React dashboard on http://localhost:8001 ...
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:8001"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
pause
