@echo off
REM YOLO dataset & training platform - start script
REM Double click to run; opens browser automatically.

cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
  echo [ERROR] venv not found. Please create it first:
  echo         python -m venv venv
  echo         venv\Scripts\python -m pip install -r requirements.txt
  pause
  exit /b 1
)

echo ==============================================================
echo  YOLO Dataset ^& Training Platform
echo  http://127.0.0.1:8000
echo  Close this window to stop the server.
echo ==============================================================

start "" http://127.0.0.1:8000
venv\Scripts\python.exe run.py

pause
