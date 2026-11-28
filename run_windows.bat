@echo off
title AI Speech Coach - Running
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First time setup needed. Running install_windows.bat...
    call install_windows.bat
)
echo Starting AI Speech Coach at http://127.0.0.1:8765 ...
.venv\Scripts\python.exe speech_coach_app.py
pause
