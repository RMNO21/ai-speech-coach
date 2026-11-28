@echo off
title AI Speech Coach - Windows Installer
echo ========================================================
echo   AI Speech Coach - One-Click Windows Setup
echo ========================================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [1/4] Python not found. Installing Python 3.11 via winget...
    winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
    set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%PATH%"
) else (
    echo [1/4] Python found.
)

where ffmpeg >nul 2>nul
if %errorlevel% neq 0 (
    echo [2/4] FFmpeg not found. Installing FFmpeg via winget...
    winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
) else (
    echo [2/4] FFmpeg found.
)

echo [3/4] Creating virtual environment and installing dependencies...
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [4/4] Creating Desktop shortcut...
powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\AI Speech Coach.lnk'); $s.TargetPath = '%~dp0run_windows.bat'; $s.WorkingDirectory = '%~dp0'; $s.IconLocation = 'shell32.dll,137'; $s.Save()"

echo.
echo ========================================================
echo   Installation Complete!
echo   Double-click "AI Speech Coach" on your Desktop to run.
echo ========================================================
pause
