@echo off
setlocal enabledelayedexpansion
title Real Time Object Detection Defect Check Server

cd /d "%~dp0"

echo ========================================================
echo  Starting Real Time Object Detection Defect Check Server
echo ========================================================

if exist "env\Scripts\python.exe" (
    echo [INFO] Activating virtual environment 'env'...
    call "env\Scripts\activate.bat"
    echo [INFO] Launching server at http://127.0.0.1:5000/ ...
    python "src\app.py"
) else (
    echo [WARNING] 'env' virtual environment not found. Trying system python...
    python "src\app.py"
)

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Server exited with error code %ERRORLEVEL%.
    pause
)
