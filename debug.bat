@echo off
setlocal
cd /d "%~dp0"

echo [FMzoz] Debug launcher: console stays open so you can read errors.
if not exist ".venv\Scripts\python.exe" (
    echo [FMzoz] .venv not found. Run run.bat first to create it.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" main.py
echo.
echo [FMzoz] Exit code: %errorlevel%
echo If the window did not appear, copy the messages above to the developer.
pause