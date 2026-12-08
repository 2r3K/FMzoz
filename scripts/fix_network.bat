@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo FMzoz 全网搜索网络自检 / 自动修复
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "scripts\network_doctor.py" --fix
) else (
    python "scripts\network_doctor.py" --fix
)
echo.
pause
