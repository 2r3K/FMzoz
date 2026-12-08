@echo off
rem FMzoz 打包入口：优先使用项目 .venv，参数原样传给 build.py
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

"%PY%" build.py %*
set "CODE=%ERRORLEVEL%"
echo.
if not "%CODE%"=="0" (
    echo 打包失败，退出码 %CODE%
    pause
) else (
    echo 产物：dist\FMzoz\FMzoz.exe
)
exit /b %CODE%
