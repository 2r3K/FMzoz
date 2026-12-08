@echo off
setlocal
cd /d "%~dp0"

set "PYEXE=%~dp0.venv\Scripts\python.exe"
set "PYWEXE=%~dp0.venv\Scripts\pythonw.exe"

if not exist "%PYWEXE%" set "PYWEXE=%PYEXE%"

if exist "%PYEXE%" goto check_deps

echo [FMzoz] First run: creating virtual environment...
python -m venv .venv
if errorlevel 1 goto fail
if not exist "%PYEXE%" goto fail

:check_deps
"%PYEXE%" -c "import PySide6, llama_cpp, numpy, diskcache, jinja2" >nul 2>&1
if errorlevel 1 goto install_deps
goto launch

:install_deps
echo [FMzoz] Installing dependencies (first run, may take 1-2 minutes)...
"%PYEXE%" -m pip install --upgrade pip >nul 2>&1
if exist "%~dp0vendor\llama_cpp_python-0.3.38-py3-none-win_amd64.whl" (
    "%PYEXE%" -m pip install -r requirements.txt
) else (
    "%PYEXE%" -m pip install PySide6-Essentials psutil huggingface_hub modelscope requests numpy diskcache jinja2 typing-extensions
    "%PYEXE%" -m pip install "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl"
)
if errorlevel 1 goto fail

:launch
start "" "%PYWEXE%" "%~dp0main.py"
exit /b 0

:fail
echo.
echo [FMzoz] Startup failed. Please screenshot the messages above.
pause
exit /b 1