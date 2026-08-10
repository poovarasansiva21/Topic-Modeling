@echo off
setlocal EnableExtensions
set "PROJECT_ROOT=%~dp0"
set "VENV_PYTHON=%PROJECT_ROOT%venv\Scripts\python.exe"
if not exist "%VENV_PYTHON%" (
    echo Virtual environment Python not found: "%VENV_PYTHON%"
    exit /b 1
)
cd /d "%PROJECT_ROOT%"
"%VENV_PYTHON%" run_phase13.py
exit /b %ERRORLEVEL%
