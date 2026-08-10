@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
set "VENV_PYTHON=%PROJECT_ROOT%\venv\Scripts\python.exe"
if not exist "%VENV_PYTHON%" (
    echo Virtual environment not found at %VENV_PYTHON%
    exit /b 1
)
"%VENV_PYTHON%" "%PROJECT_ROOT%\run_phase20.py"
endlocal
