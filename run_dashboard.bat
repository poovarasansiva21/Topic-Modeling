@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "VENV_PYTHON=%PROJECT_ROOT%venv\Scripts\python.exe"
if not exist "%VENV_PYTHON%" (
    echo Python environment not found at %VENV_PYTHON%
    exit /b 1
)
"%VENV_PYTHON%" "%PROJECT_ROOT%run_dashboard.py"
endlocal
