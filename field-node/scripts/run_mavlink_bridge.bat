@echo off
setlocal
if "%~1"=="" (
    echo Usage: %~nx0 --port COMx [--baud 57600] [--udp-port 14550] [--mirror-port 14551]
    echo Example: %~nx0 --port COM3 --baud 57600
    exit /b 1
)

set "PY_CMD="
if defined PYTHON_EXE (
    if exist "%PYTHON_EXE%" set "PY_CMD=%PYTHON_EXE%"
)
if not defined PY_CMD (
    if exist "%~dp0..\.venv\Scripts\python.exe" set "PY_CMD=%~dp0..\.venv\Scripts\python.exe"
)
if not defined PY_CMD (
    if exist "<PYTHON_VENV>\Scripts\python.exe" set "PY_CMD=<PYTHON_VENV>\Scripts\python.exe"
)
if not defined PY_CMD (
    where python >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
    echo ERROR: Python not found. Install Python with pyserial or set PYTHON_EXE to your python.exe path.
    exit /b 1
)

"%PY_CMD%" "%~dp0mavlink_serial_bridge.py" %*
