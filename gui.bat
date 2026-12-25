@echo off
setlocal enabledelayedexpansion
title WakeStack Studio - Visual Configurator & Trainer
color 0B

set "VENV_DIR=%~dp0venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_PYW=%VENV_DIR%\Scripts\pythonw.exe"

if not exist "%VENV_PY%" (
    color 0C
    echo [ERROR] Virtual environment Python not found at "%VENV_PY%"!
    echo Please run setup.bat first.
    pause
    exit /b 1
)

set "VIRTUAL_ENV=%VENV_DIR%"
set "PATH=%VENV_DIR%\Scripts;%PATH%"
set "PYTHONIOENCODING=utf-8"

if "%~1"=="--console" (
    "%VENV_PY%" "%~dp0gui.py"
    exit /b %errorlevel%
)

if exist "%VENV_PYW%" (
    start "" "%VENV_PYW%" "%~dp0gui.py"
) else (
    "%VENV_PY%" "%~dp0gui.py"
)
exit /b 0
