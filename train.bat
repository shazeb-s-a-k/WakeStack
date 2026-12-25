@echo off
setlocal enabledelayedexpansion
title WakeStack - GPU / ROCm / CPU Wake Word Training Launcher
color 0A
cls
echo ======================================================================
echo         WAKESTACK - CUSTOM WAKE WORD TRAINING PIPELINE (v2.0)
echo ======================================================================
echo.

set "VENV_DIR=%~dp0venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_PY%" (
    color 0C
    echo [ERROR] Virtual environment Python not found at "%VENV_PY%"!
    echo Please run setup.bat first.
    pause
    exit /b 1
)

set "VIRTUAL_ENV=%VENV_DIR%"
set "PATH=%VENV_DIR%\Scripts;%PATH%"

:: Direct CLI pass-through if arguments were provided (e.g., train.bat --device gpu --preset HIGH)
set "CLI_MODE=0"
if /i "%~1"=="--gui" (
    call "%~dp0gui.bat"
    exit /b %errorlevel%
)
if not "%~1"=="" (
    set "CLI_MODE=1"
    echo [CLI MODE] Running: "%VENV_PY%" pipeline.py %*
    "%VENV_PY%" pipeline.py %*
    set "EXIT_CODE=!errorlevel!"
    goto :done
)

echo [Hardware Probe]
"%VENV_PY%" hardware_accel.py auto
echo.
echo ======================================================================
echo STEP 1: CHOOSE COMPUTE BACKEND MODE
echo ======================================================================
echo   [1] Auto     - Best available GPU (ROCm / DirectML / CUDA) or CPU
echo   [2] GPU      - Hardware Accelerated GPU (AMD DirectML / ROCm / CUDA)
echo   [3] AMD ROCm - ROCm HIP Native / DirectML Bridge (ROCm 7.x ready)
echo   [4] CPU Only - Safe multi-core CPU execution
echo.
set "MODE_CHOICE="
set /p MODE_CHOICE="Select Compute Mode [1-4, default=1]: "
if "%MODE_CHOICE%"=="" set "MODE_CHOICE=1"

set "DEVICE_ARG=auto"
if "%MODE_CHOICE%"=="1" set "DEVICE_ARG=auto"
if "%MODE_CHOICE%"=="2" set "DEVICE_ARG=gpu"
if "%MODE_CHOICE%"=="3" set "DEVICE_ARG=rocm"
if "%MODE_CHOICE%"=="4" set "DEVICE_ARG=cpu"

echo.
echo ======================================================================
echo STEP 2: CHOOSE TRAINING QUALITY PRESET
echo ======================================================================
echo   [1] Minimal     - Fast validation run (~10-20 min, 15k steps, 3k clips)
echo   [2] Medium      - Balanced everyday wake word (~1 hour, 100k steps, 20k clips)
echo   [3] High        - Production accuracy (~2-4 hours, 350k steps, 50k clips, 64d x2)
echo   [4] Ultra High  - Industrial Grade / Overnight (Several hours, 850k steps, 100k clips, 128d x3)
echo   [5] Custom      - Use exact manual values saved in config.py
echo.
set "QUALITY_CHOICE="
set /p QUALITY_CHOICE="Select Training Quality [1-5, default=3]: "
if "%QUALITY_CHOICE%"=="" set "QUALITY_CHOICE=3"

set "PRESET_ARG=HIGH"
if "%QUALITY_CHOICE%"=="1" set "PRESET_ARG=MINIMAL"
if "%QUALITY_CHOICE%"=="2" set "PRESET_ARG=MEDIUM"
if "%QUALITY_CHOICE%"=="3" set "PRESET_ARG=HIGH"
if "%QUALITY_CHOICE%"=="4" set "PRESET_ARG=ULTRA_HIGH"
if "%QUALITY_CHOICE%"=="5" set "PRESET_ARG=CUSTOM"

echo.
echo ======================================================================
echo STEP 3: CHOOSE PIPELINE ACTION
echo ======================================================================
echo   [1] Full Training Pipeline (Generate + Augment + Train + Export)
echo   [2] Dry-Run Check Only (Validate config, datasets, and GPU without training)
echo   [3] Resume Training Stage Only (--train)
echo   [4] Verify Existing Exported ONNX Model (--verify)
echo   [5] Launch Live Microphone Tester (test_mic.py)
echo   [6] Open WakeStack Studio GUI (Visual Word Configurator)
echo.
set "ACT_CHOICE="
set /p ACT_CHOICE="Select Action [1-6, default=1]: "
if "%ACT_CHOICE%"=="" set "ACT_CHOICE=1"

echo.
if "%ACT_CHOICE%"=="6" (
    call "%~dp0gui.bat"
    set "EXIT_CODE=!errorlevel!"
    goto :done
)
if "%ACT_CHOICE%"=="5" (
    "%VENV_PY%" test_mic.py
    set "EXIT_CODE=!errorlevel!"
    goto :done
)

set "STAGE_ARG=--all"
if "%ACT_CHOICE%"=="2" set "STAGE_ARG=--dry-run"
if "%ACT_CHOICE%"=="3" set "STAGE_ARG=--train"
if "%ACT_CHOICE%"=="4" set "STAGE_ARG=--verify"

echo Running: "%VENV_PY%" pipeline.py %STAGE_ARG% --device %DEVICE_ARG% --preset %PRESET_ARG%
echo.
"%VENV_PY%" pipeline.py %STAGE_ARG% --device %DEVICE_ARG% --preset %PRESET_ARG%
set "EXIT_CODE=!errorlevel!"

:done
if %EXIT_CODE% neq 0 (
    color 0C
    echo.
    echo ======================================================================
    echo [ERROR] Pipeline stopped with exit code %EXIT_CODE%. Check logs above.
    echo ======================================================================
    if "%CLI_MODE%"=="0" pause
    exit /b %EXIT_CODE%
)

echo.
echo ======================================================================
echo [SUCCESS] Operation Completed Cleanly!
echo ======================================================================
echo.
if "%CLI_MODE%"=="0" pause
exit /b 0
