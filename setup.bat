@echo off
setlocal enabledelayedexpansion
title WakeStack Training Suite - 1-Click Setup
color 0B
cls
echo ======================================================================
echo              WAKESTACK TRAINING SUITE - 1-CLICK SETUP
echo ======================================================================
echo.

:: 1. Check Python installation
python --version >nul 2>&1
if %errorlevel% neq 0 (
    color 0C
    echo [ERROR] Python is not installed or not in your system PATH!
    echo Please install Python 3.10 (for DirectML/CPU) or 3.12 (for ROCm 7.2+ Windows) and try again.
    pause
    exit /b 1
)

:: 2. Create virtual environment if missing
if not exist "venv\Scripts\activate.bat" (
    echo [1/4] Creating virtual environment (venv)...
    python -m venv venv
    if %errorlevel% neq 0 (
        color 0C
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
) else (
    echo [1/4] Virtual environment already exists.
)

:: 3. Bind local venv Python reliably (works even if folder moved across drives)
echo [2/4] Activating virtual environment...
set "VENV_DIR=%~dp0venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VIRTUAL_ENV=%VENV_DIR%"
set "PATH=%VENV_DIR%\Scripts;%PATH%"
"%VENV_PY%" -m pip install --upgrade pip

:: 4. Select Hardware Acceleration Backend
echo.
echo ======================================================================
echo [3/4] SELECT ACCELERATOR BACKEND TO INSTALL
echo ======================================================================
echo   [1] AMD / Intel / DX12 Windows GPU (DirectML - Recommended for Windows, RX 6000/7000/Arc)
echo   [2] AMD ROCm 7.x Native HIP (Requires Python 3.12 + RDNA3/4 RX 7000/9000 GPU)
echo   [3] NVIDIA CUDA GPU (CUDA 12.1)
echo   [4] CPU Only (Universal Compatibility)
echo.
set "HW_CHOICE="
set /p HW_CHOICE="Select Backend [1-4, default=1]: "
if "%HW_CHOICE%"=="" set "HW_CHOICE=1"

"%VENV_PY%" -m pip install -r requirements.txt

if "%HW_CHOICE%"=="1" (
    echo.
    echo Installing DirectML GPU Stack (torch 2.4.1 + torch-directml + onnxruntime-directml)...
    "%VENV_PY%" -m pip uninstall -y onnxruntime >nul 2>&1
    "%VENV_PY%" -m pip install "torch==2.4.1" "torchaudio==2.4.1" "torchvision==0.19.1" "torch-directml==0.2.5.dev240914" "onnxruntime-directml==1.23.0" "numpy==1.26.4" "protobuf==3.20.3"
) else if "%HW_CHOICE%"=="2" (
    echo.
    echo Installing AMD ROCm 7.x Stack (Requires Python 3.12 + Windows ROCm 7.2+ RDNA3/4)...
    "%VENV_PY%" -m pip install -r requirements-rocm7.txt
) else if "%HW_CHOICE%"=="3" (
    echo.
    echo Installing NVIDIA CUDA Stack...
    "%VENV_PY%" -m pip install --index-url https://download.pytorch.org/whl/cu121 torch torchaudio torchvision
    "%VENV_PY%" -m pip install onnxruntime-gpu
) else (
    echo.
    echo Keeping CPU-only execution stack.
)

"%VENV_PY%" -m pip install --no-deps -e openwakeword

:: 5. Download base audio encoders
echo.
echo [4/4] Verifying base ONNX models and hardware plan...
"%VENV_PY%" setup_resources.py
"%VENV_PY%" hardware_accel.py auto

:: 6. Check dataset files
echo.
if not exist "openwakeword_features_ACAV100M_2000_hrs_16bit.npy" (
    color 0E
    echo ======================================================================
    echo [NOTICE] The 17 GB ACAV100M training dataset was not found locally.
    echo ======================================================================
    set /p download_now="Would you like to download it now from Hugging Face? [Y/N]: "
    if /i "%download_now%"=="Y" (
        python download_datasets.py
    ) else (
        echo You can download it anytime later by running: python download_datasets.py
    )
) else (
    echo [x] ACAV100M 2,000-hr dataset verified locally!
)

color 0A
echo.
echo ======================================================================
echo [SUCCESS] Environment is fully set up and ready!
echo ======================================================================
echo.
echo Next Steps:
echo   1. Edit `config.py` with your custom wake word.
echo   2. Double-click `train.bat` to pick CPU/GPU mode + Quality Preset.
echo   3. Test live on your mic with `python test_mic.py`.
echo.
pause
