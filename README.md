<div align="center">

# ⚡ WakeStack

### Custom Wake Word Training Suite (GPU / ROCm / DirectML / CPU)

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![openWakeWord](https://img.shields.io/badge/openWakeWord-v0.6.0-blue)](https://github.com/dscripka/openWakeWord)
[![PyTorch](https://img.shields.io/badge/PyTorch-DirectML%20%7C%20ROCm%20%7C%20CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey.svg)]()

**WakeStack** is a streamlined visual (`gui.bat`) and CLI/CUI (`train.bat`) automated suite for training high-accuracy, production-grade custom wake words using **openWakeWord** and **Piper TTS**.

*Designed from the ground up to run both on standard low-end CPUs AND hardware-accelerated GPUs (AMD DirectML, AMD ROCm 7.x, Intel Arc, NVIDIA CUDA) with built-in 4 GB VRAM protection.*

</div>

---

## 🌟 Why WakeStack?

Most wake word training tools either require heavy cloud subscriptions, break frequently in Google Colab disconnects, or demand multi-gigabyte browser GUIs that starve system RAM during training.

**WakeStack is built for speed, flexibility, and zero bloat:**
- 🖥️ **Visual Studio GUI (`gui.bat`) + CUI/CLI (`train.bat`)**: Configure target wake words, phonetic variants, custom negatives, compute modes, and quality presets visually in **WakeStack Studio**, then train directly in the live console or open `train.bat`.
- ⚡ **Multi-Backend Acceleration**: Supports **AMD DirectML** (RX 6000/7000 on Windows), **AMD ROCm 7.x**, **NVIDIA CUDA**, and pure **CPU** fallback with automatic 4 GB VRAM guards.
- 🎯 **Safe In-Place Configuration (`config.py`)**: Changes made in WakeStack Studio write directly to `config.py` with syntax validation so `train.bat` and `pipeline.py` always stay in sync.
- 🔁 **4 Quality Presets**: Choose `Minimal`, `Medium` (~1h), `High` (2-4h), or `Ultra High / Industrial Grade` (overnight multi-block).
- 🎙️ **Live Console Microphone Tester (`test_mic.py`)**: Speak into your microphone and watch live volume & confidence meters in real time.
- 🧹 **1-Click Cache Cleaner (`clean.bat`)**: Safely reclaims gigabytes of temporary training clips without touching your trained models or datasets.

---

## 💻 Minimum System Requirements

WakeStack is engineered to run on modest consumer hardware:

| Component | Minimum Specification | Recommended Specification |
| :--- | :--- | :--- |
| **Operating System** | Windows 10 / 11 (64-bit) or Linux | Windows 10 / 11 or Ubuntu 20.04+ |
| **Processor (CPU)** | Dual-Core 64-bit CPU | 4+ Cores (Core i5/i7 or AMD Ryzen) |
| **System Memory (RAM)** | 8 GB | 16 GB |
| **Graphics (GPU)** | *None required* (CPU-only supported) | NVIDIA GPU with CUDA (optional) |
| **Free Storage** | ~20 GB (for 2,000h negative dataset) | SSD with 25+ GB free space |
| **Python** | Python 3.9, 3.10, or 3.11 | Python 3.10 |

---

## 🚀 Quickstart Guide

### 1. Clone & Setup
Clone the repository and run the 1-click environment installer:

```bash
git clone https://github.com/shazeb-s-a-k/WakeStack.git
cd WakeStack
```

On Windows, double-click **`setup.bat`** (or run manually):
```cmd
python -m venv venv
call venv\Scripts\activate.bat
pip install -r requirements.txt
pip install -e openwakeword
python setup_resources.py
```

### 2. Download Training Datasets (One-Time)
To train models with near-zero false positive rates, WakeStack uses precomputed feature embeddings (2,000 hours of background speech/noise from the ACAV100M dataset):

```cmd
python download_datasets.py
```
*(Automatically downloads `openwakeword_features_ACAV100M_2000_hrs_16bit.npy` and `validation_set_features.npy` directly from Hugging Face with real-time progress bars).*

---

## 🎙️ Training Any Wake Word in 3 Steps

### Step 1: Configure Visually in WakeStack Studio (`gui.bat`) or `config.py`
Double-click **`gui.bat`** (or run `python gui.py`) to open **WakeStack Studio**:
1. Type your wake word phrases & phonetic variants (one per line) and set a **Model Name** (`Auto From Phrase` builds a valid identifier automatically).
2. Pick your **Compute Mode** (`AUTO`, `GPU`, `AMD ROCm`, `DirectML`, `CUDA`, `CPU`) and **Quality Preset** (`Minimal`, `Medium`, `High`, `Ultra High`, or `Custom`).
3. Click **`1. Configure (Save config.py)`** to save cleanly to `config.py` — or click **`2. Configure & Dry-Run`**, **`Start Training Here`**, or **`Launch train.bat Terminal`**.

*(You can still edit [`config.py`](config.py) directly if you prefer headless text editing.)*

### Step 2: Run Training
Double-click **`train.bat`** or run in your terminal:
```cmd
train.bat
```
WakeStack will automatically execute all 4 stages:
1. **Voice Synthesis**: Generates diverse synthetic voice samples using Piper TTS.
2. **Acoustic Augmentation**: Adds room impulse responses (reverb) and background noise.
3. **Model Training**: Trains the DNN classifier on 2,000 hours of negative audio features.
4. **Export & Verification**: Verifies the ONNX execution graph and saves completed models to [`exported_models/`](exported_models/).

### Step 3: Test Live with Your Microphone!
Speak your wake word directly into your microphone to verify detection:
```cmd
venv\Scripts\activate.bat
python test_mic.py
```
You will see a live console meter showing volume and detection probability in real time:
```text
Vol: [#####     ] | Score: [====================] 0.98  <=== *** WAKE WORD DETECTED! *** [14:20:15]
```

---

## 📁 Repository Structure

```
WakeStack/
├── config.py                 # Primary user configuration & quality presets
├── config_io.py              # AST-safe config.py reader/writer & environment checker
├── gui.py                    # WakeStack Studio Tkinter GUI
├── gui.bat                   # 1-Click WakeStack Studio launcher
├── hardware_accel.py         # Unified ROCm 7.x / DirectML / CUDA / CPU hardware resolver
├── train.bat                 # Interactive 1-Click GPU/CPU & Quality Preset launcher
├── test_mic.py               # Live real-time microphone tester
├── clean.bat                 # 1-Click cache cleaner to reclaim disk space
├── setup.bat                 # Interactive 1-Click GPU (DirectML/ROCm/CUDA) or CPU setup
├── pipeline.py               # Master training engine & orchestrator (--device, --preset)
├── verify.py                 # ONNXRuntime (GPU/CPU) & openWakeWord model validator
├── clean_cache.py            # Cache cleaner utility (preserves models)
├── setup_resources.py        # Downloader for base audio encoders & Piper TTS
├── download_datasets.py      # Downloader for Hugging Face ACAV100M datasets
├── requirements.txt          # Core dependencies
├── requirements-rocm7.txt    # AMD ROCm 7.2+ native wheel profile (Python 3.12+ RDNA3/4)
├── exported_models/          # Your finished .onnx and .tflite models
├── piper_sample_generator/   # Piper TTS synthetic voice engine & impulse filters
└── openwakeword/             # Core openWakeWord framework (Windows + GPU patched)
```

---

## ⚡ Compute Backends & Quality Presets (`train.bat`)

WakeStack automatically probes your hardware and lets you select both your compute mode and training quality tier interactively when running `train.bat` (or non-interactively via `python pipeline.py --device <mode> --preset <tier>`):

### Supported Compute Modes (`--device`)
- **`auto` / `gpu`**: Automatically activates native **AMD ROCm HIP (`7.x`)**, **NVIDIA CUDA**, or **Windows DirectML** (`DmlExecutionProvider` for `melspectrogram.onnx` & `embedding_model.onnx` + DirectML-compatible DNN training), with automatic 4 GB VRAM batch guards and CPU fallback for unsupported ops (e.g., VITS TTS / LSTM cells on DirectML).
- **`rocm`**: Targets AMD ROCm HIP (`ROCMExecutionProvider` + HIP PyTorch) and automatically bridges via Windows DirectML when running on Windows RDNA 2 GPUs (e.g., RX 6500 XT).
- **`cpu`**: Pure multi-core CPU fallback for portability on any PC.

### Training Quality Presets (`--preset`)
1. **`MINIMAL`** — Fast pipeline check (~10–20 min | 15,000 steps, 3,000 samples, `32`-dim, `1` block)
2. **`MEDIUM`** — Balanced everyday accuracy (~1 hour | 100,000 steps, 20,000 samples, `32`-dim, `1` block)
3. **`HIGH`** — Production standard (~2–4 hours | 350,000 steps, 50,000 samples, `64`-dim, `2` blocks)
4. **`ULTRA_HIGH`** — Industrial grade overnight run (multi-hour | 850,000 steps, 100,000 samples, `128`-dim, `3` blocks, `8x` augmentation, strict `0.10` FP/hr target)

---

## 🧹 Reclaiming Disk Space (`clean.bat`)

During synthetic generation, openWakeWord generates temporary `.wav` audio clips and feature files (~2 to 5 GB per training run). Additionally, initial setup downloads large negative datasets (~17.5 GB). WakeStack provides a fast, interactive 1-click cleaner to reclaim disk space:

- **Interactive Cleaner**: Double-click **`clean.bat`** and choose what to reclaim:
  - **[1] Intermediate Training Cache only**: Removes generated `.wav` voice clips and `.npy` cache while preserving datasets and models (~2-5 GB).
  - **[2] Setup Downloaded Datasets only**: Removes ACAV100M 2,000h and validation `.npy` files (~17.5 GB). Can be re-downloaded anytime with `python download_datasets.py`.
  - **[3] Everything**: Cleans both intermediate cache and downloaded datasets for maximum disk reclamation (~20+ GB).
- **Automated**: Set `AUTO_CLEAN_CLIPS = True` in `config.py` to auto-clean intermediate clips after training completes.
- **CLI Usage**:
  ```cmd
  python clean_cache.py --all        # Cleans all intermediate model caches
  python clean_cache.py --datasets   # Cleans setup-downloaded datasets
  python clean_cache.py --full       # Cleans both cache and datasets
  ```

> **Safety Guarantee**: The cleaner will **NEVER** delete your finished trained `.onnx` and `.tflite` models in [`exported_models/`](exported_models/). Fast native deletion clears 100k+ files in seconds without freezing.

---

## 🤖 Deploying Your Model (SHAVIS, Home Assistant, Python)

Once trained, your ready-to-use model will be in:
`exported_models/<MODEL_NAME>.onnx`

### Python Integration Example:
```python
import numpy as np
from openwakeword.model import Model

# Load your custom model
oww = Model(
    wakeword_models=["exported_models/hey_computer.onnx"],
    inference_framework="onnx"
)

# Feed 16kHz, 16-bit mono audio in 1280-sample chunks (80 ms)
audio_chunk = np.zeros(1280, dtype=np.int16)
predictions = oww.predict(audio_chunk)

if predictions.get("hey_computer", 0.0) >= 0.5:
    print("Wake word detected!")
```

---

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgements

- [openWakeWord](https://github.com/dscripka/openWakeWord) by David Scripka
- [Piper](https://github.com/rhasspy/piper) by Rhasspy / Michael Hansen
