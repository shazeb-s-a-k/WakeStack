"""
=============================================================================
                  Wake Word Training Configuration File
=============================================================================
To train a new custom wake word:
  1. Set TARGET_PHRASES to your desired wake word (e.g., ["hey jarvis"]).
  2. Set MODEL_NAME to your model's identifier (e.g., "hey_jarvis").
  3. (Optional) Adjust PRESET or fine-tune hyperparameters below.
  4. Run `train.bat` or `python pipeline.py`.
=============================================================================
"""

import os
from pathlib import Path

# Base directories (dynamically detected)
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
EXPORT_DIR = BASE_DIR / "exported_models"

# ===========================================================================
# 1. CORE WAKE WORD SETTINGS (EDIT THESE FOR NEW WAKE WORDS)
# ===========================================================================

# The target wake word phrase(s) to train on.
# You can provide multiple spelling or phonetic variations for better accuracy.
# Examples:
#   TARGET_PHRASES = ["hey shavis", "hey shahvis"]
#   TARGET_PHRASES = ["hey computer"]
#   TARGET_PHRASES = ["activate assistant"]
TARGET_PHRASES = [
    "hey shazeb",
    "hey shahzeb",
    "hey shazaib",
    "hey shahzaib",
    "hi shahzeb",
    "hi shazeb",
    "hey shahzaib",
]

# Output model name (without file extension).
# Used for the generated .onnx and .tflite files (e.g., hey_shavis.onnx).
MODEL_NAME = "hey_shavis_v3"

# ===========================================================================
# 2. COMPUTE BACKEND & TRAINING QUALITY PRESETS
# ===========================================================================
# Compute backend selection:
#   "AUTO"     : Automatically picks best GPU (ROCm HIP / NVIDIA CUDA / Windows DirectML), or CPU fallback
#   "GPU"      : Prefer GPU acceleration (AMD DirectML, AMD ROCm, or NVIDIA CUDA)
#   "ROCM"     : Prefer AMD ROCm (HIP / ROCMExecutionProvider; bridges to DirectML on Windows Navi GPUs)
#   "DIRECTML" : Windows DirectML GPU backend (AMD RX 6000/7000, Intel Arc, DX12)
#   "CUDA"     : NVIDIA CUDA backend
#   "CPU"      : Force CPU-only execution (safe fallback for any PC)
COMPUTE_MODE = os.environ.get("WAKESTACK_DEVICE", "AUTO")

# Quality Presets (can be overridden interactively via train.bat or --preset):
#   "MINIMAL"    : Fast pipeline smoke/validation run (~10-20 min)
#   "MEDIUM"     : Balanced everyday wake word (~1 hour)
#   "HIGH"       : High-accuracy production model (~2-4 hours)
#   "ULTRA_HIGH" : Industrial grade overnight run (multi-hour, deep network, max false-positive rejection)
#   "CUSTOM"     : Use manual hyperparameter values defined below
QUALITY_PRESETS = {
    "MINIMAL": {
        "label": "Minimal (Fast validation run, ~10-20 min)",
        "STEPS": 15000,
        "N_SAMPLES": 3000,
        "N_SAMPLES_VAL": 1000,
        "AUGMENTATION_ROUNDS": 2,
        "MODEL_TYPE": "dnn",
        "LAYER_SIZE": 32,
        "N_BLOCKS": 1,
        "MAX_NEGATIVE_WEIGHT": 500,
        "TARGET_ACCURACY": 0.55,
        "TARGET_RECALL": 0.30,
        "TARGET_FALSE_POSITIVES_PER_HOUR": 0.5,
    },
    "MEDIUM": {
        "label": "Medium (~1 hour balanced quality)",
        "STEPS": 100000,
        "N_SAMPLES": 20000,
        "N_SAMPLES_VAL": 2500,
        "AUGMENTATION_ROUNDS": 3,
        "MODEL_TYPE": "dnn",
        "LAYER_SIZE": 32,
        "N_BLOCKS": 1,
        "MAX_NEGATIVE_WEIGHT": 1000,
        "TARGET_ACCURACY": 0.65,
        "TARGET_RECALL": 0.35,
        "TARGET_FALSE_POSITIVES_PER_HOUR": 0.25,
    },
    "HIGH": {
        "label": "High (Production standard, ~2-4 hours)",
        "STEPS": 350000,
        "N_SAMPLES": 50000,
        "N_SAMPLES_VAL": 5000,
        "AUGMENTATION_ROUNDS": 5,
        "MODEL_TYPE": "dnn",
        "LAYER_SIZE": 64,
        "N_BLOCKS": 2,
        "MAX_NEGATIVE_WEIGHT": 1200,
        "TARGET_ACCURACY": 0.72,
        "TARGET_RECALL": 0.45,
        "TARGET_FALSE_POSITIVES_PER_HOUR": 0.15,
    },
    "ULTRA_HIGH": {
        "label": "Ultra High / Industrial Grade (Several hours / Overnight)",
        "STEPS": 850000,
        "N_SAMPLES": 100000,
        "N_SAMPLES_VAL": 10000,
        "AUGMENTATION_ROUNDS": 8,
        "MODEL_TYPE": "dnn",
        "LAYER_SIZE": 128,
        "N_BLOCKS": 3,
        "MAX_NEGATIVE_WEIGHT": 1600,
        "TARGET_ACCURACY": 0.78,
        "TARGET_RECALL": 0.55,
        "TARGET_FALSE_POSITIVES_PER_HOUR": 0.10,
    },
}

PRESET = os.environ.get("WAKESTACK_PRESET", "HIGH").strip().upper()

# ===========================================================================
# 3. HYPERPARAMETERS (Auto-populated from PRESET, or customized below)
# ===========================================================================
# Defaults for CUSTOM mode:
STEPS = 350000
N_SAMPLES = 50000
N_SAMPLES_VAL = 5000
AUGMENTATION_ROUNDS = 5
MODEL_TYPE = "dnn"          # "dnn" (recommended for GPU/DirectML/ROCm & edge) or "rnn"
LAYER_SIZE = 64             # Hidden layer dimension (32, 64, or 128)
N_BLOCKS = 2                # Residual MLP blocks (1=compact, 2=high, 3=industrial grade)

# Batch sizes for synthetic generation & augmentation
TTS_BATCH_SIZE = 50
AUGMENTATION_BATCH_SIZE = 50

# Custom negative phrases to prevent false activations.
# Phrases that sound somewhat similar to your target phrase, but should NOT trigger the wake word.
# Example for "hey shavis": ["hey sam", "hey charlie", "hey show me", "hey save this"]
CUSTOM_NEGATIVE_PHRASES = [
    "hey show me",
    "hey save this",
    "hey charlie",
    "hey sam",
]

# Optimization and Thresholds
MAX_NEGATIVE_WEIGHT = 1200
TARGET_ACCURACY = 0.72
TARGET_RECALL = 0.45
TARGET_FALSE_POSITIVES_PER_HOUR = 0.15


def apply_preset(preset_name: str) -> str:
    """Apply a named quality preset (supports aliases FAST_TEST/PRODUCTION/ULTRA)."""
    global PRESET, STEPS, N_SAMPLES, N_SAMPLES_VAL, AUGMENTATION_ROUNDS
    global MODEL_TYPE, LAYER_SIZE, N_BLOCKS
    global MAX_NEGATIVE_WEIGHT, TARGET_ACCURACY, TARGET_RECALL, TARGET_FALSE_POSITIVES_PER_HOUR

    aliases = {
        "FAST_TEST": "MINIMAL",
        "FAST": "MINIMAL",
        "MIN": "MINIMAL",
        "1": "MINIMAL",
        "MED": "MEDIUM",
        "2": "MEDIUM",
        "PRODUCTION": "HIGH",
        "3": "HIGH",
        "ULTRA": "ULTRA_HIGH",
        "INDUSTRIAL": "ULTRA_HIGH",
        "ULTRAHIGH": "ULTRA_HIGH",
        "ULTRA-HIGH": "ULTRA_HIGH",
        "4": "ULTRA_HIGH",
    }
    key = str(preset_name or PRESET).strip().upper()
    key = aliases.get(key, key)
    if key == "CUSTOM":
        PRESET = "CUSTOM"
        return PRESET
    if key not in QUALITY_PRESETS:
        raise ValueError(
            f"Unknown quality preset '{preset_name}'. Valid options: {', '.join(list(QUALITY_PRESETS.keys()) + ['CUSTOM'])}"
        )

    cfg = QUALITY_PRESETS[key]
    PRESET = key
    STEPS = cfg["STEPS"]
    N_SAMPLES = cfg["N_SAMPLES"]
    N_SAMPLES_VAL = cfg["N_SAMPLES_VAL"]
    AUGMENTATION_ROUNDS = cfg["AUGMENTATION_ROUNDS"]
    MODEL_TYPE = cfg["MODEL_TYPE"]
    LAYER_SIZE = cfg["LAYER_SIZE"]
    N_BLOCKS = cfg["N_BLOCKS"]
    MAX_NEGATIVE_WEIGHT = cfg["MAX_NEGATIVE_WEIGHT"]
    TARGET_ACCURACY = cfg["TARGET_ACCURACY"]
    TARGET_RECALL = cfg["TARGET_RECALL"]
    TARGET_FALSE_POSITIVES_PER_HOUR = cfg["TARGET_FALSE_POSITIVES_PER_HOUR"]
    return PRESET


apply_preset(PRESET)

# ===========================================================================
# 4. DATASET & RESOURCE PATHS
# ===========================================================================
# Pre-computed negative background feature dataset (ACAV100M 2,000 hours)
ACAV100M_FEATURES_PATH = str(BASE_DIR / "openwakeword_features_ACAV100M_2000_hrs_16bit.npy")

# Pre-computed false positive validation dataset
VALIDATION_FEATURES_PATH = str(BASE_DIR / "validation_set_features.npy")

# Synthetic voice generator (Piper TTS)
PIPER_GENERATOR_PATH = str(BASE_DIR / "piper_sample_generator")

# Room Impulse Response (RIR) acoustic filters for room reverb simulation
RIR_PATHS = [str(BASE_DIR / "piper_sample_generator" / "impulses")]

# Background noise directory (optional, leave empty if using ACAV100M)
BACKGROUND_PATHS = []
BACKGROUND_PATHS_DUPLICATION_RATE = []

# ===========================================================================
# 5. POST-TRAINING AUTOMATION
# ===========================================================================
# Automatically copy trained .onnx and .tflite models to `exported_models/`
AUTO_EXPORT = True

# Automatically run ONNX verification test after training finishes
AUTO_VERIFY = True

# Automatically clean up intermediate generated .wav audio clips after training
# Set to True if you want to save disk space (~5 GB) automatically once training succeeds
AUTO_CLEAN_CLIPS = False
