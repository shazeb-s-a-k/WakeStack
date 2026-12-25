"""
=============================================================================
WakeStack Unified Hardware Accelerator & Backend Resolver
=============================================================================
Supports:
  1. AMD ROCm (PyTorch HIP + ROCMExecutionProvider, e.g., ROCm 7.x on RDNA3/4
     Windows Python 3.12+ or Linux/WSL2)
  2. Windows DirectML (torch-directml + onnxruntime-directml for AMD Radeon
     RX 6000/7000/etc., Intel Arc, and DX12 GPUs on Windows 10/11)
  3. NVIDIA CUDA (torch CUDA + CUDAExecutionProvider)
  4. Multi-core CPU (CPUExecutionProvider + PyTorch CPU)

Per-stage routing ensures stability and real speedups even on 4 GB VRAM cards
(such as AMD Radeon RX 6500 XT) where certain ops (e.g., VITS alignment or
fused LSTM cells) are unsupported on DirectML while ONNX feature extraction
runs 3x-6x faster on GPU.
=============================================================================
"""

from __future__ import annotations

import copy
import gc
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional

VALID_COMPUTE_MODES = ("auto", "gpu", "rocm", "directml", "cuda", "cpu")


def normalize_mode(mode: Optional[str]) -> str:
    """Normalize compute mode string from CLI, env, or config."""
    raw = (
        mode
        or os.environ.get("WAKESTACK_DEVICE")
        or os.environ.get("SHAVIS_TRAIN_DEVICE")
        or "auto"
    )
    cleaned = str(raw).strip().lower()
    aliases = {
        "dml": "directml",
        "amd": "gpu",
        "hip": "rocm",
        "rocm7": "rocm",
        "nvidia": "cuda",
    }
    cleaned = aliases.get(cleaned, cleaned)
    return cleaned if cleaned in VALID_COMPUTE_MODES else "auto"


def _detect_rocm_sdk() -> Dict[str, Any]:
    """Detect installed AMD ROCm SDK paths (Windows & Linux) without spawning blocking tools."""
    rocm_path = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or ""
    version = None

    if not rocm_path and platform.system() == "Windows":
        candidate_base = Path(r"C:\Program Files\AMD\ROCm")
        if candidate_base.exists():
            subdirs = sorted(
                [p for p in candidate_base.iterdir() if p.is_dir()],
                key=lambda p: p.name,
                reverse=True,
            )
            if subdirs:
                rocm_path = str(subdirs[0])
                version = subdirs[0].name
    elif not rocm_path and Path("/opt/rocm").exists():
        rocm_path = "/opt/rocm"

    if rocm_path and not version:
        p = Path(rocm_path)
        if p.name and any(ch.isdigit() for ch in p.name):
            version = p.name
        else:
            ver_file = p / ".info" / "version"
            if ver_file.exists():
                try:
                    version = ver_file.read_text(encoding="utf-8").strip()
                except OSError:
                    pass

    return {
        "installed": bool(rocm_path and Path(rocm_path).exists()),
        "path": rocm_path if rocm_path and Path(rocm_path).exists() else None,
        "version": version,
    }


def _detect_windows_gpu_vram_gb() -> tuple[Optional[str], Optional[float]]:
    """Fast registry lookup for primary Windows display adapter name and VRAM in GB."""
    if platform.system() != "Windows":
        return None, None
    try:
        import winreg

        base_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        best_name = None
        best_vram = 0.0
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_key) as root_k:
            for idx in range(16):
                try:
                    sub_name = winreg.EnumKey(root_k, idx)
                    if not sub_name.isdigit():
                        continue
                    with winreg.OpenKey(root_k, sub_name) as sub_k:
                        try:
                            desc, _ = winreg.QueryValueEx(sub_k, "DriverDesc")
                        except OSError:
                            continue
                        vram_bytes = 0
                        for val_name in (
                            "HardwareInformation.qwMemorySize",
                            "HardwareInformation.MemorySize",
                        ):
                            try:
                                val, _ = winreg.QueryValueEx(sub_k, val_name)
                                if isinstance(val, (bytes, bytearray)):
                                    vram_bytes = int.from_bytes(val[:8], "little", signed=False)
                                else:
                                    vram_bytes = int(val)
                                if vram_bytes > 0:
                                    break
                            except OSError:
                                pass
                        vram_gb = round(vram_bytes / (1024 ** 3), 2) if vram_bytes > 0 else 0.0
                        if "Basic Render" in str(desc):
                            continue
                        if best_name is None or vram_gb > best_vram:
                            best_name = str(desc)
                            best_vram = vram_gb
                except OSError:
                    break
        return best_name, (best_vram if best_vram > 0 else None)
    except Exception:
        return None, None


def detect_hardware() -> Dict[str, Any]:
    """Probe CPU, PyTorch ROCm/CUDA/DirectML, and ONNXRuntime providers."""
    info: Dict[str, Any] = {
        "os": platform.system(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 4,
        "torch_version": None,
        "cuda_available": False,
        "rocm_hip_version": None,
        "rocm_sdk": _detect_rocm_sdk(),
        "directml_available": False,
        "directml_device_name": None,
        "cuda_device_name": None,
        "vram_gb": None,
        "ort_providers": ["CPUExecutionProvider"],
        "active_gpu_backend": "cpu",
        "gpu_name": None,
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["rocm_hip_version"] = getattr(torch.version, "hip", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass

    try:
        import torch_directml

        if torch_directml.is_available() and torch_directml.device_count() > 0:
            info["directml_available"] = True
            raw_name = torch_directml.device_name(0)
            info["directml_device_name"] = str(raw_name).strip("\x00 ").strip()
    except Exception:
        pass

    try:
        import onnxruntime as ort

        info["ort_providers"] = list(ort.get_available_providers())
    except Exception:
        pass

    win_name, win_vram = _detect_windows_gpu_vram_gb()
    if info["vram_gb"] is None and win_vram is not None:
        info["vram_gb"] = win_vram

    if info["cuda_available"] and info["rocm_hip_version"]:
        info["active_gpu_backend"] = "rocm"
        info["gpu_name"] = info["cuda_device_name"] or win_name
    elif info["cuda_available"]:
        info["active_gpu_backend"] = "cuda"
        info["gpu_name"] = info["cuda_device_name"] or win_name
    elif info["directml_available"] or "DmlExecutionProvider" in info["ort_providers"]:
        info["active_gpu_backend"] = "directml"
        info["gpu_name"] = info["directml_device_name"] or win_name
    else:
        info["active_gpu_backend"] = "cpu"
        info["gpu_name"] = win_name

    return info


def get_onnx_providers(device_pref: Optional[str] = "auto", available: Optional[List[str]] = None) -> List[str]:
    """Return prioritized ONNXRuntime ExecutionProvider list filtered by installed providers."""
    mode = normalize_mode(device_pref)
    if available is None:
        try:
            import onnxruntime as ort

            available = list(ort.get_available_providers())
        except Exception:
            available = ["CPUExecutionProvider"]

    if mode == "cpu":
        return ["CPUExecutionProvider"]

    priority = [
        "ROCMExecutionProvider",
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    if mode == "directml":
        priority = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif mode == "rocm":
        priority = ["ROCMExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    elif mode == "cuda":
        priority = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    chosen = [p for p in priority if p in available]
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    return chosen


def get_torch_device(role: str = "classifier", mode: Optional[str] = "auto", model_type: str = "dnn"):
    """
    Resolve an explicit PyTorch torch.device for a specific pipeline role:
      - role="piper":      CUDA / ROCm GPU if native HIP/CUDA, else CPU (DirectML VITS aligns on CPU safely)
      - role="augment":    CUDA / ROCm GPU if native HIP/CUDA, else CPU (DirectML lacks complex FFT ops)
      - role="classifier": CUDA / ROCm GPU for all models; DirectML GPU for DNN when requested; CPU for LSTM/RNN on DML
    """
    import torch

    norm = normalize_mode(mode)
    if norm == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        is_hip = bool(getattr(torch.version, "hip", None))
        if norm in ("auto", "gpu") or (norm == "rocm" and is_hip) or (norm == "cuda" and not is_hip):
            return torch.device("cuda:0")

    # DirectML path for Windows AMD/Intel/DX12 GPUs
    if norm in ("auto", "gpu", "directml", "rocm"):
        try:
            import torch_directml

            if torch_directml.is_available() and torch_directml.device_count() > 0:
                if role == "classifier" and str(model_type).lower() != "rnn":
                    return torch_directml.device(0)
        except Exception:
            pass

    return torch.device("cpu")


def resolve_execution_plan(
    mode: Optional[str] = "auto",
    model_type: str = "dnn",
) -> Dict[str, Any]:
    """Build complete execution & VRAM-aware plan across TTS, Aug, ONNX Features, and Training."""
    hw = detect_hardware()
    norm = normalize_mode(mode)
    warnings: List[str] = []

    if norm == "rocm" and hw["active_gpu_backend"] != "rocm":
        sdk_ver = hw["rocm_sdk"].get("version")
        if hw["directml_available"]:
            sdk_txt = f"ROCm SDK {sdk_ver}" if sdk_ver else "ROCm SDK"
            warnings.append(
                f"{sdk_txt} detected, while active PyTorch uses Windows DirectML bridge "
                f"for {hw['gpu_name'] or 'AMD GPU'} (PyTorch ROCm HIP wheels require Python 3.12+ RDNA3/4 or Linux ROCm 7.x)."
            )
        else:
            warnings.append("Native PyTorch ROCm (HIP) runtime not active in this Python env; falling back to CPU.")

    if norm == "cuda" and hw["active_gpu_backend"] != "cuda":
        warnings.append("NVIDIA CUDA GPU not detected in PyTorch; falling back to best available backend.")

    if norm == "gpu" and hw["active_gpu_backend"] == "cpu":
        warnings.append("No GPU runtime (ROCm, DirectML, or CUDA) found in venv; falling back to CPU.")

    if hw["active_gpu_backend"] == "directml" and norm != "cpu" and str(model_type).lower() == "rnn":
        warnings.append(
            "DirectML does not natively support fused LSTM training kernels; "
            "ONNX feature extraction stays on GPU while RNN classifier steps run on CPU."
        )

    piper_dev = get_torch_device("piper", norm, model_type)
    aug_dev = get_torch_device("augment", norm, model_type)
    cls_dev = get_torch_device("classifier", norm, model_type)
    ort_providers = get_onnx_providers(norm, hw["ort_providers"])

    # Effective summary backend
    vram_gb = hw.get("vram_gb")
    low_vram = bool(vram_gb is not None and vram_gb <= 4.5)
    onnx_gpu = any(p in ("ROCMExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider") for p in ort_providers)

    if norm == "cpu":
        effective_backend = "cpu"
    elif hw["cuda_available"] and hw["rocm_hip_version"]:
        effective_backend = "rocm"
    elif hw["cuda_available"]:
        effective_backend = "cuda"
    elif onnx_gpu or is_directml_device(cls_dev):
        effective_backend = "directml"
    else:
        effective_backend = "cpu"

    return {
        "requested_mode": norm,
        "effective_backend": effective_backend,
        "hardware": hw,
        "ort_providers": ort_providers,
        "onnx_device_flag": "cpu" if norm == "cpu" or not onnx_gpu else "gpu",
        "piper_device": str(piper_dev),
        "augment_device": str(aug_dev),
        "classifier_device": str(cls_dev),
        "low_vram": low_vram,
        "recommended_val_batch_size": 2048 if low_vram else 8192,
        "recommended_embed_batch_size": 64 if low_vram else 128,
        "recommended_tts_batch_size": 32 if (low_vram and str(piper_dev) != "cpu") else 50,
        "warnings": warnings,
    }


def is_directml_device(device: Any) -> bool:
    """Return True if device points to DirectML PrivateUse1."""
    return "privateuseone" in str(device).lower() or "dml" in str(device).lower()


def empty_device_cache() -> None:
    """Safely release GPU allocator cache across CUDA, ROCm, and DirectML/CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def safe_deepcopy_model(model: Any, restore_device: Any = None) -> Any:
    """
    Deep-copy a PyTorch model cleanly via CPU so DirectML tensors never throw
    and GPU VRAM is not duplicated during checkpoint snapshots.
    """
    orig_device = None
    try:
        first_param = next(model.parameters(), None)
        if first_param is not None:
            orig_device = first_param.device
    except Exception:
        orig_device = restore_device

    model_cpu = model.to("cpu")
    cloned = copy.deepcopy(model_cpu)
    if orig_device is not None and str(orig_device) != "cpu":
        model.to(orig_device)
    return cloned


def format_hardware_banner(plan: Dict[str, Any]) -> str:
    """Return human-readable multi-line hardware summary for pipeline startup."""
    hw = plan["hardware"]
    rocm_sdk = hw["rocm_sdk"]
    sdk_str = (
        f"ROCm {rocm_sdk['version'] or 'Detected'} ({rocm_sdk['path']})"
        if rocm_sdk["installed"]
        else "Not installed"
    )
    gpu_str = hw.get("gpu_name") or "None detected"
    if hw.get("vram_gb"):
        gpu_str = f"{gpu_str} ({hw['vram_gb']} GB VRAM)"

    lines = [
        f"  Compute Request   : {plan['requested_mode'].upper()} -> Effective: {plan['effective_backend'].upper()}",
        f"  GPU Adapter       : {gpu_str}",
        f"  ROCm SDK Status   : {sdk_str}" + (f" | PyTorch HIP: {hw['rocm_hip_version']}" if hw["rocm_hip_version"] else ""),
        f"  ONNX Providers    : {', '.join(plan['ort_providers'])}",
        f"  Stage Devices     : Features={plan['onnx_device_flag'].upper()} | Piper={plan['piper_device']} | Classifier={plan['classifier_device']}",
    ]
    if plan["low_vram"]:
        lines.append(
            f"  4GB VRAM Guard    : ENABLED (val_batch={plan['recommended_val_batch_size']}, embed_batch={plan['recommended_embed_batch_size']})"
        )
    for w in plan["warnings"]:
        lines.append(f"  [NOTE] {w}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    req = sys.argv[1] if len(sys.argv) > 1 else "auto"
    p = resolve_execution_plan(req)
    print(format_hardware_banner(p))
