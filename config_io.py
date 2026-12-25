"""
=============================================================================
WakeStack Config Reader / Writer & Environment Inspection Helpers
=============================================================================
Safely reads and updates `config.py` in-place while preserving comments,
QUALITY_PRESETS definitions, and helper functions (`apply_preset`).
=============================================================================
"""

from __future__ import annotations

import ast
import importlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.py"


def load_config_state() -> Dict[str, Any]:
    """Reload `config.py` and return current editable field values."""
    import config

    importlib.reload(config)
    return {
        "TARGET_PHRASES": list(config.TARGET_PHRASES),
        "MODEL_NAME": str(config.MODEL_NAME),
        "COMPUTE_MODE": str(getattr(config, "COMPUTE_MODE", "AUTO")).upper(),
        "PRESET": str(config.PRESET).upper(),
        "STEPS": int(config.STEPS),
        "N_SAMPLES": int(config.N_SAMPLES),
        "N_SAMPLES_VAL": int(config.N_SAMPLES_VAL),
        "AUGMENTATION_ROUNDS": int(config.AUGMENTATION_ROUNDS),
        "MODEL_TYPE": str(config.MODEL_TYPE),
        "LAYER_SIZE": int(config.LAYER_SIZE),
        "N_BLOCKS": int(getattr(config, "N_BLOCKS", 1)),
        "TTS_BATCH_SIZE": int(config.TTS_BATCH_SIZE),
        "AUGMENTATION_BATCH_SIZE": int(config.AUGMENTATION_BATCH_SIZE),
        "CUSTOM_NEGATIVE_PHRASES": list(config.CUSTOM_NEGATIVE_PHRASES),
        "MAX_NEGATIVE_WEIGHT": int(config.MAX_NEGATIVE_WEIGHT),
        "TARGET_ACCURACY": float(config.TARGET_ACCURACY),
        "TARGET_RECALL": float(config.TARGET_RECALL),
        "TARGET_FALSE_POSITIVES_PER_HOUR": float(config.TARGET_FALSE_POSITIVES_PER_HOUR),
        "AUTO_EXPORT": bool(config.AUTO_EXPORT),
        "AUTO_VERIFY": bool(config.AUTO_VERIFY),
        "AUTO_CLEAN_CLIPS": bool(config.AUTO_CLEAN_CLIPS),
        "ACAV100M_FEATURES_PATH": str(config.ACAV100M_FEATURES_PATH),
        "VALIDATION_FEATURES_PATH": str(config.VALIDATION_FEATURES_PATH),
        "PIPER_GENERATOR_PATH": str(config.PIPER_GENERATOR_PATH),
        "RIR_PATHS": list(config.RIR_PATHS),
    }


def parse_phrase_block(raw_text: str) -> List[str]:
    """Parse newline- or comma-separated phrases into a clean deduplicated list."""
    items: List[str] = []
    seen = set()
    for line in (raw_text or "").splitlines():
        for part in line.split(","):
            cleaned = " ".join(part.strip().split())
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                items.append(cleaned)
    return items


def sanitize_model_name(raw_name: str) -> str:
    """Convert arbitrary label into a valid lowercase Python identifier for MODEL_NAME."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", (raw_name or "").strip().lower()).strip("_")
    if not cleaned:
        cleaned = "custom_wake_word"
    if cleaned[0].isdigit():
        cleaned = "m_" + cleaned
    return cleaned


def _format_string_list(values: List[str], indent: str = "    ") -> str:
    if not values:
        return "[]"
    lines = ["["]
    for item in values:
        lines.append(f"{indent}{repr(str(item))},")
    lines.append("]")
    return "\n".join(lines)


def _replace_top_level_assignment(source: str, var_name: str, rhs_code: str) -> str:
    """
    Replace a top-level assignment `VAR_NAME = ...` cleanly using AST span detection
    so multi-line lists and inline comments remain untouched elsewhere.
    """
    tree = ast.parse(source)
    target_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    target_node = node
                    break
        if target_node is not None:
            break

    lines = source.splitlines(keepends=True)
    if target_node is None:
        return source

    start_idx = target_node.lineno - 1
    end_idx = (target_node.end_lineno or target_node.lineno) - 1

    # Preserve line ending style
    line_ending = "\r\n" if lines[start_idx].endswith("\r\n") else "\n"
    replacement = f"{var_name} = {rhs_code}{line_ending}"
    updated_lines = lines[:start_idx] + [replacement] + lines[end_idx + 1 :]
    return "".join(updated_lines)


def save_config_state(values: Dict[str, Any], config_path: Path = CONFIG_PATH) -> None:
    """
    Validate and write updated user configuration back into `config.py`.
    Supports updating wake phrases, model name, compute mode, quality preset,
    custom hyperparameters, and post-training flags.
    """
    target_phrases = [str(p).strip() for p in values.get("TARGET_PHRASES", []) if str(p).strip()]
    if not target_phrases:
        raise ValueError("Please enter at least one target wake word phrase.")

    model_name = str(values.get("MODEL_NAME", "")).strip()
    if not model_name or not model_name.isidentifier():
        raise ValueError(
            f"Model Name '{model_name}' must be a valid identifier (letters, digits, underscores; cannot start with a digit)."
        )

    compute_mode = str(values.get("COMPUTE_MODE", "AUTO")).strip().upper()
    preset = str(values.get("PRESET", "HIGH")).strip().upper()

    source = config_path.read_text(encoding="utf-8")

    replacements = {
        "TARGET_PHRASES": _format_string_list(target_phrases),
        "MODEL_NAME": repr(model_name),
        "COMPUTE_MODE": f'os.environ.get("WAKESTACK_DEVICE", {repr(compute_mode)})',
        "PRESET": f'os.environ.get("WAKESTACK_PRESET", {repr(preset)}).strip().upper()',
        "STEPS": str(max(100, int(values["STEPS"]))),
        "N_SAMPLES": str(max(10, int(values["N_SAMPLES"]))),
        "N_SAMPLES_VAL": str(max(10, int(values["N_SAMPLES_VAL"]))),
        "AUGMENTATION_ROUNDS": str(max(1, int(values["AUGMENTATION_ROUNDS"]))),
        "MODEL_TYPE": repr(str(values.get("MODEL_TYPE", "dnn")).strip().lower()),
        "LAYER_SIZE": str(max(8, int(values["LAYER_SIZE"]))),
        "N_BLOCKS": str(max(1, int(values.get("N_BLOCKS", 1)))),
        "TTS_BATCH_SIZE": str(max(1, int(values["TTS_BATCH_SIZE"]))),
        "AUGMENTATION_BATCH_SIZE": str(max(1, int(values["AUGMENTATION_BATCH_SIZE"]))),
        "CUSTOM_NEGATIVE_PHRASES": _format_string_list(
            [str(p).strip() for p in values.get("CUSTOM_NEGATIVE_PHRASES", []) if str(p).strip()]
        ),
        "MAX_NEGATIVE_WEIGHT": str(max(1, int(values["MAX_NEGATIVE_WEIGHT"]))),
        "TARGET_ACCURACY": str(float(values["TARGET_ACCURACY"])),
        "TARGET_RECALL": str(float(values["TARGET_RECALL"])),
        "TARGET_FALSE_POSITIVES_PER_HOUR": str(float(values["TARGET_FALSE_POSITIVES_PER_HOUR"])),
        "AUTO_EXPORT": repr(bool(values["AUTO_EXPORT"])),
        "AUTO_VERIFY": repr(bool(values["AUTO_VERIFY"])),
        "AUTO_CLEAN_CLIPS": repr(bool(values["AUTO_CLEAN_CLIPS"])),
    }

    updated = source
    for key, rhs in replacements.items():
        updated = _replace_top_level_assignment(updated, key, rhs)

    # Syntax-verify before writing to disk
    ast.parse(updated)
    config_path.write_text(updated, encoding="utf-8")


def check_environment_status() -> Dict[str, Any]:
    """Check required base ONNX encoders, Piper TTS files, impulses, and ACAV datasets."""
    import config

    importlib.reload(config)
    res_dir = PROJECT_ROOT / "openwakeword" / "openwakeword" / "resources" / "models"
    piper_dir = Path(config.PIPER_GENERATOR_PATH) / "models"
    acav = Path(config.ACAV100M_FEATURES_PATH)
    val = Path(config.VALIDATION_FEATURES_PATH)

    rir_count = 0
    for rp in config.RIR_PATHS:
        p = Path(rp)
        if p.is_dir():
            rir_count += len(list(p.glob("*.wav")))

    export_dir = Path(config.EXPORT_DIR)
    exported = sorted([p.name for p in export_dir.glob("*.onnx")]) if export_dir.is_dir() else []

    return {
        "encoders_ok": (res_dir / "melspectrogram.onnx").is_file() and (res_dir / "embedding_model.onnx").is_file(),
        "piper_ok": (piper_dir / "en-us-libritts-high.pt").is_file() and (piper_dir / "en-us-libritts-high.pt.json").is_file(),
        "rir_count": rir_count,
        "acav_ok": acav.is_file() and acav.stat().st_size >= 1_000_000_000,
        "acav_gb": round(acav.stat().st_size / (1024 ** 3), 2) if acav.is_file() else 0.0,
        "val_ok": val.is_file() and val.stat().st_size > 1000,
        "val_mb": round(val.stat().st_size / (1024 ** 2), 1) if val.is_file() else 0.0,
        "exported_models": exported,
    }
