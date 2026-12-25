"""
=============================================================================
WakeStack Studio - Visual OpenWakeWord Configurator & Pipeline Launcher
=============================================================================
Provides a clean dark-themed GUI for configuring wake words, phonetic
variants, custom negatives, compute backend (Auto / GPU / ROCm / DirectML /
CUDA / CPU), quality presets (Minimal / Medium / High / Ultra High),
environment checks, dry-run validation, and launching training or `train.bat`.
=============================================================================
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import config_io
import hardware_accel

# Modern Dark Slate Palette
BG_ROOT = "#0b111a"
BG_CARD = "#121b28"
BG_INPUT = "#0d1520"
BG_CONSOLE = "#080d14"
BORDER_SUBTLE = "#223247"
ACCENT_CYAN = "#00c2e0"
ACCENT_CYAN_HOVER = "#26d7f2"
ACCENT_EMERALD = "#10b981"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"
ACCENT_PURPLE = "#6366f1"
FG_PRIMARY = "#f1f5f9"
FG_MUTED = "#94a3b8"
FG_DIM = "#64748b"


class WakeStackStudioApp:
    """Main WakeStack Studio Tkinter GUI controller."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("WakeStack Studio — Custom Wake Word Configurator & GPU Trainer")
        self.root.geometry("1340x860")
        self.root.minsize(1060, 720)
        self.root.configure(bg=BG_ROOT)

        self._proc: Optional[subprocess.Popen] = None
        self._log_queue: queue.Queue = queue.Queue()
        self._suppress_preset_trace = False
        self._env_status: Dict[str, Any] = {}

        self._configure_styles()
        self._init_vars()
        self._build_layout()
        self._load_into_form()
        self._refresh_hardware_banner()
        self._refresh_env_checklist()
        self._poll_log_queue()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=BG_ROOT)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TScrollbar", background=BG_CARD, troughcolor=BG_ROOT, bordercolor=BG_ROOT, arrowcolor=FG_MUTED)
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_CARD,
            foreground=FG_PRIMARY,
            bordercolor=BORDER_SUBTLE,
            arrowcolor=ACCENT_CYAN,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_PRIMARY)],
            selectbackground=[("readonly", BG_INPUT)],
            selectforeground=[("readonly", FG_PRIMARY)],
        )

    def _init_vars(self) -> None:
        self.var_model_name = tk.StringVar()
        self.var_name_status = tk.StringVar(value="VALID IDENTIFIER")
        self.var_compute_mode = tk.StringVar(value="AUTO")
        self.var_preset = tk.StringVar(value="HIGH")

        self.var_model_type = tk.StringVar(value="dnn")
        self.var_layer_size = tk.StringVar(value="64")
        self.var_n_blocks = tk.StringVar(value="2")
        self.var_steps = tk.StringVar(value="350000")
        self.var_n_samples = tk.StringVar(value="50000")
        self.var_n_samples_val = tk.StringVar(value="5000")
        self.var_aug_rounds = tk.StringVar(value="5")
        self.var_tts_batch = tk.StringVar(value="50")
        self.var_aug_batch = tk.StringVar(value="50")
        self.var_max_neg_w = tk.StringVar(value="1200")
        self.var_target_acc = tk.StringVar(value="0.72")
        self.var_target_rec = tk.StringVar(value="0.45")
        self.var_target_fph = tk.StringVar(value="0.15")

        self.var_auto_export = tk.BooleanVar(value=True)
        self.var_auto_verify = tk.BooleanVar(value=True)
        self.var_auto_clean = tk.BooleanVar(value=False)

        self.var_hw_badge = tk.StringVar(value="Probing hardware...")
        self.var_hw_detail = tk.StringVar(value="")
        self.var_run_state = tk.StringVar(value="IDLE")
        self.var_save_banner = tk.StringVar(value="")

        self.var_model_name.trace_add("write", lambda *_: self._validate_name_live())
        self.var_compute_mode.trace_add("write", lambda *_: self._refresh_hardware_banner())
        for v in (
            self.var_model_type,
            self.var_layer_size,
            self.var_n_blocks,
            self.var_steps,
            self.var_n_samples,
            self.var_n_samples_val,
            self.var_aug_rounds,
            self.var_max_neg_w,
            self.var_target_acc,
            self.var_target_rec,
            self.var_target_fph,
        ):
            v.trace_add("write", lambda *_: self._mark_custom_if_edited())

    # ------------------------------------------------------------------
    # Layout Builders
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        # Top Header Bar
        header = tk.Frame(self.root, bg="#0f1724", height=74, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left_hdr = tk.Frame(header, bg="#0f1724")
        left_hdr.pack(side="left", padx=18, pady=10)
        tk.Label(
            left_hdr,
            text="WAKESTACK STUDIO",
            font=("Segoe UI", 15, "bold"),
            fg=ACCENT_CYAN,
            bg="#0f1724",
        ).pack(anchor="w")
        tk.Label(
            left_hdr,
            text="Custom Wake Word Configurator · Multi-Backend GPU (DirectML / ROCm / CUDA) & CPU",
            font=("Segoe UI", 9),
            fg=FG_MUTED,
            bg="#0f1724",
        ).pack(anchor="w")

        right_hdr = tk.Frame(header, bg="#0f1724")
        right_hdr.pack(side="right", padx=18, pady=10)
        self.lbl_hw_badge = tk.Label(
            right_hdr,
            textvariable=self.var_hw_badge,
            font=("Consolas", 9, "bold"),
            fg=ACCENT_EMERALD,
            bg="#0a1f1c",
            padx=12,
            pady=5,
            highlightthickness=1,
            highlightbackground="#14532d",
        )
        self.lbl_hw_badge.pack(side="right")

        # Main Two-Pane Body
        body = tk.Frame(self.root, bg=BG_ROOT)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.columnconfigure(0, weight=12)
        body.columnconfigure(1, weight=10)
        body.rowconfigure(0, weight=1)

        # Left Scrollable Config Pane
        left_outer = tk.Frame(body, bg=BG_ROOT)
        left_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left_outer.rowconfigure(0, weight=1)
        left_outer.columnconfigure(0, weight=1)

        self._left_canvas = tk.Canvas(left_outer, bg=BG_ROOT, highlightthickness=0)
        left_sb = ttk.Scrollbar(left_outer, orient="vertical", command=self._left_canvas.yview)
        self._left_canvas.configure(yscrollcommand=left_sb.set)
        self._left_canvas.grid(row=0, column=0, sticky="nsew")
        left_sb.grid(row=0, column=1, sticky="ns")

        left_inner = tk.Frame(self._left_canvas, bg=BG_ROOT)
        self._canvas_win = self._left_canvas.create_window((0, 0), window=left_inner, anchor="nw")
        left_inner.bind("<Configure>", lambda e: self._left_canvas.configure(scrollregion=self._left_canvas.bbox("all")))
        self._left_canvas.bind("<Configure>", lambda e: self._left_canvas.itemconfigure(self._canvas_win, width=e.width))
        self._left_canvas.bind("<Enter>", lambda _: self._left_canvas.bind_all("<MouseWheel>", self._on_mousewheel))
        self._left_canvas.bind("<Leave>", lambda _: self._left_canvas.unbind_all("<MouseWheel>"))

        self._build_identity_card(left_inner)
        self._build_mode_preset_card(left_inner)
        self._build_hyperparams_card(left_inner)

        # Right Pane: Readiness + Primary Buttons + Console
        right_pane = tk.Frame(body, bg=BG_ROOT)
        right_pane.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        right_pane.rowconfigure(2, weight=1)
        right_pane.columnconfigure(0, weight=1)

        self._build_checklist_card(right_pane)
        self._build_actions_card(right_pane)
        self._build_console_card(right_pane)

    def _on_mousewheel(self, event) -> None:
        self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _make_card(self, parent: tk.Widget, title: str, subtitle: str = "") -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            padx=14,
            pady=12,
        )
        card.pack(fill="x", pady=(0, 10))
        hdr = tk.Frame(card, bg=BG_CARD)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(hdr, text=title, font=("Segoe UI", 10, "bold"), fg=ACCENT_CYAN, bg=BG_CARD).pack(side="left")
        if subtitle:
            tk.Label(hdr, text=subtitle, font=("Segoe UI", 8), fg=FG_DIM, bg=BG_CARD).pack(side="right")
        return card

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str,
        command,
        bg: str = "#1e293b",
        fg: str = FG_PRIMARY,
        active_bg: str = "#334155",
        bold: bool = False,
        padx: int = 12,
        pady: int = 6,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if bold else "normal"),
            padx=padx,
            pady=pady,
        )

    def _build_identity_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "1. WAKE WORD & MODEL IDENTITY", "Writes TARGET_PHRASES & MODEL_NAME")

        row_name = tk.Frame(card, bg=BG_CARD)
        row_name.pack(fill="x", pady=(0, 8))
        tk.Label(row_name, text="Model Name (identifier):", font=("Segoe UI", 9, "bold"), fg=FG_PRIMARY, bg=BG_CARD).pack(side="left")
        self.lbl_name_valid = tk.Label(row_name, textvariable=self.var_name_status, font=("Consolas", 8, "bold"), fg=ACCENT_EMERALD, bg=BG_CARD)
        self.lbl_name_valid.pack(side="right")

        entry_row = tk.Frame(card, bg=BG_CARD)
        entry_row.pack(fill="x", pady=(0, 10))
        self.ent_model_name = tk.Entry(
            entry_row,
            textvariable=self.var_model_name,
            bg=BG_INPUT,
            fg=FG_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief="flat",
            font=("Consolas", 10),
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
        )
        self.ent_model_name.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))
        self._make_btn(entry_row, "Auto From Phrase", self._auto_name_from_phrase, bg="#1e293b", padx=10, pady=5).pack(side="right")

        # Target Phrases
        hdr_tp = tk.Frame(card, bg=BG_CARD)
        hdr_tp.pack(fill="x")
        tk.Label(hdr_tp, text="Target Wake Phrases (one spelling / phonetic variant per line):", font=("Segoe UI", 9, "bold"), fg=FG_PRIMARY, bg=BG_CARD).pack(side="left")
        self._make_btn(hdr_tp, "Clear", lambda: self.txt_target_phrases.delete("1.0", "end"), bg="#1a2433", padx=8, pady=2).pack(side="right")

        self.txt_target_phrases = tk.Text(
            card,
            height=4,
            bg=BG_INPUT,
            fg=FG_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief="flat",
            font=("Consolas", 9),
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            padx=8,
            pady=6,
        )
        self.txt_target_phrases.pack(fill="x", pady=(4, 10))

        # Custom Negative Phrases
        hdr_np = tk.Frame(card, bg=BG_CARD)
        hdr_np.pack(fill="x")
        tk.Label(hdr_np, text="Custom Negative Phrases (sound-alike words that should NOT wake):", font=("Segoe UI", 9, "bold"), fg=FG_PRIMARY, bg=BG_CARD).pack(side="left")
        self._make_btn(hdr_np, "Clear", lambda: self.txt_neg_phrases.delete("1.0", "end"), bg="#1a2433", padx=8, pady=2).pack(side="right")

        self.txt_neg_phrases = tk.Text(
            card,
            height=3,
            bg=BG_INPUT,
            fg=FG_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief="flat",
            font=("Consolas", 9),
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            padx=8,
            pady=6,
        )
        self.txt_neg_phrases.pack(fill="x", pady=(4, 2))

    def _build_mode_preset_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "2. COMPUTE BACKEND & QUALITY PRESET", "GPU / ROCm / DirectML / CPU")

        # Compute Mode Grid
        tk.Label(card, text="Compute Accelerator Mode:", font=("Segoe UI", 9, "bold"), fg=FG_PRIMARY, bg=BG_CARD).pack(anchor="w", pady=(0, 4))
        mode_row = tk.Frame(card, bg=BG_CARD)
        mode_row.pack(fill="x", pady=(0, 6))
        for val, lbl in [
            ("AUTO", "Auto"),
            ("GPU", "GPU (Best)"),
            ("ROCM", "AMD ROCm"),
            ("DIRECTML", "DirectML"),
            ("CUDA", "CUDA"),
            ("CPU", "CPU Only"),
        ]:
            tk.Radiobutton(
                mode_row,
                text=lbl,
                value=val,
                variable=self.var_compute_mode,
                indicatoron=False,
                bg=BG_INPUT,
                fg=FG_MUTED,
                selectcolor="#0e4f63",
                activebackground="#173248",
                activeforeground=FG_PRIMARY,
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=5,
                bd=0,
                highlightthickness=1,
                highlightbackground=BORDER_SUBTLE,
                cursor="hand2",
            ).pack(side="left", padx=(0, 5))

        tk.Label(
            card,
            textvariable=self.var_hw_detail,
            font=("Consolas", 8),
            fg=FG_MUTED,
            bg="#0d1722",
            anchor="w",
            justify="left",
            wraplength=580,
            padx=8,
            pady=6,
        ).pack(fill="x", pady=(0, 10))

        # Quality Presets
        tk.Label(card, text="Training Quality Tier:", font=("Segoe UI", 9, "bold"), fg=FG_PRIMARY, bg=BG_CARD).pack(anchor="w", pady=(0, 4))
        preset_row = tk.Frame(card, bg=BG_CARD)
        preset_row.pack(fill="x")
        for val, lbl in [
            ("MINIMAL", "Minimal\n~15m Test"),
            ("MEDIUM", "Medium\n~1 Hr"),
            ("HIGH", "High\n2-4 Hrs"),
            ("ULTRA_HIGH", "Ultra High\nOvernight"),
            ("CUSTOM", "Custom\nManual"),
        ]:
            tk.Radiobutton(
                preset_row,
                text=lbl,
                value=val,
                variable=self.var_preset,
                command=lambda p=val: self._on_preset_selected(p),
                indicatoron=False,
                bg=BG_INPUT,
                fg=FG_MUTED,
                selectcolor="#15435e",
                activebackground="#173248",
                activeforeground=FG_PRIMARY,
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=6,
                bd=0,
                highlightthickness=1,
                highlightbackground=BORDER_SUBTLE,
                cursor="hand2",
            ).pack(side="left", fill="x", expand=True, padx=(0, 5))

    def _build_hyperparams_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "3. ARCHITECTURE & HYPERPARAMETERS", "Auto -> CUSTOM on edit")

        grid = tk.Frame(card, bg=BG_CARD)
        grid.pack(fill="x")
        for col in range(4):
            grid.columnconfigure(col, weight=1)

        def add_field(r: int, c: int, label: str, var: tk.StringVar, choices: Optional[List[str]] = None) -> None:
            cell = tk.Frame(grid, bg=BG_CARD)
            cell.grid(row=r, column=c, sticky="ew", padx=4, pady=4)
            tk.Label(cell, text=label, font=("Segoe UI", 8), fg=FG_MUTED, bg=BG_CARD).pack(anchor="w")
            if choices:
                cb = ttk.Combobox(cell, textvariable=var, values=choices, state="readonly", style="Dark.TCombobox", font=("Consolas", 9))
                cb.pack(fill="x", ipady=2)
            else:
                tk.Entry(
                    cell,
                    textvariable=var,
                    bg=BG_INPUT,
                    fg=FG_PRIMARY,
                    insertbackground=ACCENT_CYAN,
                    relief="flat",
                    font=("Consolas", 9),
                    highlightthickness=1,
                    highlightbackground=BORDER_SUBTLE,
                ).pack(fill="x", ipady=4)

        add_field(0, 0, "Model Type", self.var_model_type, ["dnn", "rnn"])
        add_field(0, 1, "Layer Size", self.var_layer_size, ["16", "32", "64", "128", "256"])
        add_field(0, 2, "Residual Blocks", self.var_n_blocks, ["1", "2", "3", "4"])
        add_field(0, 3, "Training Steps", self.var_steps)

        add_field(1, 0, "Positive Samples", self.var_n_samples)
        add_field(1, 1, "Val Samples", self.var_n_samples_val)
        add_field(1, 2, "Aug Rounds", self.var_aug_rounds)
        add_field(1, 3, "Max Neg Weight", self.var_max_neg_w)

        add_field(2, 0, "TTS Batch Size", self.var_tts_batch)
        add_field(2, 1, "Aug Batch Size", self.var_aug_batch)
        add_field(2, 2, "Target Recall", self.var_target_rec)
        add_field(2, 3, "Target FP / Hour", self.var_target_fph)

        chk_row = tk.Frame(card, bg=BG_CARD)
        chk_row.pack(fill="x", pady=(10, 0))
        for txt, var in [
            ("Auto-Export (.onnx/.tflite)", self.var_auto_export),
            ("Auto-Verify after training", self.var_auto_verify),
            ("Auto-Clean intermediate .wav clips", self.var_auto_clean),
        ]:
            tk.Checkbutton(
                chk_row,
                text=txt,
                variable=var,
                bg=BG_CARD,
                fg=FG_PRIMARY,
                selectcolor=BG_INPUT,
                activebackground=BG_CARD,
                activeforeground=ACCENT_CYAN,
                font=("Segoe UI", 8),
                cursor="hand2",
            ).pack(side="left", padx=(0, 14))

    def _build_checklist_card(self, parent: tk.Widget) -> None:
        card = tk.Frame(parent, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_SUBTLE, padx=14, pady=10)
        card.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        hdr = tk.Frame(card, bg=BG_CARD)
        hdr.pack(fill="x", pady=(0, 6))
        tk.Label(hdr, text="ENVIRONMENT & DATASET READINESS", font=("Segoe UI", 10, "bold"), fg=ACCENT_CYAN, bg=BG_CARD).pack(side="left")
        self._make_btn(hdr, "Refresh", self._refresh_env_checklist, bg="#1e293b", padx=8, pady=3).pack(side="right")

        self._env_labels: Dict[str, tk.Label] = {}
        for key, label in [
            ("encoders", "Base Audio Encoders (melspectrogram + embedding ONNX)"),
            ("piper", "Piper TTS Neural Voice Checkpoint"),
            ("rir", "Room Impulse Response Acoustic Filters"),
            ("acav", "ACAV100M 2,000-hr Negative Features (.npy)"),
            ("val", "False-Positive Validation Features (.npy)"),
        ]:
            row = tk.Frame(card, bg=BG_CARD)
            row.pack(fill="x", pady=1)
            lbl = tk.Label(row, text="...", font=("Consolas", 8, "bold"), fg=FG_MUTED, bg=BG_CARD, width=10, anchor="w")
            lbl.pack(side="left")
            tk.Label(row, text=label, font=("Segoe UI", 8), fg=FG_PRIMARY, bg=BG_CARD).pack(side="left")
            self._env_labels[key] = lbl

        setup_row = tk.Frame(card, bg=BG_CARD)
        setup_row.pack(fill="x", pady=(8, 0))
        self._make_btn(setup_row, "Verify / Setup Encoders", self._run_setup_resources, bg="#1e3a5f", padx=10, pady=4).pack(side="left", padx=(0, 6))
        self._make_btn(setup_row, "Download Datasets (~17 GB)", self._run_download_datasets, bg="#1e3a5f", padx=10, pady=4).pack(side="left")

    def _build_actions_card(self, parent: tk.Widget) -> None:
        card = tk.Frame(parent, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_SUBTLE, padx=14, pady=12)
        card.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        tk.Label(card, text="CONFIGURE & LAUNCH WORKFLOW", font=("Segoe UI", 10, "bold"), fg=ACCENT_CYAN, bg=BG_CARD).pack(anchor="w", pady=(0, 8))

        primary_row = tk.Frame(card, bg=BG_CARD)
        primary_row.pack(fill="x", pady=(0, 6))
        self._make_btn(
            primary_row,
            "1. Configure (Save config.py)",
            self._on_configure_only,
            bg="#0284c7",
            active_bg="#0ea5e9",
            bold=True,
            pady=8,
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._make_btn(
            primary_row,
            "2. Configure & Dry-Run",
            self._on_save_and_dry_run,
            bg="#0f766e",
            active_bg="#14b8a6",
            bold=True,
            pady=8,
        ).pack(side="left", fill="x", expand=True)

        launch_row = tk.Frame(card, bg=BG_CARD)
        launch_row.pack(fill="x", pady=(0, 8))
        self._make_btn(
            launch_row,
            "Start Training Here (Live Log)",
            self._on_start_training_gui,
            bg="#059669",
            active_bg="#10b981",
            bold=True,
            pady=8,
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._make_btn(
            launch_row,
            "Launch train.bat Terminal",
            self._on_launch_train_bat,
            bg="#4338ca",
            active_bg="#6366f1",
            bold=True,
            pady=8,
        ).pack(side="left", fill="x", expand=True)

        util_row = tk.Frame(card, bg=BG_CARD)
        util_row.pack(fill="x")
        self._make_btn(util_row, "Verify Model...", self._on_verify_model, bg="#1e293b", padx=9, pady=4).pack(side="left", padx=(0, 5))
        self._make_btn(util_row, "Test Live Mic", self._on_test_mic, bg="#1e293b", padx=9, pady=4).pack(side="left", padx=(0, 5))
        self._make_btn(util_row, "Clean Cache", self._on_clean_cache, bg="#1e293b", padx=9, pady=4).pack(side="left", padx=(0, 5))
        self.btn_stop = self._make_btn(util_row, "Stop Task", self._on_stop_task, bg="#7f1d1d", active_bg="#991b1b", padx=9, pady=4)
        self.btn_stop.pack(side="right")

        self.lbl_save_banner = tk.Label(card, textvariable=self.var_save_banner, font=("Segoe UI", 8, "bold"), fg=ACCENT_EMERALD, bg=BG_CARD, anchor="w")
        self.lbl_save_banner.pack(fill="x", pady=(6, 0))

    def _build_console_card(self, parent: tk.Widget) -> None:
        card = tk.Frame(parent, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_SUBTLE, padx=14, pady=10)
        card.grid(row=2, column=0, sticky="nsew")
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, weight=1)

        hdr = tk.Frame(card, bg=BG_CARD)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        tk.Label(hdr, text="LIVE PIPELINE OUTPUT", font=("Segoe UI", 10, "bold"), fg=ACCENT_CYAN, bg=BG_CARD).pack(side="left")
        self.lbl_run_state = tk.Label(hdr, textvariable=self.var_run_state, font=("Consolas", 8, "bold"), fg=FG_MUTED, bg=BG_CARD)
        self.lbl_run_state.pack(side="left", padx=12)
        self._make_btn(hdr, "Clear Log", self._clear_console, bg="#1e293b", padx=8, pady=2).pack(side="right")

        console_wrap = tk.Frame(card, bg=BG_CONSOLE, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        console_wrap.grid(row=1, column=0, sticky="nsew")
        console_wrap.rowconfigure(0, weight=1)
        console_wrap.columnconfigure(0, weight=1)

        self.txt_console = tk.Text(
            console_wrap,
            bg=BG_CONSOLE,
            fg="#cbd5e1",
            font=("Consolas", 9),
            relief="flat",
            wrap="word",
            state="disabled",
            padx=8,
            pady=6,
        )
        sb = ttk.Scrollbar(console_wrap, orient="vertical", command=self.txt_console.yview)
        self.txt_console.configure(yscrollcommand=sb.set)
        self.txt_console.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

    # ------------------------------------------------------------------
    # State & Config Sync
    # ------------------------------------------------------------------

    def _load_into_form(self) -> None:
        st = config_io.load_config_state()
        self._suppress_preset_trace = True
        try:
            self.var_model_name.set(st["MODEL_NAME"])
            self.txt_target_phrases.delete("1.0", "end")
            self.txt_target_phrases.insert("1.0", "\n".join(st["TARGET_PHRASES"]))
            self.txt_neg_phrases.delete("1.0", "end")
            self.txt_neg_phrases.insert("1.0", "\n".join(st["CUSTOM_NEGATIVE_PHRASES"]))

            self.var_compute_mode.set(st["COMPUTE_MODE"])
            self.var_preset.set(st["PRESET"] if st["PRESET"] in config.QUALITY_PRESETS else "CUSTOM")

            self.var_model_type.set(st["MODEL_TYPE"])
            self.var_layer_size.set(str(st["LAYER_SIZE"]))
            self.var_n_blocks.set(str(st["N_BLOCKS"]))
            self.var_steps.set(str(st["STEPS"]))
            self.var_n_samples.set(str(st["N_SAMPLES"]))
            self.var_n_samples_val.set(str(st["N_SAMPLES_VAL"]))
            self.var_aug_rounds.set(str(st["AUGMENTATION_ROUNDS"]))
            self.var_tts_batch.set(str(st["TTS_BATCH_SIZE"]))
            self.var_aug_batch.set(str(st["AUGMENTATION_BATCH_SIZE"]))
            self.var_max_neg_w.set(str(st["MAX_NEGATIVE_WEIGHT"]))
            self.var_target_acc.set(str(st["TARGET_ACCURACY"]))
            self.var_target_rec.set(str(st["TARGET_RECALL"]))
            self.var_target_fph.set(str(st["TARGET_FALSE_POSITIVES_PER_HOUR"]))

            self.var_auto_export.set(st["AUTO_EXPORT"])
            self.var_auto_verify.set(st["AUTO_VERIFY"])
            self.var_auto_clean.set(st["AUTO_CLEAN_CLIPS"])
        finally:
            self._suppress_preset_trace = False
        self._validate_name_live()

    def _on_preset_selected(self, preset_name: str) -> None:
        if preset_name not in config.QUALITY_PRESETS:
            return
        preset = config.QUALITY_PRESETS[preset_name]
        self._suppress_preset_trace = True
        try:
            self.var_steps.set(str(preset["STEPS"]))
            self.var_n_samples.set(str(preset["N_SAMPLES"]))
            self.var_n_samples_val.set(str(preset["N_SAMPLES_VAL"]))
            self.var_aug_rounds.set(str(preset["AUGMENTATION_ROUNDS"]))
            self.var_model_type.set(str(preset["MODEL_TYPE"]))
            self.var_layer_size.set(str(preset["LAYER_SIZE"]))
            self.var_n_blocks.set(str(preset["N_BLOCKS"]))
            self.var_max_neg_w.set(str(preset["MAX_NEGATIVE_WEIGHT"]))
            self.var_target_acc.set(str(preset["TARGET_ACCURACY"]))
            self.var_target_rec.set(str(preset["TARGET_RECALL"]))
            self.var_target_fph.set(str(preset["TARGET_FALSE_POSITIVES_PER_HOUR"]))
        finally:
            self._suppress_preset_trace = False
        self._refresh_hardware_banner()

    def _mark_custom_if_edited(self) -> None:
        if self._suppress_preset_trace:
            return
        if self.var_preset.get() != "CUSTOM":
            self.var_preset.set("CUSTOM")

    def _validate_name_live(self) -> None:
        name = self.var_model_name.get().strip()
        if name and name.isidentifier():
            self.var_name_status.set("VALID IDENTIFIER")
            if hasattr(self, "lbl_name_valid"):
                self.lbl_name_valid.configure(fg=ACCENT_EMERALD)
        else:
            self.var_name_status.set("INVALID (use letters/digits/_)")
            if hasattr(self, "lbl_name_valid"):
                self.lbl_name_valid.configure(fg=ACCENT_RED)

    def _auto_name_from_phrase(self) -> None:
        phrases = config_io.parse_phrase_block(self.txt_target_phrases.get("1.0", "end"))
        if phrases:
            self.var_model_name.set(config_io.sanitize_model_name(phrases[0]))
        else:
            self.var_model_name.set(config_io.sanitize_model_name(self.var_model_name.get()))

    def _collect_form_values(self) -> Dict[str, Any]:
        target_phrases = config_io.parse_phrase_block(self.txt_target_phrases.get("1.0", "end"))
        neg_phrases = config_io.parse_phrase_block(self.txt_neg_phrases.get("1.0", "end"))
        return {
            "TARGET_PHRASES": target_phrases,
            "MODEL_NAME": self.var_model_name.get().strip(),
            "COMPUTE_MODE": self.var_compute_mode.get().strip().upper(),
            "PRESET": self.var_preset.get().strip().upper(),
            "MODEL_TYPE": self.var_model_type.get().strip().lower(),
            "LAYER_SIZE": int(self.var_layer_size.get()),
            "N_BLOCKS": int(self.var_n_blocks.get()),
            "STEPS": int(self.var_steps.get()),
            "N_SAMPLES": int(self.var_n_samples.get()),
            "N_SAMPLES_VAL": int(self.var_n_samples_val.get()),
            "AUGMENTATION_ROUNDS": int(self.var_aug_rounds.get()),
            "TTS_BATCH_SIZE": int(self.var_tts_batch.get()),
            "AUGMENTATION_BATCH_SIZE": int(self.var_aug_batch.get()),
            "CUSTOM_NEGATIVE_PHRASES": neg_phrases,
            "MAX_NEGATIVE_WEIGHT": int(self.var_max_neg_w.get()),
            "TARGET_ACCURACY": float(self.var_target_acc.get()),
            "TARGET_RECALL": float(self.var_target_rec.get()),
            "TARGET_FALSE_POSITIVES_PER_HOUR": float(self.var_target_fph.get()),
            "AUTO_EXPORT": bool(self.var_auto_export.get()),
            "AUTO_VERIFY": bool(self.var_auto_verify.get()),
            "AUTO_CLEAN_CLIPS": bool(self.var_auto_clean.get()),
        }

    def save_configuration(self) -> Optional[Dict[str, Any]]:
        try:
            values = self._collect_form_values()
            config_io.save_config_state(values)
        except Exception as e:
            messagebox.showerror("Configuration Error", str(e))
            return None

        self.var_save_banner.set(
            f"[OK] Configured config.py -> {values['MODEL_NAME']} "
            f"({len(values['TARGET_PHRASES'])} phrases | {values['PRESET']} | {values['COMPUTE_MODE']}). Ready for train.bat!"
        )
        self._append_log(
            f"[GUI] Saved configuration to config.py: model={values['MODEL_NAME']}, "
            f"phrases={values['TARGET_PHRASES']}, mode={values['COMPUTE_MODE']}, preset={values['PRESET']}\n"
        )
        return values

    def _refresh_hardware_banner(self) -> None:
        try:
            mode = self.var_compute_mode.get().lower()
            mtype = self.var_model_type.get().lower()
            plan = hardware_accel.resolve_execution_plan(mode, model_type=mtype)
            hw = plan["hardware"]
            gpu_name = hw.get("gpu_name") or "CPU"
            vram = f" ({hw['vram_gb']} GB)" if hw.get("vram_gb") else ""
            rocm = f" | ROCm {hw['rocm_sdk']['version']}" if hw["rocm_sdk"].get("installed") else ""
            self.var_hw_badge.set(f"{plan['effective_backend'].upper()} · {gpu_name}{vram}{rocm}")
            if plan["effective_backend"] == "cpu":
                self.lbl_hw_badge.configure(fg=ACCENT_AMBER, bg="#261c0a", highlightbackground="#78350f")
            else:
                self.lbl_hw_badge.configure(fg=ACCENT_EMERALD, bg="#0a1f1c", highlightbackground="#14532d")

            detail = (
                f"Execution Plan: Features={plan['onnx_device_flag'].upper()} ({', '.join(plan['ort_providers'])}) "
                f"| Classifier={plan['classifier_device']} | Piper={plan['piper_device']}"
            )
            if plan["warnings"]:
                detail += f"\nNote: {plan['warnings'][0]}"
            self.var_hw_detail.set(detail)
        except Exception as e:
            self.var_hw_badge.set("Hardware probe error")
            self.var_hw_detail.set(str(e))

    def _refresh_env_checklist(self) -> None:
        st = config_io.check_environment_status()
        self._env_status = st

        def set_badge(key: str, ok: bool, ok_text: str, miss_text: str) -> None:
            lbl = self._env_labels[key]
            if ok:
                lbl.configure(text=ok_text, fg=ACCENT_EMERALD)
            else:
                lbl.configure(text=miss_text, fg=ACCENT_AMBER)

        set_badge("encoders", st["encoders_ok"], "[READY]", "[MISSING]")
        set_badge("piper", st["piper_ok"], "[READY]", "[MISSING]")
        set_badge("rir", st["rir_count"] > 0, f"[{st['rir_count']} WAV]", "[MISSING]")
        set_badge("acav", st["acav_ok"], f"[{st['acav_gb']} GB]", "[MISSING]")
        set_badge("val", st["val_ok"], f"[{st['val_mb']} MB]", "[MISSING]")

    # ------------------------------------------------------------------
    # Actions & Subprocess Runner
    # ------------------------------------------------------------------

    def _append_log(self, text: str) -> None:
        self.txt_console.configure(state="normal")
        self.txt_console.insert("end", text)
        self.txt_console.see("end")
        self.txt_console.configure(state="disabled")

    def _clear_console(self) -> None:
        self.txt_console.configure(state="normal")
        self.txt_console.delete("1.0", "end")
        self.txt_console.configure(state="disabled")

    def _poll_log_queue(self) -> None:
        try:
            while True:
                kind, payload = self._log_queue.get_nowait()
                if kind == "line":
                    self._append_log(payload)
                elif kind == "done":
                    rc = payload
                    self._proc = None
                    if rc == 0:
                        self.var_run_state.set("COMPLETED (OK)")
                        self.lbl_run_state.configure(fg=ACCENT_EMERALD)
                    else:
                        self.var_run_state.set(f"EXITED ({rc})")
                        self.lbl_run_state.configure(fg=ACCENT_AMBER if rc == 1 else ACCENT_RED)
                    self._refresh_env_checklist()
        except queue.Empty:
            pass
        self.root.after(80, self._poll_log_queue)

    def _run_subprocess(self, label: str, args: List[str], env_extra: Optional[Dict[str, str]] = None) -> None:
        if self._proc is not None and self._proc.poll() is None:
            messagebox.showwarning("Task Running", "Another task is currently running. Stop it or wait for it to finish.")
            return

        cmd = [sys.executable, "-u"] + args
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if env_extra:
            env.update(env_extra)

        self.var_run_state.set(f"RUNNING: {label}")
        self.lbl_run_state.configure(fg=ACCENT_CYAN)
        self._append_log(f"\n>>> [{label}] {' '.join(cmd)}\n")

        def worker() -> None:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    bufsize=1,
                )
                self._proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._log_queue.put(("line", line))
                rc = proc.wait()
                self._log_queue.put(("done", rc))
            except Exception as e:
                self._log_queue.put(("line", f"[ERROR] {e}\n"))
                self._log_queue.put(("done", 1))

        threading.Thread(target=worker, daemon=True).start()

    def _on_stop_task(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._append_log("\n[GUI] Termination signal sent to running process.\n")
            except Exception as e:
                self._append_log(f"\n[GUI] Failed to stop process: {e}\n")
        else:
            self._append_log("[GUI] No background task is currently running.\n")

    def _on_configure_only(self) -> None:
        self.save_configuration()

    def _on_save_and_dry_run(self) -> None:
        vals = self.save_configuration()
        if vals is None:
            return
        self._run_subprocess(
            "Dry-Run Check",
            ["pipeline.py", "--dry-run", "--device", vals["COMPUTE_MODE"].lower(), "--preset", vals["PRESET"]],
        )

    def _on_start_training_gui(self) -> None:
        vals = self.save_configuration()
        if vals is None:
            return
        confirmed = messagebox.askyesno(
            "Confirm Model Training",
            f"Start full wake word training now?\n\n"
            f"Model Name : {vals['MODEL_NAME']}\n"
            f"Phrases    : {', '.join(vals['TARGET_PHRASES'][:4])}\n"
            f"Preset     : {vals['PRESET']} ({vals['STEPS']:,} steps, {vals['N_SAMPLES']:,} clips)\n"
            f"Compute    : {vals['COMPUTE_MODE']}\n",
        )
        if not confirmed:
            return
        self._run_subprocess(
            f"Train {vals['MODEL_NAME']}",
            ["pipeline.py", "--all", "--device", vals["COMPUTE_MODE"].lower(), "--preset", vals["PRESET"]],
        )

    def _on_launch_train_bat(self) -> None:
        vals = self.save_configuration()
        if vals is None:
            return
        bat = PROJECT_ROOT / "train.bat"
        if not bat.is_file():
            messagebox.showerror("Missing Launcher", f"Could not find {bat}")
            return
        args = f'"{bat}" --all --device {vals["COMPUTE_MODE"].lower()} --preset {vals["PRESET"]}'
        if os.name == "nt":
            subprocess.Popen(f'start "WakeStack Trainer" cmd /k {args}', cwd=str(PROJECT_ROOT), shell=True)
            self._append_log(f"[GUI] Launched train.bat in new terminal window ({vals['COMPUTE_MODE']} / {vals['PRESET']}).\n")
        else:
            self._on_start_training_gui()

    def _run_setup_resources(self) -> None:
        self._run_subprocess("Setup Encoders", ["setup_resources.py"])

    def _run_download_datasets(self) -> None:
        if not messagebox.askyesno(
            "Download ACAV100M Dataset",
            "This downloads ~17 GB of pre-computed audio features from Hugging Face.\nContinue?",
        ):
            return
        self._run_subprocess("Download Datasets", ["download_datasets.py"])

    def _on_verify_model(self) -> None:
        exp_dir = PROJECT_ROOT / "exported_models"
        chosen = filedialog.askopenfilename(
            title="Select Wake Word ONNX Model to Verify",
            initialdir=str(exp_dir if exp_dir.is_dir() else PROJECT_ROOT),
            filetypes=[("ONNX Model", "*.onnx"), ("All files", "*.*")],
        )
        if not chosen:
            return
        mode = self.var_compute_mode.get().strip().lower()
        self._run_subprocess("Verify ONNX", ["verify.py", "--model", chosen, "--device", mode])

    def _on_test_mic(self) -> None:
        test_py = PROJECT_ROOT / "test_mic.py"
        if os.name == "nt":
            subprocess.Popen(
                f'start "WakeStack Mic Test" cmd /k "{sys.executable}" "{test_py}"',
                cwd=str(PROJECT_ROOT),
                shell=True,
            )
            self._append_log("[GUI] Opened live microphone tester in a new terminal window.\n")
        else:
            self._run_subprocess("Live Mic Test", ["test_mic.py"])

    def _on_clean_cache(self) -> None:
        if not messagebox.askyesno(
            "Clean Intermediate Training Cache",
            "Remove temporary generated .wav clips and cache .npy files?\n"
            "(Exported .onnx/.tflite models and ACAV100M datasets are preserved.)",
        ):
            return
        self._run_subprocess("Clean Cache", ["clean_cache.py", "--all"])

    def _on_close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            if not messagebox.askyesno("Quit WakeStack Studio", "A task is still running. Terminate it and close?"):
                return
            try:
                self._proc.terminate()
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    WakeStackStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
