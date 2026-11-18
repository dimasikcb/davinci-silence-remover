"""
ui.py - Compact floating modern dark UI for DaVinci Resolve Silence Remover.
Matches DaVinci Resolve Studio dark aesthetic.
Global hotkey: Alt + S (automatically runs silence removal).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Callable, Optional
import tkinter as tk
from tkinter import ttk


class DarkSilenceRemoverUI:
    """Floating UI window styled for DaVinci Resolve Studio."""

    # Colors
    BG_MAIN = "#1a1a1a"
    BG_CARD = "#242424"
    BG_INPUT = "#2f2f2f"
    FG_MAIN = "#e6e6e6"
    FG_MUTED = "#909090"
    FG_HINT = "#666666"
    ACCENT = "#d63939"
    ACCENT_HOVER = "#eb4444"
    ACCENT_ACTIVE = "#b52c2c"
    SUCCESS = "#4caf50"

    WIDTH = 360
    HEIGHT = 560

    def __init__(self, on_process_callback: Callable[..., dict]):
        self.on_process = on_process_callback
        self.root: Optional[tk.Tk] = None
        self.is_visible = False
        self.is_running = False

        # Variables
        self.var_sensitivity = None
        self.var_min_silence = None
        self.var_pad_before = None
        self.var_pad_after = None
        self.var_filter_breaths = None
        self.var_crossfade = None
        self.var_autohide = None

        # Widgets
        self.btn_remove = None
        self.lbl_status = None
        self.lbl_stats = None
        self.progress_bar = None

    def build(self) -> DarkSilenceRemoverUI:
        """Constructs the Tkinter UI window."""
        root = tk.Tk()
        root.title("Remove Silence (AI) - DaVinci Resolve")
        root.configure(bg=self.BG_MAIN)
        root.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        root.resizable(False, False)
        root.attributes("-topmost", True)

        # Intercept close window and Esc to hide instead of exit
        root.protocol("WM_DELETE_WINDOW", self.hide)
        root.bind("<Escape>", lambda event: self.hide())
        self.root = root

        # Tkinter variables
        self.var_sensitivity = tk.DoubleVar(value=0.45)
        self.var_min_silence = tk.DoubleVar(value=0.25)
        self.var_pad_before = tk.DoubleVar(value=0.08)
        self.var_pad_after = tk.DoubleVar(value=0.12)
        self.var_filter_breaths = tk.BooleanVar(value=True)
        self.var_crossfade = tk.BooleanVar(value=True)
        self.var_autohide = tk.BooleanVar(value=False)

        self._apply_styles()
        self._build_layout()
        self._center_window()

        root.withdraw()
        return self

    def _apply_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("Main.TFrame", background=self.BG_MAIN)
        style.configure("Card.TFrame", background=self.BG_CARD)

        style.configure(
            "Main.TLabel",
            background=self.BG_MAIN,
            foreground=self.FG_MAIN,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Card.TLabel",
            background=self.BG_CARD,
            foreground=self.FG_MAIN,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Header.TLabel",
            background=self.BG_MAIN,
            foreground=self.FG_MAIN,
            font=("Segoe UI", 12, "bold"),
        )
        style.configure(
            "Badge.TLabel",
            background=self.BG_CARD,
            foreground=self.ACCENT,
            font=("Segoe UI", 8, "bold"),
            padding=(5, 2),
        )
        style.configure(
            "Muted.TLabel",
            background=self.BG_MAIN,
            foreground=self.FG_MUTED,
            font=("Segoe UI", 8),
        )
        style.configure(
            "CardMuted.TLabel",
            background=self.BG_CARD,
            foreground=self.FG_MUTED,
            font=("Segoe UI", 8),
        )
        style.configure(
            "Value.TLabel",
            background=self.BG_CARD,
            foreground="#64b5f6",
            font=("Segoe UI", 8, "bold"),
        )
        style.configure(
            "Dark.TCheckbutton",
            background=self.BG_CARD,
            foreground=self.FG_MAIN,
            font=("Segoe UI", 9),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", self.BG_CARD), ("!active", self.BG_CARD)],
        )

        style.configure(
            "Dark.Horizontal.TScale",
            background=self.BG_CARD,
            troughcolor=self.BG_INPUT,
        )

        style.configure(
            "Red.Horizontal.TProgressbar",
            troughcolor=self.BG_CARD,
            background=self.ACCENT,
            thickness=6,
        )

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, style="Main.TFrame", padding=(14, 12, 14, 12))
        container.pack(fill=tk.BOTH, expand=True)

        # Header Row
        header_frame = ttk.Frame(container, style="Main.TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(
            header_frame,
            text="🔇  Remove Silence",
            style="Header.TLabel",
        ).pack(side=tk.LEFT)

        ttk.Label(
            header_frame,
            text="AI Studio 21",
            style="Badge.TLabel",
        ).pack(side=tk.RIGHT)

        # Big "One-Click" Action Button
        self.btn_remove = tk.Button(
            container,
            text="▶   Remove Silence (Alt + S)",
            font=("Segoe UI", 13, "bold"),
            bg=self.ACCENT,
            fg="white",
            activebackground=self.ACCENT_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            cursor="hand2",
            padx=16,
            pady=10,
            command=self._on_remove_clicked,
        )
        self.btn_remove.pack(fill=tk.X, pady=(0, 10))

        # Settings Card Frame
        card = ttk.Frame(container, style="Card.TFrame", padding=(12, 8, 12, 8))
        card.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        ttk.Label(
            card,
            text="Параметры подстройки:",
            style="Card.TLabel",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W, pady=(0, 4))

        # Sliders
        self._add_slider(
            card,
            "Чувствительность речи:",
            self.var_sensitivity,
            0.10,
            0.90,
            format_str="{:.2f}",
        )
        self._add_slider(
            card,
            "Мин. длина тишины (сек):",
            self.var_min_silence,
            0.05,
            1.00,
            format_str="{:.2f} с",
        )
        self._add_slider(
            card,
            "Отступ до слов (сек):",
            self.var_pad_before,
            0.00,
            0.30,
            format_str="{:.2f} с",
        )
        self._add_slider(
            card,
            "Отступ после слов (сек):",
            self.var_pad_after,
            0.00,
            0.30,
            format_str="{:.2f} с",
        )

        # Checkboxes
        ck_frame = ttk.Frame(card, style="Card.TFrame")
        ck_frame.pack(fill=tk.X, pady=(4, 0))

        ttk.Checkbutton(
            ck_frame,
            text="Умный фильтр вздохов и дыхания",
            variable=self.var_filter_breaths,
            style="Dark.TCheckbutton",
        ).pack(anchor=tk.W, pady=1)

        ttk.Checkbutton(
            ck_frame,
            text="Плавный переход звука на стыках",
            variable=self.var_crossfade,
            style="Dark.TCheckbutton",
        ).pack(anchor=tk.W, pady=1)

        ttk.Checkbutton(
            ck_frame,
            text="Скрывать окно через 2 сек после нарезки",
            variable=self.var_autohide,
            style="Dark.TCheckbutton",
        ).pack(anchor=tk.W, pady=1)

        # Status and Progress Bar
        bottom_frame = ttk.Frame(container, style="Main.TFrame")
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.lbl_stats = ttk.Label(
            bottom_frame,
            text="",
            style="Muted.TLabel",
            foreground="#81c784",
        )
        self.lbl_stats.pack(anchor=tk.W)

        self.lbl_status = ttk.Label(
            bottom_frame,
            text="Готов  •  Alt + S авто-нарезка (Esc скрыть)",
            style="Muted.TLabel",
        )
        self.lbl_status.pack(anchor=tk.W, pady=(2, 4))

        self.progress_bar = ttk.Progressbar(
            bottom_frame,
            mode="determinate",
            style="Red.Horizontal.TProgressbar",
        )
        self.progress_bar.pack(fill=tk.X)

    def _add_slider(
        self,
        parent: ttk.Frame,
        label_text: str,
        var: tk.DoubleVar,
        from_: float,
        to_: float,
        format_str: str,
    ) -> None:
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(fill=tk.X, pady=1)

        top_row = ttk.Frame(frame, style="Card.TFrame")
        top_row.pack(fill=tk.X)

        ttk.Label(top_row, text=label_text, style="Card.TLabel").pack(side=tk.LEFT)
        val_lbl = ttk.Label(
            top_row,
            text=format_str.format(var.get()),
            style="Value.TLabel",
        )
        val_lbl.pack(side=tk.RIGHT)

        def _on_move(val):
            val_lbl.configure(text=format_str.format(float(val)))

        scale = ttk.Scale(
            frame,
            from_=from_,
            to=to_,
            variable=var,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
            command=_on_move,
        )
        scale.pack(fill=tk.X)

    def _center_window(self) -> None:
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        x = (screen_w - self.WIDTH) // 2
        y = (screen_h - self.HEIGHT) // 3
        self.root.geometry(f"+{x}+{y}")

    def show(self) -> None:
        if self.root:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
            self.is_visible = True

    def hide(self) -> None:
        if self.root:
            self.root.withdraw()
            self.is_visible = False

    def toggle(self) -> None:
        if self.is_visible:
            self.hide()
        else:
            self.show()

    def on_hotkey_pressed(self) -> None:
        """Thread-safe handler for Alt + S hotkey: pops up and auto-executes."""
        if self.root:
            self.root.after(0, self._execute_hotkey_action)

    def _execute_hotkey_action(self) -> None:
        """Shows window and immediately triggers silence removal."""
        self.show()
        if not self.is_running:
            self._on_remove_clicked()

    def set_status(self, text: str) -> None:
        if self.root:
            self.root.after(0, lambda: self.lbl_status.configure(text=text))

    def set_stats(self, text: str) -> None:
        if self.root:
            self.root.after(0, lambda: self.lbl_stats.configure(text=text))

    def set_progress(self, percent: float) -> None:
        if self.root:
            self.root.after(0, lambda: self.progress_bar.configure(value=percent))

    def _on_remove_clicked(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self.btn_remove.configure(state=tk.DISABLED, text="⏳  Обработка...")
        self.set_stats("")
        self.set_status("Инициализация...")
        self.set_progress(5.0)

        # Gather settings
        settings = {
            "threshold": float(self.var_sensitivity.get()),
            "min_silence_ms": int(float(self.var_min_silence.get()) * 1000),
            "pad_before_ms": int(float(self.var_pad_before.get()) * 1000),
            "pad_after_ms": int(float(self.var_pad_after.get()) * 1000),
            "filter_breaths": bool(self.var_filter_breaths.get()),
            "crossfade": bool(self.var_crossfade.get()),
        }

        # Launch background worker thread
        threading.Thread(
            target=self._worker_thread,
            args=(settings,),
            daemon=True,
        ).start()

    def _worker_thread(self, settings: dict) -> None:
        try:
            result = self.on_process(
                settings=settings,
                progress_cb=lambda pct, msg: (self.set_progress(pct), self.set_status(msg)),
            )

            if result.get("status") == "success":
                sec = result.get("silence_sec", 0.0)
                segs = result.get("segments_count", 0)
                self.set_stats(f"✅ Удалено {sec:.1f} с тишины ({segs} сегментов). Ctrl+Z для отмены.")
                self.set_status("Готово!")
                self.set_progress(100.0)

                # Auto-hide if option is checked
                if self.var_autohide.get() and self.root:
                    self.root.after(2000, self.hide)
            else:
                msg = result.get("message", "Завершено.")
                self.set_status(msg)
                self.set_progress(0.0)

        except Exception as exc:
            err_msg = str(exc)
            self.set_status(f"❌ Ошибка: {err_msg}")
            self.set_progress(0.0)
        finally:
            self.is_running = False
            self.root.after(
                0,
                lambda: self.btn_remove.configure(
                    state=tk.NORMAL, text="▶   Remove Silence (Alt + S)"
                ),
            )
