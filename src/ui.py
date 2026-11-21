"""
ui.py - Compact floating modern dark UI for DaVinci Resolve Silence Remover.
Matches DaVinci Resolve Studio dark aesthetic.
Hotkeys:
  Alt + S (or Alt + Ы): Open / Focus window
  Enter: Start silence removal
  Ctrl + Z: Undo last removal
  Esc: Hide window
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
    BTN_UNDO_ACTIVE = "#3a4a5e"
    BTN_UNDO_HOVER = "#4a5d75"

    WIDTH = 380
    HEIGHT = 650

    def __init__(
        self,
        on_process_callback: Callable[..., dict],
        on_undo_callback: Optional[Callable[..., dict]] = None,
    ):
        self.on_process = on_process_callback
        self.on_undo = on_undo_callback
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
        self.btn_undo = None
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

        # Window controls
        root.protocol("WM_DELETE_WINDOW", self.hide)
        root.bind("<Escape>", lambda event: self.hide())
        root.bind("<Return>", lambda event: self._on_remove_clicked())
        root.bind("<Control-z>", lambda event: self._on_undo_clicked())
        root.bind("<Control-Z>", lambda event: self._on_undo_clicked())

        # Handle Ctrl+Z across all keyboard layouts (RU/EN) via Windows virtual keycode 90 (VK_Z)
        def _on_key(event):
            # event.state & 4 means Ctrl is pressed, 90 is VK_Z (Z or Я on Russian layout)
            if (event.state & 4) and event.keycode == 90:
                self._on_undo_clicked()
                return "break"

        root.bind("<KeyPress>", _on_key)
        self.root = root

        # Tkinter variables
        self.var_sensitivity = tk.DoubleVar(value=-26.0)
        self.var_min_silence = tk.DoubleVar(value=0.25)
        self.var_pad_before = tk.DoubleVar(value=0.08)
        self.var_pad_after = tk.DoubleVar(value=0.12)
        self.var_filter_breaths = tk.BooleanVar(value=True)
        # Default crossfade False per user request (seamless cuts like native DaVinci)
        self.var_crossfade = tk.BooleanVar(value=False)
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
        header_frame.pack(fill=tk.X, pady=(0, 8))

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

        # Main Action Button: Remove Silence
        self.btn_remove = tk.Button(
            container,
            text="▶   Удалить тишину (Enter)",
            font=("Segoe UI", 12, "bold"),
            bg=self.ACCENT,
            fg="white",
            activebackground=self.ACCENT_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            cursor="hand2",
            padx=14,
            pady=8,
            command=self._on_remove_clicked,
        )
        self.btn_remove.pack(fill=tk.X, pady=(0, 4))

        # Secondary Button: Undo
        self.btn_undo = tk.Button(
            container,
            text="↩   Отменить нарезку (Ctrl + Z)",
            font=("Segoe UI", 9),
            bg="#2a2a2a",
            fg="#888888",
            activebackground=self.BTN_UNDO_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            cursor="arrow",
            padx=10,
            pady=4,
            state=tk.DISABLED,
            command=self._on_undo_clicked,
        )
        self.btn_undo.pack(fill=tk.X, pady=(0, 8))

        # Settings Card Frame
        card = ttk.Frame(container, style="Card.TFrame", padding=(12, 6, 12, 6))
        card.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        # Header with presets
        top_card = ttk.Frame(card, style="Card.TFrame")
        top_card.pack(fill=tk.X, pady=(0, 3))

        ttk.Label(
            top_card,
            text="Параметры подстройки:",
            style="Card.TLabel",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        # Quick Presets Bar
        preset_frame = ttk.Frame(card, style="Card.TFrame")
        preset_frame.pack(fill=tk.X, pady=(1, 5))

        def _apply_preset(sens, min_sil, pad_b, pad_a):
            self.var_sensitivity.set(sens)
            self.var_min_silence.set(min_sil)
            self.var_pad_before.set(pad_b)
            self.var_pad_after.set(pad_a)

        presets = [
            ("⚡ Shorts / Reels", -22.0, 0.18, 0.06, 0.08),
            ("🎬 YouTube", -26.0, 0.25, 0.08, 0.12),
            ("🎙 Подкаст", -32.0, 0.40, 0.10, 0.15),
        ]

        for title, s, m, pb, pa in presets:
            btn = tk.Button(
                preset_frame,
                text=title,
                font=("Segoe UI", 8),
                bg="#2e2e2e",
                fg="#cfcfcf",
                activebackground="#444444",
                activeforeground="white",
                relief=tk.FLAT,
                cursor="hand2",
                padx=5,
                pady=2,
                command=lambda s=s, m=m, pb=pb, pa=pa: _apply_preset(s, m, pb, pa),
            )
            btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        # Sliders with human-friendly labels and hints
        self._add_slider(
            card,
            "Порог громкости тишины (dB):",
            "← Только явная пауза (-35 dB)  |  Срезать шумы микрофона (-20 dB) →",
            self.var_sensitivity,
            -50.0,
            -10.0,
            format_str="{:.0f} dB",
        )
        self._add_slider(
            card,
            "Мин. длина паузы для вырезания:",
            "Паузы короче этого времени НЕ вырезаются (0.25 с — оптимум)",
            self.var_min_silence,
            0.05,
            1.00,
            format_str="{:.2f} с",
        )
        self._add_slider(
            card,
            "Запас перед фразой (Pre-roll):",
            "Защита от проглатывания первой буквы ('П', 'Т', 'К', 'С')",
            self.var_pad_before,
            0.00,
            0.30,
            format_str="{:.2f} с",
        )
        self._add_slider(
            card,
            "Запас после фразы (Post-roll):",
            "Защита окончаний слов и естественного затухания голоса",
            self.var_pad_after,
            0.00,
            0.30,
            format_str="{:.2f} с",
        )

        # Checkboxes
        ck_frame = ttk.Frame(card, style="Card.TFrame")
        ck_frame.pack(fill=tk.X, pady=(3, 0))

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
            text="Готов • Нажмите 'Удалить тишину' (Esc скрыть)",
            style="Muted.TLabel",
        )
        self.lbl_status.pack(anchor=tk.W, pady=(2, 3))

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
        hint_text: str,
        var: tk.DoubleVar,
        from_: float,
        to_: float,
        format_str: str,
    ) -> None:
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(fill=tk.X, pady=2)

        top_row = ttk.Frame(frame, style="Card.TFrame")
        top_row.pack(fill=tk.X)

        ttk.Label(top_row, text=label_text, style="Card.TLabel").pack(side=tk.LEFT)
        val_lbl = ttk.Label(
            top_row,
            text=format_str.format(var.get()),
            style="Value.TLabel",
        )
        val_lbl.pack(side=tk.RIGHT)

        def _update_val(*args):
            try:
                val_lbl.configure(text=format_str.format(float(var.get())))
            except Exception:
                pass

        var.trace_add("write", _update_val)

        scale = ttk.Scale(
            frame,
            from_=from_,
            to=to_,
            variable=var,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
        )
        scale.pack(fill=tk.X)

        if hint_text:
            ttk.Label(
                frame,
                text=hint_text,
                style="CardMuted.TLabel",
                font=("Segoe UI", 7),
            ).pack(anchor=tk.W, pady=(0, 1))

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
            self.root.attributes("-topmost", True)
            self.root.lift()
            self.root.focus_force()
            self.is_visible = True
            try:
                import ctypes
                hwnd = self.root.winfo_id()
                ctypes.windll.user32.SetForegroundWindow(hwnd)
            except Exception:
                pass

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
        """Thread-safe handler for Alt + S hotkey: ONLY shows/focuses window. Does NOT auto-run."""
        if self.root:
            self.root.after(0, self._handle_hotkey)

    def _handle_hotkey(self) -> None:
        """Shows the window and brings it to front, waiting for user click/enter."""
        self.show()

    def set_status(self, text: str) -> None:
        if self.root:
            self.root.after(0, lambda: self.lbl_status.configure(text=text))

    def set_stats(self, text: str) -> None:
        if self.root:
            self.root.after(0, lambda: self.lbl_stats.configure(text=text))

    def set_progress(self, percent: float) -> None:
        if self.root:
            self.root.after(0, lambda: self.progress_bar.configure(value=percent))

    def _enable_undo(self, enabled: bool) -> None:
        if not self.btn_undo or not self.root:
            return
        if enabled:
            self.btn_undo.configure(
                state=tk.NORMAL,
                bg=self.BTN_UNDO_ACTIVE,
                fg="white",
                cursor="hand2",
            )
        else:
            self.btn_undo.configure(
                state=tk.DISABLED,
                bg="#2a2a2a",
                fg="#888888",
                cursor="arrow",
            )

    def _on_undo_clicked(self) -> None:
        if self.is_running or not self.on_undo:
            return
        if str(self.btn_undo["state"]) == str(tk.DISABLED):
            return

        self.is_running = True
        self._enable_undo(False)
        self.btn_remove.configure(state=tk.DISABLED)
        self.set_status("Отмена нарезки: восстановление клипов...")
        self.set_progress(30.0)

        def _undo_worker():
            try:
                res = self.on_undo(
                    progress_cb=lambda pct, msg: (self.set_progress(pct), self.set_status(msg))
                )
                if res.get("status") == "success":
                    self.set_stats("↩ Исходный таймлайн полностью восстановлен!")
                    self.set_status("Готово")
                    self.set_progress(100.0)
                else:
                    self.set_status(res.get("message", "Ошибка отмены."))
                    self.set_progress(0.0)
            except Exception as e:
                self.set_status(f"❌ Ошибка отмены: {e}")
                self.set_progress(0.0)
            finally:
                self.is_running = False
                self.root.after(
                    0,
                    lambda: self.btn_remove.configure(
                        state=tk.NORMAL, text="▶   Удалить тишину (Enter)"
                    ),
                )

        threading.Thread(target=_undo_worker, daemon=True).start()

    def _on_remove_clicked(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self.btn_remove.configure(state=tk.DISABLED, text="⏳  Обработка...")
        self._enable_undo(False)
        self.set_stats("")
        self.set_status("Инициализация...")
        self.set_progress(5.0)

        # Gather settings
        settings = {
            "threshold_db": float(self.var_sensitivity.get()),
            "min_silence_ms": int(float(self.var_min_silence.get()) * 1000),
            "pad_before_ms": int(float(self.var_pad_before.get()) * 1000),
            "pad_after_ms": int(float(self.var_pad_after.get()) * 1000),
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
                cnt = result.get("processed_count", 1)
                self.set_stats("✅ Готово! Нажмите Ctrl+Z в DaVinci для отмены.")
                self.set_status("Готово! Одно нажатие Ctrl+Z вернёт целый клип.")
                self.set_progress(100.0)
                self.root.after(0, lambda: self._enable_undo(True))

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
                    state=tk.NORMAL, text="▶   Удалить тишину (Enter)"
                ),
            )
