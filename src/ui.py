"""
ui.py - Minimal floating modern dark UI for DaVinci Resolve Silence Remover.
Ultra-simple: One slider for pause length, One button to remove silence.
Hotkeys:
  Alt + S (or Alt + Ы): Open / Focus window
  Enter: Start silence removal
  Ctrl + Z: Instant 1-step undo
  Esc: Hide window
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Callable, Optional
import tkinter as tk
from tkinter import ttk


class DarkSilenceRemoverUI:
    """Compact floating UI window styled for DaVinci Resolve Studio."""

    # Colors
    BG_MAIN = "#1a1a1a"
    BG_CARD = "#242424"
    BG_INPUT = "#2f2f2f"
    FG_MAIN = "#e6e6e6"
    FG_MUTED = "#909090"
    ACCENT = "#d63939"
    ACCENT_HOVER = "#eb4444"
    BTN_UNDO_ACTIVE = "#3a4a5e"
    BTN_UNDO_HOVER = "#4a5d75"

    WIDTH = 340
    HEIGHT = 280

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

        # Single variable: pause duration between words
        self.var_pause_duration = None

        # Widgets
        self.btn_remove = None
        self.btn_undo = None
        self.lbl_status = None
        self.lbl_stats = None
        self.progress_bar = None

    def build(self) -> DarkSilenceRemoverUI:
        """Constructs the minimal Tkinter UI window."""
        root = tk.Tk()
        root.title("Silence Remover AI - DaVinci Resolve")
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

        # Support Russian layout for Ctrl+Z (VK_Z keycode 90)
        def _on_key(event):
            if (event.state & 4) and event.keycode == 90:
                self._on_undo_clicked()
                return "break"

        root.bind("<KeyPress>", _on_key)
        self.root = root

        # Single variable: default pause 0.25 seconds
        self.var_pause_duration = tk.DoubleVar(value=0.25)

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
            font=("Segoe UI", 11, "bold"),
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
            font=("Segoe UI", 7),
        )
        style.configure(
            "Value.TLabel",
            background=self.BG_CARD,
            foreground="#64b5f6",
            font=("Segoe UI", 9, "bold"),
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
            thickness=5,
        )

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, style="Main.TFrame", padding=(14, 10, 14, 10))
        container.pack(fill=tk.BOTH, expand=True)

        # Header
        header_frame = ttk.Frame(container, style="Main.TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(
            header_frame,
            text="🔇  Silence & Noise Remover",
            style="Header.TLabel",
        ).pack(side=tk.LEFT)

        ttk.Label(
            header_frame,
            text="AI 21",
            style="Badge.TLabel",
        ).pack(side=tk.RIGHT)

        # 1. Main Big Button: Remove Silence & Noise
        self.btn_remove = tk.Button(
            container,
            text="▶   Удалить тишину и шумы (Enter)",
            font=("Segoe UI", 11, "bold"),
            bg=self.ACCENT,
            fg="white",
            activebackground=self.ACCENT_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            cursor="hand2",
            padx=12,
            pady=7,
            command=self._on_remove_clicked,
        )
        self.btn_remove.pack(fill=tk.X, pady=(0, 4))

        # Secondary Undo Button
        self.btn_undo = tk.Button(
            container,
            text="↩   Отменить нарезку (Ctrl + Z)",
            font=("Segoe UI", 8),
            bg="#2a2a2a",
            fg="#888888",
            activebackground=self.BTN_UNDO_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            cursor="arrow",
            padx=8,
            pady=3,
            state=tk.DISABLED,
            command=self._on_undo_clicked,
        )
        self.btn_undo.pack(fill=tk.X, pady=(0, 8))

        # 2. Single Setting Card: Pause Duration
        card = ttk.Frame(container, style="Card.TFrame", padding=(10, 6, 10, 6))
        card.pack(fill=tk.X, pady=(0, 6))

        top_row = ttk.Frame(card, style="Card.TFrame")
        top_row.pack(fill=tk.X)

        ttk.Label(
            top_row,
            text="Пауза между словами:",
            style="Card.TLabel",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        val_lbl = ttk.Label(
            top_row,
            text=f"{self.var_pause_duration.get():.2f} с",
            style="Value.TLabel",
        )
        val_lbl.pack(side=tk.RIGHT)

        def _update_val(*args):
            try:
                val_lbl.configure(text=f"{float(self.var_pause_duration.get()):.2f} с")
            except Exception:
                pass

        self.var_pause_duration.trace_add("write", _update_val)

        scale = ttk.Scale(
            card,
            from_=0.10,
            to=1.00,
            variable=self.var_pause_duration,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
        )
        scale.pack(fill=tk.X, pady=(2, 2))

        ttk.Label(
            card,
            text="Паузы, шумы и долгое 'ааа' длиннее этого значения вырезаются",
            style="CardMuted.TLabel",
        ).pack(anchor=tk.W)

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
            text="Готов • Alt + S (Esc скрыть)",
            style="Muted.TLabel",
        )
        self.lbl_status.pack(anchor=tk.W, pady=(1, 2))

        self.progress_bar = ttk.Progressbar(
            bottom_frame,
            mode="determinate",
            style="Red.Horizontal.TProgressbar",
        )
        self.progress_bar.pack(fill=tk.X)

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
        """Thread-safe handler for Alt + S hotkey: ONLY shows/focuses window."""
        if self.root:
            self.root.after(0, self.show)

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
        self.set_status("Отмена: восстановление исходного клипа...")
        self.set_progress(30.0)

        def _undo_worker():
            try:
                res = self.on_undo(
                    progress_cb=lambda pct, msg: (self.set_progress(pct), self.set_status(msg))
                )
                if res.get("status") == "success":
                    self.set_stats("↩ Исходный целый клип полностью восстановлен!")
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
                        state=tk.NORMAL, text="▶   Удалить тишину и шумы (Enter)"
                    ),
                )

        threading.Thread(target=_undo_worker, daemon=True).start()

    def _on_remove_clicked(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self.btn_remove.configure(state=tk.DISABLED, text="⏳  Анализ и нарезка...")
        self._enable_undo(False)
        self.set_stats("")
        self.set_status("Анализ нейросетью...")
        self.set_progress(5.0)

        # Pause duration in milliseconds
        pause_ms = int(float(self.var_pause_duration.get()) * 1000)
        settings = {
            "min_silence_ms": pause_ms,
            "threshold": 0.45,  # Balanced Silero VAD threshold (detects words, rejects noise)
            "pad_before_ms": 70,  # 0.07s pre-roll (protects start of words)
            "pad_after_ms": 90,   # 0.09s post-roll (protects word endings)
            "cut_hesitations": True,  # Cuts long monotone "aaaa", "eeee", "mmmm" > 0.6s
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
                self.set_stats(f"✅ Удалено {sec:.1f} с мусора и тишины ({segs} сегм.)")
                self.set_status("Готово! Для отмены нажмите Ctrl+Z.")
                self.set_progress(100.0)
                self.root.after(0, lambda: self._enable_undo(True))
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
                    state=tk.NORMAL, text="▶   Удалить тишину и шумы (Enter)"
                ),
            )
