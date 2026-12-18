"""
ui.py - Minimal floating modern dark UI for DaVinci Resolve Silence Remover.
Hotkeys:
  Alt + S (or Alt + Ы): Open / Focus window
  Enter: Start silence removal (runs silently in background from disk)
  Ctrl + Z: Instant 1-step Undo (restores original state)
  Ctrl + Shift + Z: Redo (restores cut back)
  Esc: Hide window (keeps background processing running)
"""

from __future__ import annotations

import threading
from typing import Callable, Optional, Tuple
import tkinter as tk
from tkinter import ttk


class DarkSilenceRemoverUI:
    """Compact floating UI window styled for DaVinci Resolve Studio."""

    BG_MAIN = "#1a1a1a"
    BG_CARD = "#242424"
    BG_INPUT = "#2f2f2f"
    FG_MAIN = "#e6e6e6"
    FG_MUTED = "#909090"
    ACCENT = "#d63939"
    ACCENT_HOVER = "#eb4444"
    BTN_STOP = "#c2621a"
    BTN_STOP_HOVER = "#d97324"
    BTN_UNDO_ACTIVE = "#3a4a5e"
    BTN_UNDO_HOVER = "#4a5d75"

    WIDTH = 370
    HEIGHT = 300

    def __init__(
        self,
        on_process_callback: Callable[..., dict],
        on_undo_callback: Optional[Callable[..., dict]] = None,
        on_redo_callback: Optional[Callable[..., dict]] = None,
        on_scope_check_callback: Optional[Callable[[], str]] = None,
        get_history_counts_callback: Optional[Callable[[], Tuple[int, int]]] = None,
    ):
        self.on_process = on_process_callback
        self.on_undo = on_undo_callback
        self.on_redo = on_redo_callback
        self.on_scope_check = on_scope_check_callback
        self.get_history_counts = get_history_counts_callback
        self.on_history_sync: Optional[Callable[[], None]] = None

        self.root: Optional[tk.Tk] = None
        self.is_visible = False
        self.is_running = False
        self._cancel_event: Optional[threading.Event] = None

        self.var_pause_duration = None

        self.btn_remove = None
        self.btn_undo = None
        self.btn_redo = None
        self.lbl_scope = None
        self.lbl_status = None
        self.lbl_stats = None
        self.progress_bar = None

    def set_history_sync_callback(self, cb: Callable[[], None]) -> None:
        self.on_history_sync = cb

    def build(self) -> DarkSilenceRemoverUI:
        """Constructs the minimal Tkinter UI window."""
        root = tk.Tk()
        root.title("Silence Remover AI - DaVinci Resolve")
        root.configure(bg=self.BG_MAIN)
        root.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        root.resizable(False, False)
        root.attributes("-topmost", True)

        root.protocol("WM_DELETE_WINDOW", self.hide)
        root.bind("<Escape>", lambda event: self._on_escape_pressed())
        root.bind("<Return>", lambda event: self._on_remove_clicked())

        # Unified Ctrl+Z / Ctrl+Shift+Z handler (works on EN & RU layouts without double-firing).
        # Alt+Z also works here, so undo is reachable without focusing Resolve.
        def _on_key(event):
            ctrl = bool(event.state & 4)
            shift = bool(event.state & 1)
            alt = bool(event.state & 8)  # Mod1 = Alt on Windows
            if event.keycode == 90:  # Z / Я
                if ctrl and shift:
                    self._on_redo_clicked()
                    return "break"
                if ctrl or alt:
                    self._on_undo_clicked()
                    return "break"
            return None

        root.bind("<KeyPress>", _on_key)
        root.bind("<FocusIn>", lambda event: self.refresh_scope())
        self.root = root

        self.var_pause_duration = tk.DoubleVar(value=0.25)

        self._apply_styles()
        self._build_layout()
        self._center_window()
        self._refresh_history_buttons()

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

        header_frame = ttk.Frame(container, style="Main.TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(
            header_frame,
            text="🔇  Silence & Noise Remover",
            style="Header.TLabel",
        ).pack(side=tk.LEFT)

        ttk.Label(
            header_frame,
            text="Whisper AI",
            style="Badge.TLabel",
        ).pack(side=tk.RIGHT)

        # 1. Main Big Button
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

        # 2. Undo & Redo Row
        history_row = ttk.Frame(container, style="Main.TFrame")
        history_row.pack(fill=tk.X, pady=(0, 8))

        self.btn_undo = tk.Button(
            history_row,
            text="↩  Отменить (Alt+Z)",
            font=("Segoe UI", 8),
            bg="#2a2a2a",
            fg="#888888",
            activebackground=self.BTN_UNDO_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            cursor="arrow",
            padx=6,
            pady=3,
            state=tk.DISABLED,
            command=self._on_undo_clicked,
        )
        self.btn_undo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))

        self.btn_redo = tk.Button(
            history_row,
            text="↪  Вернуть (Ctrl+Shift+Z)",
            font=("Segoe UI", 8),
            bg="#2a2a2a",
            fg="#888888",
            activebackground=self.BTN_UNDO_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            cursor="arrow",
            padx=6,
            pady=3,
            state=tk.DISABLED,
            command=self._on_redo_clicked,
        )
        self.btn_redo.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0))

        # 3. Single Setting Card: Pause Duration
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
            text="Паузы длиннее порога, писки, щелчки и вздохи удаляются",
            style="CardMuted.TLabel",
        ).pack(anchor=tk.W)

        # Status and Progress Bar
        bottom_frame = ttk.Frame(container, style="Main.TFrame")
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.lbl_scope = ttk.Label(
            bottom_frame,
            text="",
            style="Muted.TLabel",
            foreground="#64b5f6",
        )
        self.lbl_scope.pack(anchor=tk.W)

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
            self.refresh_scope()
            self._refresh_history_buttons()

    def refresh_scope(self) -> None:
        if not self.on_scope_check or not self.root or self.is_running:
            return

        def _bg():
            try:
                text = self.on_scope_check()
                if self.root and not self.is_running:
                    self.root.after(0, lambda: self.lbl_scope.configure(text=text))
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()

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

    def _set_btn_state(self, btn: tk.Button, enabled: bool) -> None:
        if not btn:
            return
        if enabled:
            btn.configure(
                state=tk.NORMAL,
                bg=self.BTN_UNDO_ACTIVE,
                fg="white",
                cursor="hand2",
            )
        else:
            btn.configure(
                state=tk.DISABLED,
                bg="#2a2a2a",
                fg="#888888",
                cursor="arrow",
            )

    def _refresh_history_buttons(self) -> None:
        if not self.root:
            return
        undo_cnt, redo_cnt = (0, 0)
        if self.get_history_counts:
            try:
                undo_cnt, redo_cnt = self.get_history_counts()
            except Exception:
                pass
        if self.btn_undo:
            self.btn_undo.configure(text=f"↩  Отменить (Alt+Z){f' [{undo_cnt}]' if undo_cnt > 1 else ''}")
            self._set_btn_state(self.btn_undo, undo_cnt > 0 and not self.is_running)
        if self.btn_redo:
            self.btn_redo.configure(text=f"↪  Вернуть (Ctrl+Shift+Z){f' [{redo_cnt}]' if redo_cnt > 1 else ''}")
            self._set_btn_state(self.btn_redo, redo_cnt > 0 and not self.is_running)
        if self.on_history_sync:
            self.on_history_sync()

    def _run_history_action(self, action_cb: Optional[Callable[..., dict]], start_msg: str, success_stat: str) -> None:
        if self.is_running or not action_cb:
            return

        self.is_running = True
        self._set_btn_state(self.btn_undo, False)
        self._set_btn_state(self.btn_redo, False)
        self.btn_remove.configure(state=tk.DISABLED)
        self.set_status(start_msg)
        self.set_progress(30.0)

        def _worker():
            try:
                res = action_cb(
                    progress_cb=lambda pct, msg: (self.set_progress(pct), self.set_status(msg))
                )
                if res.get("status") == "success":
                    self.set_stats(success_stat)
                    self.set_status("Готово")
                    self.set_progress(100.0)
                else:
                    self.set_status(res.get("message", "Не удалось выполнить."))
                    self.set_progress(0.0)
            except Exception as e:
                self.set_status(f"❌ Ошибка: {e}")
                self.set_progress(0.0)
            finally:
                def _finish_history_ui():
                    self.is_running = False
                    self.btn_remove.configure(state=tk.NORMAL, text="▶   Удалить тишину и шумы (Enter)")
                    self._refresh_history_buttons()
                    self.refresh_scope()

                self.root.after(0, _finish_history_ui)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_undo_clicked(self) -> None:
        if self.btn_undo and str(self.btn_undo["state"]) == str(tk.DISABLED):
            return
        self._run_history_action(
            self.on_undo,
            "Отмена: возврат исходного состояния...",
            "↩ Изменения отменены (Ctrl+Shift+Z — вернуть обратно)",
        )

    def _on_redo_clicked(self) -> None:
        if self.btn_redo and str(self.btn_redo["state"]) == str(tk.DISABLED):
            return
        self._run_history_action(
            self.on_redo,
            "Возврат: повторное применение нарезки...",
            "↪ Нарезка возвращена обратно",
        )

    def _on_escape_pressed(self) -> None:
        """Stops active silence removal cleanly on Esc, or hides the window when idle."""
        if self.is_running and self._cancel_event is not None:
            self._on_stop_clicked()
        else:
            self.hide()

    def _on_stop_clicked(self) -> None:
        """Signals active silence removal to stop safely before touching the timeline."""
        if not self.is_running or self._cancel_event is None or self._cancel_event.is_set():
            return
        self._cancel_event.set()
        if self.btn_remove:
            self.btn_remove.configure(
                state=tk.DISABLED,
                text="⏳  Остановка нарезки...",
                cursor="arrow",
            )
        self.set_status("Остановка нарезки (таймлайн не изменится)...")

    def _on_remove_clicked(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self._cancel_event = threading.Event()
        self.btn_remove.configure(
            state=tk.NORMAL,
            text="⏹   Остановить нарезку (Esc)",
            bg=self.BTN_STOP,
            activebackground=self.BTN_STOP_HOVER,
            cursor="hand2",
            command=self._on_stop_clicked,
        )
        self._set_btn_state(self.btn_undo, False)
        self._set_btn_state(self.btn_redo, False)
        self.set_stats("")
        self.set_status("Чтение аудио с диска в фоне...")
        self.set_progress(5.0)

        pause_ms = int(float(self.var_pause_duration.get()) * 1000)
        settings = {
            "min_silence_ms": pause_ms,
            "threshold": 0.40,
            "pad_before_ms": 70,
            "pad_after_ms": 85,
            "filter_breaths": True,
            "cut_hesitations": True,
            "cut_coughs": True,
            "use_whisper": True,
            "language": "ru",
            "whisper_size": "small",
        }

        threading.Thread(
            target=self._worker_thread,
            args=(settings, self._cancel_event),
            daemon=True,
        ).start()

    def _worker_thread(self, settings: dict, cancel_event: threading.Event) -> None:
        try:
            result = self.on_process(
                settings=settings,
                progress_cb=lambda pct, msg: (self.set_progress(pct), self.set_status(msg)),
                cancel_event=cancel_event,
            )

            status = result.get("status")
            if status == "success":
                sec = result.get("silence_sec", 0.0)
                segs = result.get("segments_count", 0)
                self.set_stats(f"✅ Удалено {sec:.1f} с мусора и тишины ({segs} сегм.)")
                self.set_status("Готово! Отменить: Ctrl+Z • Вернуть: Ctrl+Shift+Z")
                self.set_progress(100.0)
            elif status == "cancelled":
                self.set_stats("")
                self.set_status(result.get("message", "⏹ Нарезка остановлена (таймлайн не изменён)."))
                self.set_progress(0.0)
            else:
                msg = result.get("message", "Завершено.")
                self.set_status(msg)
                self.set_progress(0.0)

        except Exception as exc:
            err_msg = str(exc)
            self.set_status(f"❌ Ошибка: {err_msg}")
            self.set_progress(0.0)
        finally:
            def _finish_worker_ui():
                self.is_running = False
                self._cancel_event = None
                self.btn_remove.configure(
                    state=tk.NORMAL,
                    text="▶   Удалить тишину и шумы (Enter)",
                    bg=self.ACCENT,
                    activebackground=self.ACCENT_HOVER,
                    cursor="hand2",
                    command=self._on_remove_clicked,
                )
                self._refresh_history_buttons()
                self.refresh_scope()

            self.root.after(0, _finish_worker_ui)
