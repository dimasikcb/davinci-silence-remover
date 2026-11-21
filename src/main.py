"""
main.py - Entry point for DaVinci Resolve Silence Remover (AI).
Features:
- Single-instance enforcement (Windows Mutex & Localhost IPC)
- Hotkeys: Alt + S / Alt + Ы (brings window to front)
- Enter: start silence removal
- Ctrl + Z: reliable timeline undo
- No auto-run on start: opens window and waits for user click
"""

from __future__ import annotations

import os
import sys
import time
import socket
import threading
import traceback

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# Crash logger for windowless pythonw
def _log_unhandled_exception(exc_type, exc_value, exc_tb):
    log_path = os.path.join(PROJECT_DIR, "crash.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n--- Crash at {time.ctime()} ---\n")
        traceback.print_exception(exc_type, exc_value, exc_tb, file=f)

sys.excepthook = _log_unhandled_exception

# Prevent crashes when running without a console (pythonw)
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from src.resolve_api import ResolveTimeline, ClipMeta
from src.audio_loader import load_audio
from src.vad_engine import VADEngine, TimeRange
from src.editor import TimelineEditor
from src.ui import DarkSilenceRemoverUI

IPC_PORT = 49281


def run_silence_removal_pipeline(settings: dict, progress_cb=None) -> dict:
    """
    Main execution pipeline using DaVinci Resolve's native atomic RippleDeleteSilence API.
    Provides 100% native Ctrl+Z undo (1 step in DaVinci restores the entire uncut clip).
    """
    if progress_cb:
        progress_cb(10.0, "Подключение к DaVinci Resolve...")

    rtl = ResolveTimeline()

    # Check for selected clips on the timeline
    selected_items = rtl.timeline.GetSelectedClips() or []
    target_audio_items = []

    if selected_items:
        # Collect time ranges of all selected items
        selected_ranges = [(int(it.GetStart()), int(it.GetEnd())) for it in selected_items]
        # Find all audio items intersecting selected ranges
        _, a_count = rtl.get_track_counts()
        for a_idx in range(1, a_count + 1):
            for a_it in rtl.timeline.GetItemListInTrack("audio", a_idx) or []:
                s, e = int(a_it.GetStart()), int(a_it.GetEnd())
                if any(max(s, sel_s) < min(e, sel_e) for sel_s, sel_e in selected_ranges):
                    target_audio_items.append(a_it)
        if progress_cb:
            progress_cb(25.0, f"Выделено {len(selected_items)} клип(ов). Анализ...")
    else:
        # If no clips selected, process all clips on A1
        target_audio_items = rtl.timeline.GetItemListInTrack("audio", 1) or []
        if progress_cb:
            progress_cb(25.0, f"Обработка всего таймлайна ({len(target_audio_items)} клип(ов))...")

    if not target_audio_items:
        raise RuntimeError("На таймлайне не найдено аудио-клипов для нарезки.")

    # Execute native atomic silence removal
    editor = TimelineEditor(rtl)
    result = editor.apply_native_ripple_delete_silence(
        target_items=target_audio_items,
        options=settings,
        progress_cb=progress_cb,
    )
    return result
    return result


def run_undo_pipeline(progress_cb=None) -> dict:
    """Restores the timeline state prior to the last silence removal."""
    rtl = ResolveTimeline()
    editor = TimelineEditor(rtl)
    return editor.undo_silence_removal(progress_cb=progress_cb)


def try_signal_existing_instance() -> bool:
    """
    Checks if an instance is already running by attempting to connect to IPC_PORT.
    If running, sends 'SHOW' and returns True.
    """
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        sock.connect(("127.0.0.1", IPC_PORT))
        sock.sendall(b"SHOW\n")
        sock.close()
        return True
    except (socket.error, OSError):
        return False


def start_ipc_server(ui: DarkSilenceRemoverUI) -> socket.socket:
    """Starts listening on IPC_PORT to handle requests from secondary instances."""
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", IPC_PORT))
    server_sock.listen(5)

    def _listen():
        while True:
            try:
                conn, _ = server_sock.accept()
                data = conn.recv(1024)
                conn.close()
                if b"SHOW" in data:
                    ui.root.after(0, ui.show)
            except Exception:
                break

    threading.Thread(target=_listen, daemon=True).start()
    return server_sock


def setup_global_hotkeys(ui: DarkSilenceRemoverUI) -> None:
    """Sets up robust global hotkey Alt+S and Alt+Ы (Russian layout) using low-level scan codes."""
    import ctypes
    user32 = ctypes.windll.user32
    last_trigger_time = 0.0

    def _on_hotkey():
        nonlocal last_trigger_time
        now = time.time()
        # Debounce: ignore repeated hits within 0.4s
        if now - last_trigger_time < 0.4:
            return
        last_trigger_time = now
        ui.on_hotkey_pressed()

    # Method 1: Low-level keyboard hook by physical scan code (31 = 'S'/'Ы' on standard keyboards)
    try:
        import keyboard

        def _on_key(e):
            if e.event_type != "down":
                return
            # Scan code 31 is the physical key 'S' regardless of Russian/English layout
            if e.scan_code == 31 or (e.name and e.name.lower() in ("s", "ы")):
                # Check if Alt (VK_MENU = 0x12) is currently depressed
                if bool(user32.GetAsyncKeyState(0x12) & 0x8000):
                    _on_hotkey()

        keyboard.hook(_on_key)

        # Fallbacks for standard hotkey listeners
        try:
            keyboard.add_hotkey("alt+s", _on_hotkey, suppress=False)
            keyboard.add_hotkey("alt+ы", _on_hotkey, suppress=False)
        except Exception:
            pass

        print("[✓] Hotkey hook: Alt+S / Alt+Ы (код 31) успешно активирован.")
    except Exception as e:
        print(f"[!] Ошибка установки глобального хука: {e}")


def debug_log(msg: str):
    log_path = os.path.join(PROJECT_DIR, "debug.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def main():
    debug_log("Starting main()...")
    # 1. Single Instance Check: if already running, focus existing window and exit!
    if try_signal_existing_instance():
        debug_log("Existing instance detected via IPC. Exiting.")
        sys.exit(0)

    debug_log("Primary instance confirmed. Initializing UI...")
    ui = DarkSilenceRemoverUI(
        on_process_callback=run_silence_removal_pipeline,
        on_undo_callback=run_undo_pipeline,
    )
    ui.build()
    debug_log("UI built.")

    try:
        server_sock = start_ipc_server(ui)
        debug_log("IPC server started.")
    except Exception as e:
        debug_log(f"IPC Server error: {e}")

    debug_log("Setting up global hotkeys...")
    setup_global_hotkeys(ui)
    debug_log("Global hotkeys set up.")

    ui.show()
    debug_log("ui.show() called. Entering mainloop...")

    try:
        ui.root.mainloop()
        debug_log("mainloop() exited normally.")
    except KeyboardInterrupt:
        debug_log("KeyboardInterrupt in mainloop.")
    except Exception as e:
        debug_log(f"Exception in mainloop: {e}")
    finally:
        debug_log("Exiting main().")


if __name__ == "__main__":
    main()
