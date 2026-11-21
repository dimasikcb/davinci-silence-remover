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
    Main execution pipeline using Silero VAD v5 neural network.
    Preserves quiet whisper, drawn-out vowels (aaaa), and allows 1-click Ctrl+Z restore.
    """
    if progress_cb:
        progress_cb(5.0, "Подключение к DaVinci Resolve...")

    rtl = ResolveTimeline()
    fps = rtl.fps
    all_track_clips = rtl.get_all_clips()

    # Check for selected clips on the timeline
    selected_items = rtl.timeline.GetSelectedClips() or []
    has_selection = len(selected_items) > 0

    if has_selection:
        selected_clip_metas: list[ClipMeta] = []
        for (t_type, t_idx), clist in all_track_clips.items():
            for c in clist:
                if any(
                    (c.item.GetName() == sel.GetName() and c.item.GetStart() == sel.GetStart() and c.item.GetEnd() == sel.GetEnd())
                    for sel in selected_items
                ):
                    selected_clip_metas.append(c)

        if not selected_clip_metas:
            reference_clips = all_track_clips.get(("video", 1), []) or all_track_clips.get(("audio", 1), [])
            target_clips = None
        else:
            ref_video = [c for c in selected_clip_metas if c.track_type == "video"]
            ref_audio = [c for c in selected_clip_metas if c.track_type == "audio"]
            reference_clips = ref_video if ref_video else ref_audio
            target_clips = selected_clip_metas

        if progress_cb:
            progress_cb(12.0, f"Выделено {len(selected_items)} клип(ов). Анализ нейросетью...")
    else:
        target_clips = None
        v1_clips = all_track_clips.get(("video", 1), [])
        if not v1_clips:
            a1_clips = all_track_clips.get(("audio", 1), [])
            if not a1_clips:
                raise RuntimeError("На таймлайне не найдено ни одного клипа.")
            reference_clips = a1_clips
        else:
            reference_clips = v1_clips

        if progress_cb:
            progress_cb(12.0, f"Обработка всего таймлайна нейросетью ({len(reference_clips)} клипов)...")

    vad = VADEngine()
    all_silence_ranges: list[TimeRange] = []
    total_clips = len(reference_clips)

    threshold = float(settings.get("threshold", 0.45))
    min_silence_ms = int(settings.get("min_silence_ms", 250))
    pad_before_ms = int(settings.get("pad_before_ms", 70))
    pad_after_ms = int(settings.get("pad_after_ms", 90))
    filter_breaths = bool(settings.get("filter_breaths", True))
    cut_hesitations = bool(settings.get("cut_hesitations", True))

    for idx, clip in enumerate(reference_clips):
        if not clip.file_path or not os.path.isfile(clip.file_path):
            continue

        clip_start_sec = clip.source_start / fps
        clip_dur_sec = clip.duration / fps

        if progress_cb:
            clip_name = os.path.basename(clip.file_path)
            progress_cb(
                20.0 + (idx / max(1, total_clips)) * 35.0,
                f"Анализ нейросетью {idx+1}/{total_clips}: {clip_name}...",
            )

        audio = load_audio(
            clip.file_path,
            start_sec=clip_start_sec,
            duration_sec=clip_dur_sec,
        )

        if len(audio) < 512:
            continue

        silence_ranges = vad.get_silence_timeline_ranges(
            audio=audio,
            clip_tl_start=clip.start_frame,
            clip_duration=clip.duration,
            fps=fps,
            threshold=threshold,
            min_silence_ms=min_silence_ms,
            pad_before_ms=pad_before_ms,
            pad_after_ms=pad_after_ms,
            filter_breaths=filter_breaths,
            cut_hesitations=cut_hesitations,
            progress_cb=progress_cb,
        )
        all_silence_ranges.extend(silence_ranges)

    if not all_silence_ranges:
        return {"status": "no_silence", "message": "Тишина не обнаружена (всё заполнено речью)."}

    # Execute timeline editing (Ripple Delete across all tracks)
    editor = TimelineEditor(rtl)
    result = editor.apply_silence_removal(
        all_track_clips=all_track_clips,
        silence_ranges=all_silence_ranges,
        target_clip_metas=target_clips,
        apply_fades=False,
        fade_frames=0,
        progress_cb=progress_cb,
    )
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
    last_undo_time = 0.0

    def _on_hotkey():
        nonlocal last_trigger_time
        now = time.time()
        # Debounce: ignore repeated hits within 0.4s
        if now - last_trigger_time < 0.4:
            return
        last_trigger_time = now
        ui.on_hotkey_pressed()

    # Method 1: Low-level keyboard hook by physical scan codes
    try:
        import keyboard

        def _on_key(e):
            nonlocal last_undo_time
            if e.event_type != "down":
                return

            # Hotkey 1: Alt + S (scan code 31 = 'S'/'Ы')
            if e.scan_code == 31 or (e.name and e.name.lower() in ("s", "ы")):
                if bool(user32.GetAsyncKeyState(0x12) & 0x8000):
                    _on_hotkey()
                    return

            # Hotkey 2: Ctrl + Z (scan code 44 = 'Z'/'Я') for instant 1-step undo
            if e.scan_code == 44 or (e.name and e.name.lower() in ("z", "я")):
                # Check if Ctrl (VK_CONTROL = 0x11) is depressed
                if bool(user32.GetAsyncKeyState(0x11) & 0x8000):
                    if TimelineEditor._last_backup_clips is not None:
                        now = time.time()
                        if now - last_undo_time > 0.8:
                            last_undo_time = now
                            ui.root.after(0, ui._on_undo_clicked)

        keyboard.hook(_on_key)

        # Fallbacks for standard hotkey listeners
        try:
            keyboard.add_hotkey("alt+s", _on_hotkey, suppress=False)
            keyboard.add_hotkey("alt+ы", _on_hotkey, suppress=False)
        except Exception:
            pass

        print("[✓] Hotkey hook: Alt+S / Alt+Ы и Ctrl+Z активны.")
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
