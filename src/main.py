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

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.resolve_api import ResolveTimeline, ClipMeta
from src.audio_loader import load_audio
from src.vad_engine import VADEngine, TimeRange
from src.editor import TimelineEditor
from src.ui import DarkSilenceRemoverUI

IPC_PORT = 49281


def run_silence_removal_pipeline(settings: dict, progress_cb=None) -> dict:
    """
    Main execution pipeline triggered by user clicking the button or pressing Enter.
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
        else:
            ref_video = [c for c in selected_clip_metas if c.track_type == "video"]
            ref_audio = [c for c in selected_clip_metas if c.track_type == "audio"]
            reference_clips = ref_video if ref_video else ref_audio

        if progress_cb:
            progress_cb(12.0, f"Выделено {len(selected_items)} клип(ов). Анализ аудио...")
    else:
        v1_clips = all_track_clips.get(("video", 1), [])
        if not v1_clips:
            a1_clips = all_track_clips.get(("audio", 1), [])
            if not a1_clips:
                raise RuntimeError("На таймлайне не найдено ни одного клипа.")
            reference_clips = a1_clips
        else:
            reference_clips = v1_clips

        if progress_cb:
            progress_cb(12.0, f"Обработка всего таймлайна ({len(reference_clips)} клипов)...")

    vad = VADEngine()
    all_silence_ranges: list[TimeRange] = []
    total_clips = len(reference_clips)

    for idx, clip in enumerate(reference_clips):
        if not clip.file_path or not os.path.isfile(clip.file_path):
            continue

        clip_start_sec = clip.source_start / fps
        clip_dur_sec = clip.duration / fps

        if progress_cb:
            clip_name = os.path.basename(clip.file_path)
            progress_cb(
                20.0 + (idx / max(1, total_clips)) * 35.0,
                f"Чтение аудио {idx+1}/{total_clips}: {clip_name}...",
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
            threshold=settings.get("threshold", 0.45),
            min_silence_ms=settings.get("min_silence_ms", 250),
            pad_before_ms=settings.get("pad_before_ms", 80),
            pad_after_ms=settings.get("pad_after_ms", 120),
            filter_breaths=settings.get("filter_breaths", True),
            progress_cb=progress_cb,
        )
        all_silence_ranges.extend(silence_ranges)

    if not all_silence_ranges:
        return {"status": "no_silence", "message": "Тишина или паузы не обнаружены (всё заполнено речью)."}

    # Execute timeline editing (Ripple Delete across all tracks)
    editor = TimelineEditor(rtl)
    result = editor.apply_silence_removal(
        all_track_clips=all_track_clips,
        silence_ranges=all_silence_ranges,
        apply_fades=settings.get("crossfade", False),
        fade_frames=3,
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
    """Sets up debounced global hotkey Alt+S and Alt+Ы (Russian layout)."""
    last_trigger_time = 0.0

    def _on_hotkey():
        nonlocal last_trigger_time
        now = time.time()
        # Debounce: ignore repeated hits within 0.4s
        if now - last_trigger_time < 0.4:
            return
        last_trigger_time = now
        ui.on_hotkey_pressed()

    # Use pynput GlobalHotKeys for cross-layout reliability
    try:
        from pynput import keyboard as pynput_kb

        hotkeys = pynput_kb.GlobalHotKeys({
            "<alt>+s": _on_hotkey,
            "<alt>+ы": _on_hotkey,
        })
        hotkeys.daemon = True
        hotkeys.start()
        print("[✓] Hotkey hook: Alt+S / Alt+Ы активен.")
    except Exception as e:
        # Fallback to keyboard library if pynput fails
        try:
            import keyboard
            keyboard.add_hotkey("alt+s", _on_hotkey, suppress=False)
            print("[✓] Fallback keyboard hook: Alt+S активен.")
        except Exception as e2:
            print(f"[!] Warning registering hotkey: {e2}")


def main():
    # 1. Single Instance Check: if already running, focus existing window and exit!
    if try_signal_existing_instance():
        print("[✓] Окно уже запущено — выведено на передний план.")
        sys.exit(0)

    print("=" * 60)
    print("   DaVinci Resolve Silence Remover (AI) v2.1")
    print("   Горячая клавиша: Alt + S (или Alt + Ы) -> открыть панель")
    print("   Enter: удалить тишину  |  Ctrl + Z: отменить нарезку")
    print("   Esc: скрыть окно")
    print("=" * 60)

    # 2. Build UI
    ui = DarkSilenceRemoverUI(
        on_process_callback=run_silence_removal_pipeline,
        on_undo_callback=run_undo_pipeline,
    )
    ui.build()

    # 3. Start IPC server to accept future 'SHOW' signals
    try:
        server_sock = start_ipc_server(ui)
    except Exception as e:
        print(f"[!] IPC Server error: {e}")

    # 4. Setup debounced global hotkey
    setup_global_hotkeys(ui)

    # 5. Show window and wait for user action (NO AUTO-RUN!)
    ui.show()
    print("[✓] Панель готова к работе. Выделите клипы и нажмите 'Удалить тишину'.")

    try:
        ui.root.mainloop()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
