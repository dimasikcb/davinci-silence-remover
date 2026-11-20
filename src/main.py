"""
main.py - Entry point for DaVinci Resolve Silence Remover (AI).
Supports selected clips, multi-track ripple deletion, and robust global hotkey Alt+S.
"""

from __future__ import annotations

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import keyboard
from src.resolve_api import ResolveTimeline, ClipMeta
from src.audio_loader import load_audio
from src.vad_engine import VADEngine, TimeRange
from src.editor import TimelineEditor
from src.ui import DarkSilenceRemoverUI


def run_silence_removal_pipeline(settings: dict, progress_cb=None) -> dict:
    """
    Main execution pipeline triggered by Alt + S or Remove Silence button.
    Supports both selected clips and entire timeline processing.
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
        # Find which ClipMeta objects correspond to selected items
        selected_clip_metas: list[ClipMeta] = []
        for (t_type, t_idx), clist in all_track_clips.items():
            for c in clist:
                if any(
                    (c.item.GetName() == sel.GetName() and c.item.GetStart() == sel.GetStart() and c.item.GetEnd() == sel.GetEnd())
                    for sel in selected_items
                ):
                    selected_clip_metas.append(c)

        if not selected_clip_metas:
            # Fallback if names/times didn't match directly
            reference_clips = all_track_clips.get(("video", 1), []) or all_track_clips.get(("audio", 1), [])
        else:
            # Use selected video clips or selected audio clips as audio reference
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

    # Analyze audio across reference clips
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
        apply_fades=settings.get("crossfade", True),
        fade_frames=3,
        progress_cb=progress_cb,
    )
    return result


def setup_global_hotkeys(ui: DarkSilenceRemoverUI) -> None:
    """Sets up robust global hotkey Alt+S using multiple redundant handlers."""
    # Method 1: keyboard library
    try:
        keyboard.add_hotkey("alt+s", ui.on_hotkey_pressed, suppress=False)
        print("[✓] keyboard hook: Alt+S зарегистрирован.")
    except Exception as e:
        print(f"[!] keyboard hook warning: {e}")

    # Method 2: pynput fallback (works across tricky focus transitions)
    try:
        from pynput import keyboard as pynput_kb

        def _pynput_trigger():
            ui.on_hotkey_pressed()

        hotkey_listener = pynput_kb.GlobalHotKeys({
            "<alt>+s": _pynput_trigger,
            "<alt>+ы": _pynput_trigger,  # Russian layout support!
        })
        hotkey_listener.daemon = True
        hotkey_listener.start()
        print("[✓] pynput hook: Alt+S (и Alt+Ы) зарегистрирован.")
    except Exception as e:
        print(f"[!] pynput hook warning: {e}")


def main():
    print("=" * 60)
    print("   DaVinci Resolve Silence Remover (AI) v2.0")
    print("   Горячая клавиша: Alt + S -> АВТОМАТИЧЕСКАЯ НАРЕЗКА")
    print("   Клавиша Esc: скрыть окно")
    print("=" * 60)

    ui = DarkSilenceRemoverUI(on_process_callback=run_silence_removal_pipeline)
    ui.build()

    setup_global_hotkeys(ui)

    # Show window on initial startup
    ui.show()
    print("[✓] Скрипт активен! Выделите клип в DaVinci и нажмите Alt+S.")

    # If launched with --auto-run (e.g. from DaVinci Scripts menu), immediately start processing!
    if "--auto-run" in sys.argv:
        ui.root.after(150, ui._on_remove_clicked)

    try:
        ui.root.mainloop()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
