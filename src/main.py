"""
main.py - Entry point for DaVinci Resolve Silence Remover (AI).
Features:
- Single-instance enforcement (Localhost IPC)
- Background preloading of Silero VAD v5 + Whisper small
- Silent disk-based audio reading via OTIO (reads saved .wav/.mp4 directly, no Deliver render!)
- Full selection support: selected clips, In/Out marks, speed-changed clips, or whole timeline
- Smart multi-step Undo (Ctrl+Z) & Redo (Ctrl+Shift+Z) across Resolve & app restarts
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import socket
import threading
import traceback
from typing import Dict, List, Optional, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


def _log_unhandled_exception(exc_type, exc_value, exc_tb):
    log_path = os.path.join(PROJECT_DIR, "crash.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n--- Crash at {time.ctime()} ---\n")
        traceback.print_exception(exc_type, exc_value, exc_tb, file=f)
    if sys.__excepthook__ is not _log_unhandled_exception:
        sys.__excepthook__(exc_type, exc_value, exc_tb)


sys.excepthook = _log_unhandled_exception

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from src.resolve_api import ResolveTimeline, ClipMeta
from src.audio_loader import load_audio
from src.otio_audio import OTIOAudioResolver
from src.vad_engine import VADEngine, TimeRange, OperationCancelled
from src.editor import TimelineEditor, clip_meta_key
from src.ui import DarkSilenceRemoverUI

IPC_PORT = 49281
_resolve_lock = threading.Lock()
_hotkey_state: Dict[str, object] = {
    "can_undo_resolve": False,
    "can_redo_resolve": False,
    "clean_undo_boundary": False,
    "undo_cooldown_until": 0.0,
    "redo_cooldown_until": 0.0,
}


def _update_hotkey_state_from_rtl(rtl: Optional[ResolveTimeline]) -> None:
    """Updates WH_KEYBOARD_LL undo/redo matching flags synchronously while holding _resolve_lock."""
    if rtl is None:
        _hotkey_state["can_undo_resolve"] = False
        _hotkey_state["can_redo_resolve"] = False
        _hotkey_state["clean_undo_boundary"] = False
        return
    try:
        _hotkey_state["can_undo_resolve"] = TimelineEditor.timeline_matches_undo_top(rtl)
        _hotkey_state["can_redo_resolve"] = TimelineEditor.timeline_matches_redo_top(rtl)
        _hotkey_state["clean_undo_boundary"] = TimelineEditor.timeline_at_clean_undo_boundary(rtl)
    except Exception:
        _hotkey_state["can_undo_resolve"] = False
        _hotkey_state["can_redo_resolve"] = False
        _hotkey_state["clean_undo_boundary"] = False


def _dedupe_overlapping_reference_clips(clips: List[ClipMeta]) -> List[ClipMeta]:
    """
    If multiple tracks overlap for a shared timeline cut (e.g. V1 + linked A1),
    keep only the highest-priority non-overlapping clip (preferring enabled audio tracks).
    """
    ordered = sorted(
        clips,
        key=lambda c: (
            0 if c.enabled else 1,
            0 if c.track_type == "audio" else 1,
            c.track_index,
            c.start_frame,
        ),
    )
    chosen: List[ClipMeta] = []
    for c in ordered:
        overlaps = any(
            max(c.start_frame, ex.start_frame) < min(c.end_frame, ex.end_frame)
            for ex in chosen
        )
        if not overlaps:
            chosen.append(c)
    chosen.sort(key=lambda c: c.start_frame)
    return chosen


def _load_clip_audio(
    rtl: ResolveTimeline,
    clip: ClipMeta,
    all_track_clips: dict,
    fps: float,
    otio_resolver: OTIOAudioResolver,
    progress_cb=None,
) -> Tuple["np.ndarray", float]:
    """
    Loads 16 kHz mono audio for a ClipMeta silently from saved disk files whenever possible:
      1) Direct source file on disk (at 100% speed)
      2) Silent background OTIO resolution into saved .wav/.mp4 files (for Compound/retimed clips)
      3) Last-resort Resolve audio export only if no disk file backs the clip
    Returns `(audio_1x, speed_scale)`.
    """
    import numpy as np

    use_direct_file = (
        bool(clip.file_path)
        and os.path.isfile(clip.file_path)
        and abs(clip.speed_pct - 100.0) < 0.05
    )

    def _apply_positive_clip_gain(audio: np.ndarray, volume_db: float) -> np.ndarray:
        if len(audio) > 0 and volume_db > 0.5:
            peak = float(np.max(np.abs(audio)))
            if peak > 1e-6:
                gain = min(8.0, 10.0 ** (volume_db / 20.0), 0.90 / peak)
                if gain > 1.0:
                    return (audio * gain).astype(np.float32, copy=False)
        return audio

    if use_direct_file:
        clip_fps = clip.clip_fps if clip.clip_fps > 0 else fps
        frame_based_sec = max(0.0, clip.source_start / clip_fps)
        if clip.source_start_sec is not None:
            tc_adj_sec = max(0.0, float(clip.source_start_sec) - float(clip.start_tc_sec))
            clip_start_sec = tc_adj_sec if abs(tc_adj_sec - frame_based_sec) < 0.25 else frame_based_sec
        else:
            clip_start_sec = frame_based_sec

        clip_dur_sec = clip.duration / fps
        try:
            audio = load_audio(
                clip.file_path,
                start_sec=clip_start_sec,
                duration_sec=clip_dur_sec,
            )
            # A direct read can come back shorter than the clip when the source
            # file genuinely ends earlier. Do NOT swap in the OTIO result for
            # that: OTIO pads the missing tail with digital silence, which reads
            # as "all silence" to the engine, drags the speech level down and can
            # trim real speech. A short read is honest — analyse what exists and
            # report the gap instead of inventing zeros.
            have_sec = len(audio) / 16000.0
            if have_sec + 0.5 < clip_dur_sec and progress_cb:
                progress_cb(
                    16.0,
                    f"Внимание: исходный файл короче клипа на "
                    f"{clip_dur_sec - have_sec:.1f} с — хвост без аудио",
                )
            return _apply_positive_clip_gain(audio, clip.audio_volume_db), 1.0
        except ValueError:
            pass

    # Silent background disk extraction via OTIO (zero Deliver page switching / rendering!)
    if progress_cb:
        progress_cb(16.0, "Поиск исходных аудиофайлов на диске...")
    otio_res = otio_resolver.extract_clip_audio(clip)
    if otio_res is not None:
        otio_audio, otio_speed = otio_res
        return _apply_positive_clip_gain(otio_audio, clip.audio_volume_db), otio_speed

    # Last-resort fallback: Resolve WAV render (only for synthetic/generator items with no file)
    wav_path = rtl.render_clip_audio_wav(
        clip=clip,
        all_track_clips=all_track_clips,
        progress_cb=(lambda msg: progress_cb(18.0, msg)) if progress_cb else None,
    )
    tmp_dir = os.path.dirname(wav_path)
    try:
        audio = load_audio(wav_path, start_sec=0.0, duration_sec=clip.duration / fps)
        return (audio if len(audio) > 0 else np.zeros(0, dtype=np.float32)), 1.0
    finally:
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _match_selected_clips(rtl: ResolveTimeline, all_track_clips: dict) -> List[ClipMeta]:
    """Matches DaVinci Resolve's selected items against all_track_clips and expands linked mates."""
    selected_items = rtl.timeline.GetSelectedClips() or []
    if not selected_items:
        return []

    sel_uids = set()
    sel_sigs = []
    for sel in selected_items:
        uid = str(sel.GetUniqueId() or "") if hasattr(sel, "GetUniqueId") else ""
        if uid:
            sel_uids.add(uid)
        else:
            sel_sigs.append((sel.GetName(), int(sel.GetStart()), int(sel.GetEnd())))

    by_uid: Dict[str, ClipMeta] = {}
    matched: List[ClipMeta] = []
    seen = set()

    for clist in all_track_clips.values():
        for c in clist:
            if c.unique_id:
                by_uid[c.unique_id] = c
            is_match = (c.unique_id and c.unique_id in sel_uids) or any(
                (c.item.GetName() == nm and c.start_frame == st and c.end_frame == en)
                for nm, st, en in sel_sigs
            )
            if is_match:
                k = clip_meta_key(c)
                if k not in seen:
                    seen.add(k)
                    matched.append(c)

    for c in list(matched):
        for luid in c.linked_unique_ids:
            mate = by_uid.get(luid)
            if mate is not None:
                k = clip_meta_key(mate)
                if k not in seen:
                    seen.add(k)
                    matched.append(mate)

    return matched


def _group_selected_into_analysis_units(selected_clips: List[ClipMeta]) -> List[Tuple[ClipMeta, List[ClipMeta]]]:
    """
    Groups selected clips into independent analysis units: (audio_reference_clip, target_clips_in_group).
    Linked V+A clips form ONE group using the audio clip as reference; unlinked clips each
    get analyzed on their own audio so every selected clip on every track is properly cut.
    """
    by_uid: Dict[str, ClipMeta] = {c.unique_id: c for c in selected_clips if c.unique_id}
    visited = set()
    units: List[Tuple[ClipMeta, List[ClipMeta]]] = []

    for c in sorted(selected_clips, key=lambda x: (x.start_frame, 0 if x.track_type == "audio" else 1, x.track_index)):
        ck = clip_meta_key(c)
        if ck in visited:
            continue

        group = [c]
        visited.add(ck)
        if c.unique_id:
            queue = list(c.linked_unique_ids)
            while queue:
                luid = queue.pop(0)
                mate = by_uid.get(luid)
                if mate is not None:
                    mk = clip_meta_key(mate)
                    if mk not in visited:
                        visited.add(mk)
                        group.append(mate)
                        queue.extend(mate.linked_unique_ids)

        audio_mates = [g for g in group if g.track_type == "audio"]
        ref = sorted(audio_mates, key=lambda g: g.track_index)[0] if audio_mates else group[0]
        units.append((ref, group))

    return units


def get_selection_scope_label(on_pruned_cb=None) -> str:
    """Returns a concise Russian description of what will be cut right now and prunes stale history."""
    with _resolve_lock:
        try:
            rtl = ResolveTimeline()
            if TimelineEditor.prune_stale_history(rtl) and on_pruned_cb is not None:
                on_pruned_cb()
            _update_hotkey_state_from_rtl(rtl)
            sel = rtl.timeline.GetSelectedClips() or []
            if sel:
                return f"Область: Выделено клипов — {len(sel)}"
            mark_range = rtl.get_mark_in_out_range()
            if mark_range is not None:
                dur_s = (mark_range[1] - mark_range[0]) / max(1.0, rtl.fps)
                return f"Область: Диапазон In–Out ({dur_s:.1f} с)"
            return "Область: Весь таймлайн (клипы не выделены)"
        except Exception:
            return "DaVinci Resolve не подключён"


def _pick_primary_timeline_track(rtl: ResolveTimeline, all_track_clips: dict) -> List[ClipMeta]:
    """Finds the main dialogue track clips when processing the whole timeline."""
    v_count, a_count = rtl.get_track_counts()
    for a_idx in range(1, a_count + 1):
        if not rtl.is_track_enabled("audio", a_idx):
            continue
        ac = all_track_clips.get(("audio", a_idx), [])
        if ac:
            return sorted(ac, key=lambda c: c.start_frame)

    for a_idx in range(1, a_count + 1):
        ac = all_track_clips.get(("audio", a_idx), [])
        if ac:
            return sorted(ac, key=lambda c: c.start_frame)

    for v_idx in range(1, v_count + 1):
        vc = all_track_clips.get(("video", v_idx), [])
        if vc:
            return sorted(vc, key=lambda c: c.start_frame)

    return []


def run_silence_removal_pipeline(
    settings: dict,
    progress_cb=None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """
    Main execution pipeline using Hybrid Silero VAD v5 + Spectral Anti-Beep + Whisper small.
    Reads audio directly from disk files silently in the background (no Deliver render).
    """
    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled("Нарезка остановлена пользователем.")

    with _resolve_lock:
        try:
            _check_cancel()
            if progress_cb:
                progress_cb(5.0, "Подключение к DaVinci Resolve...")

            rtl = ResolveTimeline()
            fps = rtl.fps
            all_track_clips = rtl.get_all_clips()
            otio_resolver = OTIOAudioResolver(rtl)
            _check_cancel()

            vad = VADEngine(whisper_size=str(settings.get("whisper_size", "small")))
            threshold = float(settings.get("threshold", 0.40))
            min_silence_ms = int(settings.get("min_silence_ms", 250))
            pad_before_ms = int(settings.get("pad_before_ms", 70))
            pad_after_ms = int(settings.get("pad_after_ms", 85))
            filter_breaths = bool(settings.get("filter_breaths", True))
            cut_hesitations = bool(settings.get("cut_hesitations", True))
            cut_coughs = bool(settings.get("cut_coughs", True))
            use_whisper = bool(settings.get("use_whisper", True))
            language = str(settings.get("language", "ru"))

            selected_clips = _match_selected_clips(rtl, all_track_clips)

            if selected_clips:
                units = _group_selected_into_analysis_units(selected_clips)
                if progress_cb:
                    progress_cb(12.0, f"Выделено клипов: {len(selected_clips)} ({len(units)} блок.). Чтение с диска...")

                silence_by_clip_key: Dict[str, List[TimeRange]] = {}
                all_silence_ranges: List[TimeRange] = []
                total_units = len(units)

                for idx, (ref_clip, group_clips) in enumerate(units):
                    _check_cancel()
                    base_pct = 15.0 + (idx / max(1, total_units)) * 75.0
                    span_pct = 75.0 / max(1, total_units)

                    def _unit_progress(local_pct: float, msg: str) -> None:
                        if progress_cb:
                            overall = base_pct + (max(0.0, min(100.0, local_pct)) / 100.0) * span_pct
                            prefix = f"[{idx + 1}/{total_units}] " if total_units > 1 else ""
                            progress_cb(overall, f"{prefix}{msg}")

                    audio, speed_scale = _load_clip_audio(
                        rtl, ref_clip, all_track_clips, fps, otio_resolver, progress_cb=progress_cb
                    )
                    _check_cancel()
                    if len(audio) < 512:
                        for gc in group_clips:
                            silence_by_clip_key[clip_meta_key(gc)] = []
                        continue

                    clip_silences = vad.get_silence_timeline_ranges(
                        audio=audio,
                        clip_tl_start=ref_clip.start_frame,
                        clip_duration=ref_clip.duration,
                        fps=fps,
                        threshold=threshold,
                        min_silence_ms=min_silence_ms,
                        pad_before_ms=pad_before_ms,
                        pad_after_ms=pad_after_ms,
                        filter_breaths=filter_breaths,
                        cut_hesitations=cut_hesitations,
                        cut_coughs=cut_coughs,
                        use_whisper=use_whisper,
                        language=language,
                        speed_scale=speed_scale,
                        progress_cb=_unit_progress,
                        cancel_event=cancel_event,
                    )
                    _check_cancel()
                    all_silence_ranges.extend(clip_silences)
                    for gc in group_clips:
                        silence_by_clip_key[clip_meta_key(gc)] = clip_silences

                if not all_silence_ranges:
                    return {"status": "no_silence", "message": "В выделенных клипах тишина и шумы не найдены."}

                editor = TimelineEditor(rtl)
                out = editor.apply_silence_removal(
                    all_track_clips=all_track_clips,
                    silence_ranges=all_silence_ranges,
                    target_clip_metas=selected_clips,
                    silence_ranges_by_clip_key=silence_by_clip_key,
                    apply_fades=False,
                    fade_frames=0,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                )
                _update_hotkey_state_from_rtl(rtl)
                return out

            mark_range = rtl.get_mark_in_out_range()
            reference_clips = _pick_primary_timeline_track(rtl, all_track_clips)
            if not reference_clips:
                raise RuntimeError("На таймлайне не найдено ни одного клипа.")

            target_clips: Optional[List[ClipMeta]] = None
            if mark_range is not None:
                m_in, m_out = mark_range
                reference_clips = [c for c in reference_clips if c.end_frame > m_in and c.start_frame < m_out]
                if not reference_clips:
                    raise RuntimeError("В отмеченном диапазоне In–Out нет клипов для анализа.")
                target_clips = [
                    c
                    for clist in all_track_clips.values()
                    for c in clist
                    if c.end_frame > m_in and c.start_frame < m_out
                ]
                if progress_cb:
                    progress_cb(12.0, f"Анализ диапазона In–Out ({len(reference_clips)} клип(ов))...")
            else:
                if progress_cb:
                    progress_cb(12.0, f"Анализ таймлайна ({len(reference_clips)} клип(ов))...")

            all_silence_ranges: List[TimeRange] = []
            total_clips = len(reference_clips)

            for idx, clip in enumerate(reference_clips):
                _check_cancel()
                base_pct = 15.0 + (idx / max(1, total_clips)) * 75.0
                span_pct = 75.0 / max(1, total_clips)

                def _clip_progress(local_pct: float, msg: str) -> None:
                    if progress_cb:
                        overall = base_pct + (max(0.0, min(100.0, local_pct)) / 100.0) * span_pct
                        prefix = f"[{idx + 1}/{total_clips}] " if total_clips > 1 else ""
                        progress_cb(overall, f"{prefix}{msg}")

                audio, speed_scale = _load_clip_audio(
                    rtl, clip, all_track_clips, fps, otio_resolver, progress_cb=progress_cb
                )
                _check_cancel()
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
                    cut_coughs=cut_coughs,
                    use_whisper=use_whisper,
                    language=language,
                    speed_scale=speed_scale,
                    progress_cb=_clip_progress,
                    cancel_event=cancel_event,
                )
                _check_cancel()

                if mark_range is not None:
                    m_in, m_out = mark_range
                    for sr in silence_ranges:
                        cs = max(m_in, sr.start)
                        ce = min(m_out, sr.end)
                        if ce > cs:
                            all_silence_ranges.append(TimeRange(cs, ce))
                else:
                    all_silence_ranges.extend(silence_ranges)

            if not all_silence_ranges:
                return {"status": "no_silence", "message": "Тишина и лишние звуки не обнаружены (чистая речь)."}

            editor = TimelineEditor(rtl)
            out = editor.apply_silence_removal(
                all_track_clips=all_track_clips,
                silence_ranges=all_silence_ranges,
                target_clip_metas=target_clips,
                apply_fades=False,
                fade_frames=0,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
            _update_hotkey_state_from_rtl(rtl)
            return out
        except OperationCancelled:
            return {
                "status": "cancelled",
                "message": "⏹ Нарезка остановлена (таймлайн не изменён).",
            }


def run_undo_pipeline(progress_cb=None) -> dict:
    """Restores the timeline state prior to the last silence removal."""
    with _resolve_lock:
        rtl = ResolveTimeline()
        editor = TimelineEditor(rtl)
        out = editor.undo_silence_removal(progress_cb=progress_cb)
        if out.get("status") == "success":
            _hotkey_state["undo_cooldown_until"] = time.time() + 1.0
        _update_hotkey_state_from_rtl(rtl)
        return out


def run_redo_pipeline(progress_cb=None) -> dict:
    """Re-applies the last undone silence removal."""
    with _resolve_lock:
        rtl = ResolveTimeline()
        editor = TimelineEditor(rtl)
        out = editor.redo_silence_removal(progress_cb=progress_cb)
        if out.get("status") == "success":
            _hotkey_state["redo_cooldown_until"] = time.time() + 1.0
        _update_hotkey_state_from_rtl(rtl)
        return out


def try_signal_existing_instance() -> bool:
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


def _get_foreground_exe_name(user32, kernel32, pid_cache: Dict[int, str]) -> Tuple[int, str]:
    """Fast lookup of foreground window PID and executable basename (<0.02 ms cached)."""
    import ctypes
    from ctypes import wintypes

    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return 0, ""
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    pid_val = int(pid.value)
    if pid_val == 0:
        return 0, ""
    if pid_val in pid_cache:
        return pid_val, pid_cache[pid_val]

    exe_name = ""
    hproc = kernel32.OpenProcess(0x1000, False, pid_val)  # PROCESS_QUERY_LIMITED_INFORMATION
    if hproc:
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
                exe_name = os.path.basename(buf.value).lower()
        finally:
            kernel32.CloseHandle(hproc)

    if len(pid_cache) > 256:
        pid_cache.clear()
    pid_cache[pid_val] = exe_name
    return pid_val, exe_name


def setup_global_hotkeys(ui: DarkSilenceRemoverUI) -> None:
    """
    Installs a dedicated low-level Windows keyboard hook (WH_KEYBOARD_LL):
      - Alt + S / Alt + Ы: opens/focuses UI window anywhere
      - Alt + Z / Alt + Я: force undo of the last cut, unconditionally. Works even if
        the timeline was edited after the cut, where Ctrl+Z has to stay passive.
      - Ctrl + Z (inside DaVinci Resolve): intercepts cleanly when timeline sits on our cut state;
        also guards the restored pre-cut boundary against accidental Resolve micro-step undos
      - Ctrl + Shift + Z (inside DaVinci Resolve): intercepts cleanly when matching our undone state
        and restores the cut back in 1 step!
      - Automatically passes through to Resolve once manual edits happen on the timeline.
    """
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    own_pid = os.getpid()
    pid_cache: Dict[int, str] = {}

    def _sync_state_once():
        if ui.is_running:
            return
        if not TimelineEditor.can_undo() and not TimelineEditor.can_redo():
            _update_hotkey_state_from_rtl(None)
            return
        if not _resolve_lock.acquire(blocking=False):
            return
        try:
            rtl = ResolveTimeline()
            if TimelineEditor.prune_stale_history(rtl) and ui.root:
                ui.root.after(0, ui._refresh_history_buttons)
            _update_hotkey_state_from_rtl(rtl)
        except Exception:
            _update_hotkey_state_from_rtl(None)
        finally:
            _resolve_lock.release()

    ui.set_history_sync_callback(lambda: threading.Thread(target=_sync_state_once, daemon=True).start())

    def _watcher_loop():
        while True:
            try:
                if not ui.is_running and (TimelineEditor.can_undo() or TimelineEditor.can_redo()):
                    _, exe = _get_foreground_exe_name(user32, kernel32, pid_cache)
                    if exe == "resolve.exe":
                        _sync_state_once()
                    time.sleep(0.25)
                else:
                    time.sleep(1.0)
            except Exception:
                time.sleep(1.0)

    threading.Thread(target=_watcher_loop, daemon=True).start()

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, ctypes.c_size_t, ctypes.c_ssize_t)
    user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, ctypes.c_void_p, wintypes.DWORD]
    user32.SetWindowsHookExW.restype = ctypes.c_void_p
    user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_ssize_t]
    user32.CallNextHookEx.restype = ctypes.c_ssize_t

    WH_KEYBOARD_LL = 13
    WM_KEYDOWN = 0x0100
    WM_SYSKEYDOWN = 0x0104
    LLKHF_INJECTED = 0x10

    last_alt_s = 0.0
    last_force_undo = 0.0
    last_undo = 0.0
    last_redo = 0.0
    hook_id_holder = [None]

    def _ll_proc(nCode: int, wParam: int, lParam: int) -> int:
        nonlocal last_alt_s, last_undo, last_redo, last_force_undo
        try:
            if nCode >= 0 and wParam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                if not (kb.flags & LLKHF_INJECTED):
                    vk = kb.vkCode
                    sc = kb.scanCode
                    ctrl = bool(user32.GetAsyncKeyState(0x11) & 0x8000)
                    alt = bool(user32.GetAsyncKeyState(0x12) & 0x8000)
                    shift = bool(user32.GetAsyncKeyState(0x10) & 0x8000)

                    # Alt + S / Alt + Ы -> Focus window anywhere
                    if alt and not ctrl and (vk == 0x53 or sc == 31):
                        now = time.time()
                        if now - last_alt_s > 0.4:
                            last_alt_s = now
                            ui.on_hotkey_pressed()

                    # Alt + Z / Alt + Я -> Force undo of the last cut, everywhere.
                    # Unlike Ctrl+Z this does NOT require the timeline to still match
                    # our snapshot, so a stray click or a leaked Resolve micro-undo
                    # cannot lock the user out of their own undo.
                    elif alt and not ctrl and (vk == 0x5A or sc == 44):
                        now = time.time()
                        if now - last_force_undo > 0.8:
                            last_force_undo = now
                            if ui.is_running:
                                if ui.is_visible:
                                    ui.set_status("Дождись окончания текущей операции")
                            elif not TimelineEditor.can_undo():
                                if ui.is_visible:
                                    ui.set_status("Нечего отменять: нарезок в истории нет")
                            else:
                                ui.root.after(0, ui._on_undo_clicked)
                        return 1

                    # Unified Ctrl+Z / Ctrl+Shift+Z inside Resolve (Ctrl+Y left for Resolve's own Select Forward)
                    elif ctrl and not alt and (vk == 0x5A or sc == 44):
                        pid_val, exe = _get_foreground_exe_name(user32, kernel32, pid_cache)
                        if pid_val != own_pid and exe == "resolve.exe":
                            is_redo = shift
                            is_undo = not shift
                            now = time.time()

                            # Never let Ctrl+Z/Ctrl+Shift+Z leak into Resolve while our API batch is mutating it
                            if ui.is_running:
                                return 1

                            if is_undo:
                                if _hotkey_state["can_undo_resolve"]:
                                    if now - last_undo > 0.6:
                                        last_undo = now
                                        _hotkey_state["can_undo_resolve"] = False
                                        _hotkey_state["clean_undo_boundary"] = True
                                        _hotkey_state["undo_cooldown_until"] = now + 1.2
                                        ui.root.after(0, ui._on_undo_clicked)
                                    return 1
                                if _hotkey_state["clean_undo_boundary"] or now < float(_hotkey_state.get("undo_cooldown_until", 0.0)):
                                    if ui.is_visible:
                                        ui.set_status("Уже в исходном виде (Ctrl+Shift+Z — вернуть нарезку)")
                                    return 1
                                # The timeline drifted from our snapshot (a stray click, a
                                # Resolve step undo). Blind interception would be unsafe, but
                                # the user pressed Ctrl+Z on purpose: say so instead of
                                # silently letting Resolve eat it.
                                if TimelineEditor.can_undo() and ui.is_visible:
                                    ui.set_status(
                                        "Таймлайн изменён после нарезки — нажми Alt+Z, чтобы отменить нарезку принудительно"
                                    )

                            if is_redo:
                                if _hotkey_state["can_redo_resolve"]:
                                    if now - last_redo > 0.6:
                                        last_redo = now
                                        _hotkey_state["can_redo_resolve"] = False
                                        _hotkey_state["clean_undo_boundary"] = False
                                        _hotkey_state["redo_cooldown_until"] = now + 1.2
                                        ui.root.after(0, ui._on_redo_clicked)
                                    return 1
                                if _hotkey_state["can_undo_resolve"] or now < float(_hotkey_state.get("redo_cooldown_until", 0.0)):
                                    return 1
        except Exception:
            pass
        return user32.CallNextHookEx(hook_id_holder[0], nCode, wParam, lParam)

    hook_cb = HOOKPROC(_ll_proc)

    def _hook_thread():
        # Keep callback reference alive on this thread while pumping Windows messages
        h_mod = kernel32.GetModuleHandleW(None)
        hook_id = user32.SetWindowsHookExW(WH_KEYBOARD_LL, hook_cb, h_mod, 0)
        if not hook_id:
            hook_id = user32.SetWindowsHookExW(WH_KEYBOARD_LL, hook_cb, None, 0)
        hook_id_holder[0] = hook_id
        if not hook_id:
            debug_log("WH_KEYBOARD_LL installation failed.")
            return
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    threading.Thread(target=_hook_thread, daemon=True).start()


def debug_log(msg: str):
    log_path = os.path.join(PROJECT_DIR, "debug.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def main():
    debug_log("Starting main()...")
    if try_signal_existing_instance():
        debug_log("Existing instance detected via IPC. Exiting.")
        sys.exit(0)

    TimelineEditor.load_history()
    debug_log(f"History loaded: undo={TimelineEditor.undo_count()}, redo={TimelineEditor.redo_count()}")

    debug_log("Primary instance confirmed. Initializing UI...")
    ui = DarkSilenceRemoverUI(
        on_process_callback=run_silence_removal_pipeline,
        on_undo_callback=run_undo_pipeline,
        on_redo_callback=run_redo_pipeline,
        on_scope_check_callback=lambda: get_selection_scope_label(
            on_pruned_cb=lambda: ui.root and ui.root.after(0, ui._refresh_history_buttons)
        ),
        get_history_counts_callback=lambda: (TimelineEditor.undo_count(), TimelineEditor.redo_count()),
    )
    ui.build()
    debug_log("UI built.")

    VADEngine.preload_models()
    debug_log("Background AI preload triggered.")

    try:
        start_ipc_server(ui)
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
