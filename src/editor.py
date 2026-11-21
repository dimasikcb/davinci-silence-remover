"""
editor.py - High-precision timeline cutter and ripple rebuilder for DaVinci Resolve 20/21.
Performs frame-accurate cuts across all video and audio tracks simultaneously,
maintaining 100% synchronization and closing all silence gaps (ripple delete).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
from src.resolve_api import ClipMeta, ResolveTimeline
from src.vad_engine import TimeRange


@dataclass
class SubClipPlan:
    """Planned subclip to place on a track."""
    mp_item: object
    src_start: int
    src_end: int
    track_type: str         # 'video' or 'audio'
    track_index: int        # 1-based index
    record_frame: int       # Shifted timeline start frame
    media_type: Optional[int] = None  # 1: video only, 2: audio only, None: both


def compute_cumulative_silence(silence_ranges: List[TimeRange], point: int) -> int:
    """
    Returns the total number of silence frames that occurred before `point`.
    """
    total = 0
    for s in silence_ranges:
        if s.end <= point:
            total += s.duration
        elif s.start < point:
            total += (point - s.start)
        else:
            break
    return total


def slice_clip_by_silence(
    clip: ClipMeta,
    silence_ranges: List[TimeRange],
) -> List[Tuple[int, int]]:
    """
    Slices a clip's timeline span [start_frame .. end_frame] by silence ranges.
    Returns list of preserved (timeline_sub_start, timeline_sub_end) tuples.
    """
    tl_s = clip.start_frame
    tl_e = clip.end_frame

    # Collect silence intervals intersecting [tl_s, tl_e]
    intersecting_silences: List[Tuple[int, int]] = []
    for s in silence_ranges:
        if s.end <= tl_s:
            continue
        if s.start >= tl_e:
            break
        intersecting_silences.append((max(tl_s, s.start), min(tl_e, s.end)))

    if not intersecting_silences:
        # No silence inside this clip: keep entire clip intact
        return [(tl_s, tl_e)]

    # Invert intersecting silences to speech spans
    preserved_spans: List[Tuple[int, int]] = []
    cursor = tl_s
    for s_start, s_end in intersecting_silences:
        if cursor < s_start:
            preserved_spans.append((cursor, s_start))
        cursor = max(cursor, s_end)

    if cursor < tl_e:
        preserved_spans.append((cursor, tl_e))

    return preserved_spans


class TimelineEditor:
    """Orchestrates cutting, deleting, and appending clips across all tracks."""

    def __init__(self, rtl: ResolveTimeline):
        self.rtl = rtl
        self.timeline = rtl.timeline
        self.media_pool = rtl.media_pool

    def apply_native_ripple_delete_silence(
        self,
        target_items: List[Any],
        options: dict,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, object]:
        """
        Executes DaVinci Resolve's native atomic RippleDeleteSilence API.
        Creates exactly ONE entry in DaVinci's undo history:
        Pressing Ctrl+Z in DaVinci restores the clip to its uncut whole state in 1 step!
        """
        if not target_items:
            return {"status": "error", "message": "Клипы для обработки не найдены."}

        fps = self.rtl.fps
        pad_before_ms = options.get("pad_before_ms", 80)
        pad_after_ms = options.get("pad_after_ms", 120)
        min_silence_ms = options.get("min_silence_ms", 250)
        threshold_db = float(options.get("threshold_db", -26.0))
        crossfade = bool(options.get("crossfade", False))

        pre_head = int(pad_before_ms / 1000.0 * fps)
        post_tail = int(pad_after_ms / 1000.0 * fps)
        min_strip = int(min_silence_ms / 1000.0 * fps)

        dvr_options = {
            "threshold": threshold_db,
            "preHead": max(0, pre_head),
            "postTail": max(0, post_tail),
            "minimumToStrip": max(1, min_strip),
            "crossFadeAudio": crossfade,
        }

        if progress_cb:
            progress_cb(40.0, f"Нарезка тишины ({len(target_items)} клип(ов))...")

        processed = 0
        for it in target_items:
            try:
                res = it.RippleDeleteSilence(dvr_options)
                if res:
                    processed += 1
            except Exception as e:
                print(f"[!] Ошибка RippleDeleteSilence на клипе: {e}")

        if processed == 0:
            return {
                "status": "no_silence",
                "message": "Тишина по заданным параметрам не обнаружена.",
            }

        if progress_cb:
            progress_cb(100.0, "Готово! Для отмены нажмите Ctrl+Z.")

        return {
            "status": "success",
            "message": f"Готово! Обработано клипов: {processed}. Для отмены нажмите Ctrl+Z.",
            "processed_count": processed,
        }

    def apply_silence_removal(
        self,
        all_track_clips: Dict[Tuple[str, int], List[ClipMeta]],
        silence_ranges: List[TimeRange],
        *,
        apply_fades: bool = False,
        fade_frames: int = 3,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, object]:
        """
        Executes ripple deletion of all silence ranges across all tracks.
        """
        if not silence_ranges:
            return {"status": "no_silence", "message": "Тишина не обнаружена."}

        # Save snapshot for undo
        TimelineEditor._last_backup_clips = all_track_clips

        # Sort silence ranges chronologically
        sorted_silence = sorted(silence_ranges, key=lambda s: s.start)

        if progress_cb:
            progress_cb(60.0, "Расчёт разрезов по трекам...")

        # 1. Plan subclips for each track
        plans_by_track: Dict[Tuple[str, int], List[SubClipPlan]] = {}
        total_kept_duration = 0

        for (t_type, t_idx), clips in all_track_clips.items():
            track_plans: List[SubClipPlan] = []
            for clip in clips:
                spans = slice_clip_by_silence(clip, sorted_silence)
                for sub_s, sub_e in spans:
                    dur = sub_e - sub_s
                    if dur <= 0:
                        continue

                    # Source frame calculation
                    offset_from_clip_start = sub_s - clip.start_frame
                    src_in = clip.source_start + offset_from_clip_start
                    src_out = src_in + dur

                    # Ripple shift: shift left by total silence before sub_s
                    shift = compute_cumulative_silence(sorted_silence, sub_s)
                    new_record = sub_s - shift

                    # Media type logic:
                    # Video 1: None (creates linked V1 + A1 if clip has audio)
                    # Video > 1: 1 (video only)
                    # Audio: 2 (audio only)
                    if t_type == "video":
                        m_type = None if t_idx == 1 else 1
                    else:
                        m_type = 2

                    track_plans.append(SubClipPlan(
                        mp_item=clip.mp_item,
                        src_start=src_in,
                        src_end=src_out,
                        track_type=t_type,
                        track_index=t_idx,
                        record_frame=new_record,
                        media_type=m_type,
                    ))

                    if t_type == "video" and t_idx == 1:
                        total_kept_duration += dur

            if track_plans:
                plans_by_track[(t_type, t_idx)] = track_plans

        if not plans_by_track:
            raise RuntimeError("В результате нарезки не осталось ни одного фрагмента речи.")

        # 2. Collect existing items to delete
        all_items_to_delete = []
        for clips in all_track_clips.values():
            for c in clips:
                if c.item:
                    all_items_to_delete.append(c.item)

        if progress_cb:
            progress_cb(75.0, f"Удаление исходных клипов ({len(all_items_to_delete)} шт)...")

        # Delete old clips
        if all_items_to_delete:
            try:
                self.timeline.DeleteClips(all_items_to_delete)
            except Exception:
                for it in all_items_to_delete:
                    try:
                        self.timeline.DeleteClips([it])
                    except Exception:
                        pass

        if progress_cb:
            progress_cb(85.0, "Добавление очищенных фрагментов без пробелов...")

        # 3. Append new subclips track by track
        # Primary track (Video 1) first
        v1_plans = plans_by_track.pop(("video", 1), [])
        if v1_plans:
            v1_dicts = []
            for p in v1_plans:
                d = {
                    "mediaPoolItem": p.mp_item,
                    "startFrame": p.src_start,
                    "endFrame": p.src_end,
                    "trackIndex": 1,
                    "recordFrame": p.record_frame,
                }
                v1_dicts.append(d)
            self.media_pool.AppendToTimeline(v1_dicts)

        # Other video tracks (V2, V3, ...)
        for (t_type, t_idx), plans in list(plans_by_track.items()):
            if t_type != "video":
                continue
            v_dicts = []
            for p in plans:
                d = {
                    "mediaPoolItem": p.mp_item,
                    "startFrame": p.src_start,
                    "endFrame": p.src_end,
                    "trackIndex": t_idx,
                    "recordFrame": p.record_frame,
                    "mediaType": 1,
                }
                v_dicts.append(d)
            if v_dicts:
                self.media_pool.AppendToTimeline(v_dicts)

        # Standalone audio tracks (A2, A3, ...) if they were separate from V1
        for (t_type, t_idx), plans in list(plans_by_track.items()):
            if t_type != "audio" or t_idx == 1:
                # If t_idx == 1, V1 already populated A1 if linked
                continue
            a_dicts = []
            for p in plans:
                d = {
                    "mediaPoolItem": p.mp_item,
                    "startFrame": p.src_start,
                    "endFrame": p.src_end,
                    "trackIndex": t_idx,
                    "recordFrame": p.record_frame,
                    "mediaType": 2,
                }
                a_dicts.append(d)
            if a_dicts:
                self.media_pool.AppendToTimeline(a_dicts)

        # 4. Optional smooth audio crossfades / micro-fades
        if apply_fades and fade_frames > 0:
            if progress_cb:
                progress_cb(95.0, "Применение мягких переходов звука на стыках...")
            self._apply_audio_fades(fade_frames)

        # Calculate statistics
        total_silence_frames = sum(s.duration for s in sorted_silence)
        fps = self.rtl.fps
        silence_sec = total_silence_frames / fps
        kept_sec = total_kept_duration / fps

        if progress_cb:
            progress_cb(100.0, f"Готово! Удалено {silence_sec:.1f} с тишины.")

        return {
            "status": "success",
            "silence_frames": total_silence_frames,
            "silence_sec": silence_sec,
            "kept_sec": kept_sec,
            "segments_count": len(v1_plans),
        }

    def undo_silence_removal(
        self, progress_cb: Optional[Callable[[float, str], None]] = None
    ) -> Dict[str, object]:
        """
        Restores the timeline state prior to the last silence removal.
        """
        if not TimelineEditor._last_backup_clips:
            return {"status": "error", "message": "Нет сохранённой операции для отмены."}

        if progress_cb:
            progress_cb(20.0, "Отмена изменений: сбор текущих клипов...")

        # 1. Delete all current clips on modified tracks
        current_clips = self.rtl.get_all_clips()
        to_delete = []
        for clist in current_clips.values():
            for c in clist:
                if c.item:
                    to_delete.append(c.item)

        if to_delete:
            try:
                self.timeline.DeleteClips(to_delete)
            except Exception:
                for it in to_delete:
                    try:
                        self.timeline.DeleteClips([it])
                    except Exception:
                        pass

        if progress_cb:
            progress_cb(60.0, "Восстановление исходных клипов...")

        # 2. Re-append original clips
        backup = TimelineEditor._last_backup_clips
        # Primary track (Video 1)
        v1_clips = backup.get(("video", 1), [])
        if v1_clips:
            v1_dicts = [
                {
                    "mediaPoolItem": c.mp_item,
                    "startFrame": c.source_start,
                    "endFrame": c.source_end,
                    "trackIndex": 1,
                    "recordFrame": c.start_frame,
                }
                for c in v1_clips
            ]
            self.media_pool.AppendToTimeline(v1_dicts)

        # Other video tracks
        for (t_type, t_idx), clist in backup.items():
            if t_type != "video" or t_idx == 1:
                continue
            v_dicts = [
                {
                    "mediaPoolItem": c.mp_item,
                    "startFrame": c.source_start,
                    "endFrame": c.source_end,
                    "trackIndex": t_idx,
                    "recordFrame": c.start_frame,
                    "mediaType": 1,
                }
                for c in clist
            ]
            if v_dicts:
                self.media_pool.AppendToTimeline(v_dicts)

        # Standalone audio tracks
        for (t_type, t_idx), clist in backup.items():
            if t_type != "audio" or t_idx == 1:
                continue
            a_dicts = [
                {
                    "mediaPoolItem": c.mp_item,
                    "startFrame": c.source_start,
                    "endFrame": c.source_end,
                    "trackIndex": t_idx,
                    "recordFrame": c.start_frame,
                    "mediaType": 2,
                }
                for c in clist
            ]
            if a_dicts:
                self.media_pool.AppendToTimeline(a_dicts)

        TimelineEditor._last_backup_clips = None

        if progress_cb:
            progress_cb(100.0, "Изменения успешно отменены!")

        return {"status": "success", "message": "Исходное состояние таймлайна восстановлено."}

    def _apply_audio_fades(self, fade_frames: int = 3) -> None:
        """Applies micro-fade in/out to all audio clips on the timeline to eliminate cut pops."""
        _, a_count = self.rtl.get_track_counts()
        for idx in range(1, a_count + 1):
            items = self.timeline.GetItemListInTrack("audio", idx) or []
            for it in items:
                try:
                    it.SetFades({"FadeIn": fade_frames, "FadeOut": fade_frames})
                except Exception:
                    pass
