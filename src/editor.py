"""
editor.py - High-precision timeline cutter and ripple rebuilder for DaVinci Resolve 20/21.
Performs frame-accurate cuts across selected or active tracks while preserving track sync,
linked clip pairing, clip speed/pitch settings, and persistent multi-step Undo/Redo.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from src.resolve_api import ClipMeta, ResolveTimeline
from src.vad_engine import TimeRange, OperationCancelled

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HISTORY_PATH = os.path.join(_PROJECT_DIR, "history.json")
MAX_HISTORY_ENTRIES = 15


@dataclass
class SubClipPlan:
    """Planned subclip to place on a track."""
    mp_item: object
    src_start: int
    src_end: int
    track_type: str         # 'video' or 'audio'
    track_index: int        # 1-based index
    record_frame: int       # Target timeline start frame
    media_type: int         # 1: video only, 2: audio only
    timeline_dur: int       # Expected duration on timeline in frames
    orig_clip: Optional[ClipMeta] = None


@dataclass
class SavedClipState:
    """Serializable representation of a timeline item for Undo/Redo across restarts."""
    mp_media_id: str
    mp_name: str
    track_type: str
    track_index: int
    start_frame: int
    duration: int
    source_start: int
    speed_pct: float
    pitch_correction: bool
    enabled: bool
    unique_id: str
    linked_unique_ids: Tuple[str, ...]
    audio_volume_db: float = 0.0
    source_end: int = 0
    mp_item: Any = None  # Live reference (optional, resolved via mp_media_id after restart)

    @classmethod
    def from_clip_meta(cls, c: ClipMeta) -> "SavedClipState":
        mp_id = ""
        mp_name = ""
        if c.mp_item is not None:
            try:
                if hasattr(c.mp_item, "GetMediaId"):
                    mp_id = str(c.mp_item.GetMediaId() or "")
                if hasattr(c.mp_item, "GetName"):
                    mp_name = str(c.mp_item.GetName() or "")
            except Exception:
                pass
        return cls(
            mp_media_id=mp_id,
            mp_name=mp_name,
            track_type=c.track_type,
            track_index=c.track_index,
            start_frame=c.start_frame,
            duration=c.duration,
            source_start=c.source_start,
            speed_pct=c.speed_pct,
            pitch_correction=c.pitch_correction,
            enabled=c.enabled,
            unique_id=c.unique_id,
            linked_unique_ids=tuple(c.linked_unique_ids),
            audio_volume_db=float(getattr(c, "audio_volume_db", 0.0)),
            source_end=int(getattr(c, "source_end", 0)),
            mp_item=c.mp_item,
        )

    def to_dict(self) -> dict:
        return {
            "mp_media_id": self.mp_media_id,
            "mp_name": self.mp_name,
            "track_type": self.track_type,
            "track_index": self.track_index,
            "start_frame": self.start_frame,
            "duration": self.duration,
            "source_start": self.source_start,
            "speed_pct": self.speed_pct,
            "pitch_correction": self.pitch_correction,
            "enabled": self.enabled,
            "unique_id": self.unique_id,
            "linked_unique_ids": list(self.linked_unique_ids),
            "audio_volume_db": float(self.audio_volume_db),
            "source_end": int(self.source_end),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SavedClipState":
        return cls(
            mp_media_id=str(d.get("mp_media_id", "")),
            mp_name=str(d.get("mp_name", "")),
            track_type=str(d["track_type"]),
            track_index=int(d["track_index"]),
            start_frame=int(d["start_frame"]),
            duration=int(d["duration"]),
            source_start=int(d["source_start"]),
            speed_pct=float(d.get("speed_pct", 100.0)),
            pitch_correction=bool(d.get("pitch_correction", True)),
            enabled=bool(d.get("enabled", True)),
            unique_id=str(d.get("unique_id", "")),
            linked_unique_ids=tuple(d.get("linked_unique_ids", ())),
            audio_volume_db=float(d.get("audio_volume_db", 0.0)),
            source_end=int(d.get("source_end", 0)),
            mp_item=None,
        )


def _timeline_fingerprint(all_clips: Dict[Tuple[str, int], List[ClipMeta]]) -> List[Tuple[str, int, str, int, int, int]]:
    """Canonical whole-timeline snapshot to detect any manual edit made anywhere on the timeline."""
    fp: List[Tuple[str, int, str, int, int, int]] = []
    for (tt, ti), clist in all_clips.items():
        for c in clist:
            ident = c.unique_id or c.file_path or f"{tt}:{ti}"
            fp.append((str(tt), int(ti), str(ident), int(c.start_frame), int(c.duration), int(c.source_start)))
    fp.sort()
    return fp


@dataclass
class HistoryEntry:
    """One complete reversible timeline edit for Undo / Redo."""
    timeline_id: str
    is_partial: bool
    before_clips: Dict[Tuple[str, int], List[SavedClipState]]
    after_clips: Dict[Tuple[str, int], List[SavedClipState]]
    untouched_before: Dict[str, int]
    untouched_after: Dict[str, int]
    summary: str = ""
    full_before: List[Tuple[str, int, str, int, int, int]] = field(default_factory=list)
    full_after: List[Tuple[str, int, str, int, int, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "timeline_id": self.timeline_id,
            "is_partial": self.is_partial,
            "before_clips": {
                f"{tt}:{ti}": [c.to_dict() for c in cl]
                for (tt, ti), cl in self.before_clips.items()
            },
            "after_clips": {
                f"{tt}:{ti}": [c.to_dict() for c in cl]
                for (tt, ti), cl in self.after_clips.items()
            },
            "untouched_before": self.untouched_before,
            "untouched_after": self.untouched_after,
            "summary": self.summary,
            "full_before": [list(row) for row in self.full_before],
            "full_after": [list(row) for row in self.full_after],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HistoryEntry":
        def _parse_tracks(raw: dict) -> Dict[Tuple[str, int], List[SavedClipState]]:
            out: Dict[Tuple[str, int], List[SavedClipState]] = {}
            for k, v in (raw or {}).items():
                tt, ti = k.split(":", 1)
                out[(tt, int(ti))] = [SavedClipState.from_dict(x) for x in v]
            return out

        def _parse_fp(raw: Any) -> List[Tuple[str, int, str, int, int, int]]:
            out: List[Tuple[str, int, str, int, int, int]] = []
            for row in (raw or []):
                if isinstance(row, (list, tuple)) and len(row) >= 6:
                    out.append((str(row[0]), int(row[1]), str(row[2]), int(row[3]), int(row[4]), int(row[5])))
            out.sort()
            return out

        return cls(
            timeline_id=str(d.get("timeline_id", "")),
            is_partial=bool(d.get("is_partial", False)),
            before_clips=_parse_tracks(d.get("before_clips", {})),
            after_clips=_parse_tracks(d.get("after_clips", {})),
            untouched_before={str(k): int(v) for k, v in (d.get("untouched_before") or {}).items()},
            untouched_after={str(k): int(v) for k, v in (d.get("untouched_after") or {}).items()},
            summary=str(d.get("summary", "")),
            full_before=_parse_fp(d.get("full_before")),
            full_after=_parse_fp(d.get("full_after")),
        )


def clip_meta_key(c: ClipMeta) -> str:
    """Stable identifier for a ClipMeta within a timeline snapshot."""
    return c.unique_id or f"{c.track_type}:{c.track_index}:{c.start_frame}:{c.end_frame}"


def compute_cumulative_silence(silence_ranges: List[TimeRange], point: int) -> int:
    """Returns the total number of silence frames that occurred before `point`."""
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

    intersecting_silences: List[Tuple[int, int]] = []
    for s in silence_ranges:
        if s.end <= tl_s:
            continue
        if s.start >= tl_e:
            break
        intersecting_silences.append((max(tl_s, s.start), min(tl_e, s.end)))

    if not intersecting_silences:
        return [(tl_s, tl_e)]

    preserved_spans: List[Tuple[int, int]] = []
    cursor = tl_s
    for s_start, s_end in intersecting_silences:
        if cursor < s_start:
            preserved_spans.append((cursor, s_start))
        cursor = max(cursor, s_end)

    if cursor < tl_e:
        preserved_spans.append((cursor, tl_e))

    return preserved_spans


def _merge_overlapping_ranges(ranges: List[TimeRange]) -> List[TimeRange]:
    if not ranges:
        return []
    ordered = sorted(ranges, key=lambda r: r.start)
    merged = [TimeRange(ordered[0].start, ordered[0].end)]
    for r in ordered[1:]:
        last = merged[-1]
        if r.start <= last.end:
            last.end = max(last.end, r.end)
        else:
            merged.append(TimeRange(r.start, r.end))
    return merged


def _build_media_pool_lookup(media_pool: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    by_id: Dict[str, Any] = {}
    by_name: Dict[str, Any] = {}
    if not media_pool or not hasattr(media_pool, "GetRootFolder"):
        return by_id, by_name

    def _walk(folder: Any) -> None:
        for c in (folder.GetClipList() or []):
            try:
                if hasattr(c, "GetMediaId"):
                    mid = str(c.GetMediaId() or "")
                    if mid:
                        by_id[mid] = c
                if hasattr(c, "GetName"):
                    nm = str(c.GetName() or "")
                    if nm:
                        by_name[nm] = c
            except Exception:
                pass
        for sub in (folder.GetSubFolderList() or []):
            _walk(sub)

    try:
        root = media_pool.GetRootFolder()
        if root:
            _walk(root)
    except Exception:
        pass
    return by_id, by_name


class TimelineEditor:
    """Orchestrates cutting, deleting, and appending clips across Resolve tracks with Undo/Redo."""

    _undo_stack: List[HistoryEntry] = []
    _redo_stack: List[HistoryEntry] = []
    _history_path: str = DEFAULT_HISTORY_PATH

    def __init__(self, rtl: ResolveTimeline):
        self.rtl = rtl
        self.timeline = rtl.timeline
        self.media_pool = rtl.media_pool

    @classmethod
    def can_undo(cls) -> bool:
        return len(cls._undo_stack) > 0

    @classmethod
    def can_redo(cls) -> bool:
        return len(cls._redo_stack) > 0

    @classmethod
    def undo_count(cls) -> int:
        return len(cls._undo_stack)

    @classmethod
    def redo_count(cls) -> int:
        return len(cls._redo_stack)

    @classmethod
    def load_history(cls, history_path: Optional[str] = None) -> None:
        path = history_path or cls._history_path
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cls._undo_stack = [HistoryEntry.from_dict(x) for x in data.get("undo", [])][-MAX_HISTORY_ENTRIES:]
            cls._redo_stack = [HistoryEntry.from_dict(x) for x in data.get("redo", [])][-MAX_HISTORY_ENTRIES:]
        except Exception:
            pass

    @classmethod
    def save_history(cls, history_path: Optional[str] = None) -> None:
        path = history_path or cls._history_path
        try:
            payload = {
                "undo": [e.to_dict() for e in cls._undo_stack[-MAX_HISTORY_ENTRIES:]],
                "redo": [e.to_dict() for e in cls._redo_stack[-MAX_HISTORY_ENTRIES:]],
            }
            # Never let an empty in-memory stack wipe a non-empty file. The app
            # keeps history in RAM and rewrites the whole file, so a process that
            # started when the file was already empty (or whose load failed)
            # would otherwise silently destroy a usable undo/redo entry — that is
            # exactly how an undo becomes unrecoverable.
            if not payload["undo"] and not payload["redo"] and os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                    if existing.get("undo") or existing.get("redo"):
                        return
                except Exception:
                    pass
            tmp_path = path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, path)
        except Exception:
            pass

    @classmethod
    def reload_if_empty(cls, history_path: Optional[str] = None) -> bool:
        """Re-reads history from disk when memory is empty. Returns True if it recovered anything.

        A long-running UI and a freshly started helper can hold different stacks.
        Before saying "nothing to undo", make sure the file really has nothing.
        """
        if cls._undo_stack or cls._redo_stack:
            return False
        cls.load_history(history_path)
        return bool(cls._undo_stack or cls._redo_stack)

    @classmethod
    def _timeline_matches_state(
        cls,
        rtl: ResolveTimeline,
        expected_entry_tl_id: str,
        expected_tracks: Dict[Tuple[str, int], List[SavedClipState]],
        expected_full_fp: Optional[List[Tuple[str, int, str, int, int, int]]] = None,
    ) -> bool:
        """
        Checks if the currently open Resolve timeline still matches our exact post-op state
        so global Ctrl+Z / Ctrl+Shift+Z only intercepts when no manual Resolve edit occurred afterwards.
        """
        try:
            cur_tl_id = str(rtl.timeline.GetUniqueId() or "") if hasattr(rtl.timeline, "GetUniqueId") else ""
            if expected_entry_tl_id and cur_tl_id and expected_entry_tl_id != cur_tl_id:
                return False

            current_all = rtl.get_all_clips()
            if expected_full_fp:
                return _timeline_fingerprint(current_all) == expected_full_fp

            current_by_uid: Dict[str, ClipMeta] = {}
            for cl in current_all.values():
                for c in cl:
                    if c.unique_id:
                        current_by_uid[c.unique_id] = c

            for (tt, ti), expected_list in expected_tracks.items():
                actual_list = current_all.get((tt, ti), [])
                actual_sigs = {
                    (c.unique_id, c.start_frame, c.duration) if c.unique_id else ("", c.start_frame, c.duration)
                    for c in actual_list
                }
                for exp in expected_list:
                    if exp.unique_id:
                        live = current_by_uid.get(exp.unique_id)
                        if live is None or live.start_frame != exp.start_frame or live.duration != exp.duration:
                            return False
                    else:
                        if ("", exp.start_frame, exp.duration) not in actual_sigs:
                            return False
            return True
        except Exception:
            return False

    @classmethod
    def timeline_matches_undo_top(cls, rtl: ResolveTimeline) -> bool:
        if not cls._undo_stack:
            return False
        top = cls._undo_stack[-1]
        return cls._timeline_matches_state(rtl, top.timeline_id, top.after_clips, top.full_after)

    @classmethod
    def timeline_matches_redo_top(cls, rtl: ResolveTimeline) -> bool:
        if not cls._redo_stack:
            return False
        top = cls._redo_stack[-1]
        return cls._timeline_matches_state(rtl, top.timeline_id, top.before_clips, top.full_before)

    @classmethod
    def timeline_at_clean_undo_boundary(cls, rtl: ResolveTimeline) -> bool:
        """True when all Undo steps matched/exhausted and timeline sits unedited at top Redo's before state."""
        return (not cls.timeline_matches_undo_top(rtl)) and cls.timeline_matches_redo_top(rtl)

    @classmethod
    def prune_stale_history(cls, rtl: ResolveTimeline) -> bool:
        """
        Removes history entries that no longer belong to the active timeline or whose clips are all gone.
        Preserves multi-pass chains (e.g. Cut 1 -> Cut 2 on the same clips). Returns True if anything was pruned.
        """
        if not cls._undo_stack and not cls._redo_stack:
            return False
        try:
            cur_tl_id = str(rtl.timeline.GetUniqueId() or "") if hasattr(rtl.timeline, "GetUniqueId") else ""
            if not cur_tl_id:
                return False
            current_all = rtl.get_all_clips()
        except Exception:
            return False

        live_uids = {c.unique_id for cl in current_all.values() for c in cl if c.unique_id}

        # Unique IDs are NOT stable: Resolve assigns fresh ones to clips it
        # re-creates during an undo/redo. Pruning on them alone therefore
        # declared a perfectly restorable entry dead and wiped it — which is
        # exactly how "undo" became unavailable. Match on what actually
        # survives re-creation: which media sits where, and for how long.
        def _live_sig(c: ClipMeta) -> Tuple[str, int, int]:
            ident = ""
            if c.unique_id:
                ident = c.unique_id
            if not ident:
                ident = str(getattr(c, "file_path", "") or "")
            return (ident, int(c.start_frame), int(c.duration))

        live_by_media: set = set()
        for cl in current_all.values():
            for c in cl:
                live_by_media.add((int(c.start_frame), int(c.duration)))

        live_by_name: set = set()
        for cl in current_all.values():
            for c in cl:
                nm = ""
                if c.item is not None:
                    try:
                        nm = str(c.item.GetName() or "")
                    except Exception:
                        nm = ""
                if nm:
                    live_by_name.add((nm, int(c.start_frame), int(c.duration)))

        def _entry_uids(tracks: Dict[Tuple[str, int], List[SavedClipState]]) -> set:
            return {sc.unique_id for cl in tracks.values() for sc in cl if sc.unique_id}

        def _entry_state_survives(tracks: Dict[Tuple[str, int], List[SavedClipState]]) -> bool:
            """True if at least one clip of this state plausibly still exists."""
            for cl in tracks.values():
                for sc in cl:
                    if (int(sc.start_frame), int(sc.duration)) in live_by_media:
                        return True
                    if sc.mp_name and (sc.mp_name, int(sc.start_frame), int(sc.duration)) in live_by_name:
                        return True
                    if sc.unique_id and sc.unique_id in live_uids:
                        return True
            return False

        def _filter_stack(stack: List[HistoryEntry], is_undo: bool) -> List[HistoryEntry]:
            reachable = set(live_uids)
            kept_rev: List[HistoryEntry] = []
            # Walk from top of stack down to preserve chained edits on the same clip
            for e in reversed(stack):
                if e.timeline_id and e.timeline_id != cur_tl_id:
                    continue
                cur_side = e.after_clips if is_undo else e.before_clips
                other_side = e.before_clips if is_undo else e.after_clips
                cur_uids = _entry_uids(cur_side)
                if cur_uids and not (cur_uids & reachable):
                    # IDs did not match. Only drop the entry if nothing about its
                    # clips still resembles the live timeline — otherwise the IDs
                    # were simply re-issued by Resolve and the entry is usable.
                    if not _entry_state_survives(cur_side):
                        continue
                kept_rev.append(e)
                reachable.update(_entry_uids(other_side))
            kept_rev.reverse()
            return kept_rev

        new_undo = _filter_stack(cls._undo_stack, is_undo=True)
        new_redo = _filter_stack(cls._redo_stack, is_undo=False)
        changed = (len(new_undo) != len(cls._undo_stack)) or (len(new_redo) != len(cls._redo_stack))
        if changed:
            cls._undo_stack = new_undo
            cls._redo_stack = new_redo
            cls.save_history()
        return changed

    def _get_timeline_id(self) -> str:
        try:
            if hasattr(self.timeline, "GetUniqueId"):
                return str(self.timeline.GetUniqueId() or "")
        except Exception:
            pass
        return ""

    def _delete_timeline_items(self, items: List[Any]) -> None:
        if not items:
            return
        try:
            ok = self.timeline.DeleteClips(items)
            if not ok:
                for it in items:
                    self.timeline.DeleteClips([it])
        except Exception:
            for it in items:
                try:
                    self.timeline.DeleteClips([it])
                except Exception:
                    pass

    @staticmethod
    def _configure_timeline_item(
        item: Any,
        media_type: int,
        speed_pct: float,
        pitch_correction: bool,
        audio_volume_db: float = 0.0,
        enabled: bool = True,
    ) -> None:
        if abs(speed_pct - 100.0) >= 0.05 and hasattr(item, "SetSpeed"):
            try:
                item.SetSpeed({
                    "Percentage": float(speed_pct),
                    "PitchCorrection": bool(pitch_correction),
                })
            except Exception:
                pass
        if media_type == 2 and abs(audio_volume_db) > 0.01 and hasattr(item, "SetProperties"):
            try:
                item.SetProperties({
                    "AudioVolumeEnabled": True,
                    "AudioVolume": float(audio_volume_db),
                })
            except Exception:
                pass
        if not enabled and hasattr(item, "SetClipEnabled"):
            try:
                item.SetClipEnabled(False)
            except Exception:
                pass

    def _append_subclip_raw(
        self,
        mp_item: Any,
        src_start: int,
        src_end: int,
        track_index: int,
        place_frame: int,
        media_type: int,
        fallback_lookup: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None,
        mp_media_id: str = "",
        mp_name: str = "",
    ) -> List[Any]:
        """Appends a raw subclip, retrying endFrame-1, fresh MediaPool lookup, and edit page if needed."""
        def _try_append(mp_obj: Any) -> List[Any]:
            d = {
                "mediaPoolItem": mp_obj,
                "startFrame": src_start,
                "endFrame": src_end,
                "trackIndex": track_index,
                "recordFrame": place_frame,
                "mediaType": media_type,
            }
            res = self.media_pool.AppendToTimeline([d])
            if not res and src_end > src_start + 1:
                d["endFrame"] = src_end - 1
                res = self.media_pool.AppendToTimeline([d])
            return list(res or [])

        res = _try_append(mp_item)
        if not res and fallback_lookup is not None:
            by_id, by_name = fallback_lookup
            fresh_mp = by_id.get(mp_media_id) or by_name.get(mp_name)
            if fresh_mp is not None and fresh_mp is not mp_item:
                res = _try_append(fresh_mp)
        if not res:
            resolve_app = getattr(self.rtl, "resolve", None)
            if resolve_app and hasattr(resolve_app, "GetCurrentPage") and hasattr(resolve_app, "OpenPage"):
                try:
                    cur_page = str(resolve_app.GetCurrentPage() or "").lower()
                    if cur_page not in ("edit", "cut", "fairlight"):
                        resolve_app.OpenPage("edit")
                        res = _try_append(mp_item)
                except Exception:
                    pass
        return res

    def _move_items_collision_free(self, moves: List[Tuple[int, int, Any]]) -> None:
        """
        Moves `(current_start, target_start, item)` without colliding with sibling clips:
        left-movers first in ascending target order, then right-movers descending.
        """
        if not moves or not hasattr(self.timeline, "MoveItems"):
            return
        left_movers = sorted((m for m in moves if m[1] < m[0]), key=lambda m: m[1])
        right_movers = sorted((m for m in moves if m[1] > m[0]), key=lambda m: m[1], reverse=True)
        for _, target_start, item in left_movers + right_movers:
            try:
                self.timeline.MoveItems([item], {"startFrame": target_start}, False)
            except Exception:
                pass

    def _append_subclip_with_speed(
        self,
        mp_item: Any,
        src_start: int,
        src_end: int,
        track_index: int,
        record_frame: int,
        media_type: int,
        speed_pct: float,
        pitch_correction: bool,
        safe_scratch_frame: int,
        audio_volume_db: float = 0.0,
    ) -> List[Any]:
        """Appends a subclip cleanly, preserving non-100% clip speed and audio gain without neighbor collisions."""
        has_custom_speed = abs(speed_pct - 100.0) >= 0.05 and hasattr(self.timeline, "MoveItems")
        place_frame = safe_scratch_frame if has_custom_speed else record_frame

        res = self._append_subclip_raw(
            mp_item=mp_item,
            src_start=src_start,
            src_end=src_end,
            track_index=track_index,
            place_frame=place_frame,
            media_type=media_type,
        )
        for item in res:
            self._configure_timeline_item(
                item,
                media_type=media_type,
                speed_pct=speed_pct,
                pitch_correction=pitch_correction,
                audio_volume_db=audio_volume_db,
            )
            if has_custom_speed:
                try:
                    self.timeline.MoveItems([item], {"startFrame": record_frame}, False)
                except Exception:
                    pass
        return res

    def _restore_track_states(
        self,
        target_tracks: Dict[Tuple[str, int], List[SavedClipState]],
        delete_tracks: Dict[Tuple[str, int], List[SavedClipState]],
        restore_untouched: Dict[str, int],
    ) -> Dict[Tuple[str, int], List[SavedClipState]]:
        """
        Shared atomic helper for Undo and Redo:
        1. Validates all target MediaPoolItems & stages restored clips in scratch space BEFORE any DeleteClips
           (if anything fails, cleans up scratch and raises without touching the user's timeline!)
        2. Deletes `delete_tracks` and restores untouched item positions
        3. Moves staged clips into their exact `start_frame` positions, links pairs, and returns live SavedClipStates.
        """
        if not target_tracks:
            raise RuntimeError("Нет сохранённых клипов для восстановления таймлайна.")

        current_clips = self.rtl.get_all_clips()
        max_end = 108000
        for clist in current_clips.values():
            for c in clist:
                max_end = max(max_end, c.end_frame)
        for clist in target_tracks.values():
            for sc in clist:
                max_end = max(max_end, sc.start_frame + sc.duration)

        del_uids = {
            sc.unique_id
            for clist in delete_tracks.values()
            for sc in clist
            if sc.unique_id
        }
        to_delete = []
        if del_uids:
            for clist in current_clips.values():
                for c in clist:
                    if c.unique_id and c.unique_id in del_uids and c.item:
                        to_delete.append(c.item)

        # Fallback match by (track, start, dur) if unique_ids were missing
        if not to_delete:
            for key, slist in delete_tracks.items():
                exp_spans = {(sc.start_frame, sc.duration) for sc in slist}
                for c in current_clips.get(key, []):
                    if (c.start_frame, c.duration) in exp_spans and c.item:
                        to_delete.append(c.item)

        # Resolve and pre-validate all MediaPoolItems BEFORE touching the timeline
        by_id, by_name = _build_media_pool_lookup(self.media_pool)
        ordered_keys = sorted(
            target_tracks.keys(),
            key=lambda k: (0 if k[0] == "video" else 1, k[1]),
        )
        resolved_plan: List[Tuple[str, int, SavedClipState, Any]] = []
        for (t_type, t_idx) in ordered_keys:
            for sc in target_tracks[(t_type, t_idx)]:
                mp_item = sc.mp_item
                if mp_item is None:
                    mp_item = by_id.get(sc.mp_media_id) or by_name.get(sc.mp_name)
                if mp_item is None:
                    raise RuntimeError(
                        f"Исходный клип '{sc.mp_name or sc.mp_media_id}' не найден в Media Pool — "
                        "таймлайн не изменён."
                    )
                resolved_plan.append((t_type, t_idx, sc, mp_item))

        base_scratch = max(max_end, 108000) + 10000
        can_stage_before_delete = hasattr(self.timeline, "MoveItems")

        staged_entries: List[Tuple[str, int, SavedClipState, Any, List[Any], int]] = []
        if can_stage_before_delete:
            scratch_cursor_by_track: Dict[Tuple[str, int], int] = {}
            all_staged_items: List[Any] = []
            try:
                for (t_type, t_idx, sc, mp_item) in resolved_plan:
                    m_type = 1 if t_type == "video" else 2
                    speed_scale = (sc.speed_pct / 100.0) if sc.speed_pct > 0 else 1.0
                    src_out = sc.source_end if sc.source_end > sc.source_start else (
                        sc.source_start + max(1, int(round(sc.duration * speed_scale)))
                    )
                    scratch_pos = scratch_cursor_by_track.get((t_type, t_idx), base_scratch)

                    res = self._append_subclip_raw(
                        mp_item=mp_item,
                        src_start=sc.source_start,
                        src_end=src_out,
                        track_index=t_idx,
                        place_frame=scratch_pos,
                        media_type=m_type,
                        fallback_lookup=(by_id, by_name),
                        mp_media_id=sc.mp_media_id,
                        mp_name=sc.mp_name,
                    )
                    if not res:
                        raise RuntimeError(
                            f"Resolve не добавил клип '{sc.mp_name}' при восстановлении — "
                            "исходный таймлайн сохранён."
                        )

                    for item in res:
                        all_staged_items.append(item)
                        self._configure_timeline_item(
                            item,
                            media_type=m_type,
                            speed_pct=sc.speed_pct,
                            pitch_correction=sc.pitch_correction,
                            audio_volume_db=sc.audio_volume_db,
                            enabled=sc.enabled,
                        )
                    scratch_cursor_by_track[(t_type, t_idx)] = scratch_pos + max(1, sc.duration) + 60
                    staged_entries.append((t_type, t_idx, sc, mp_item, res, src_out))
            except Exception:
                self._delete_timeline_items(all_staged_items)
                raise

        # Only delete old items AFTER staging succeeded (when MoveItems is supported)
        self._delete_timeline_items(to_delete)

        # Shift any untouched clips back to their target positions without collisions
        if restore_untouched and hasattr(self.timeline, "MoveItems"):
            after_del = self.rtl.get_all_clips()
            untouched_moves: List[Tuple[int, int, Any]] = []
            for clist in after_del.values():
                for c in clist:
                    if c.unique_id in restore_untouched and c.item:
                        target_start = restore_untouched[c.unique_id]
                        if c.start_frame != target_start:
                            untouched_moves.append((c.start_frame, target_start, c.item))
            self._move_items_collision_free(untouched_moves)

        restored_by_old_uid: Dict[str, Any] = {}
        new_uid_map: Dict[str, str] = {}
        updated_tracks: Dict[Tuple[str, int], List[SavedClipState]] = {}

        if can_stage_before_delete:
            for (t_type, t_idx, sc, mp_item, res, src_out) in staged_entries:
                m_type = 1 if t_type == "video" else 2
                item = res[0]
                moved_ok = False
                try:
                    moved_ok = bool(self.timeline.MoveItems([item], {"startFrame": sc.start_frame}, False))
                except Exception:
                    moved_ok = False

                if not moved_ok:
                    # Fallback if scratch->target move was blocked: replace directly at sc.start_frame
                    self._delete_timeline_items(res)
                    res2 = self._append_subclip_raw(
                        mp_item=mp_item,
                        src_start=sc.source_start,
                        src_end=src_out,
                        track_index=t_idx,
                        place_frame=sc.start_frame,
                        media_type=m_type,
                        fallback_lookup=(by_id, by_name),
                        mp_media_id=sc.mp_media_id,
                        mp_name=sc.mp_name,
                    )
                    if not res2:
                        raise RuntimeError(
                            f"Не удалось разместить восстановленный клип '{sc.mp_name}' в позиции {sc.start_frame}."
                        )
                    item = res2[0]
                    self._configure_timeline_item(
                        item,
                        media_type=m_type,
                        speed_pct=sc.speed_pct,
                        pitch_correction=sc.pitch_correction,
                        audio_volume_db=sc.audio_volume_db,
                        enabled=sc.enabled,
                    )

                new_uid = sc.unique_id
                if hasattr(item, "GetUniqueId"):
                    uid_val = str(item.GetUniqueId() or "")
                    if uid_val:
                        new_uid = uid_val
                if sc.unique_id:
                    restored_by_old_uid[sc.unique_id] = item
                    new_uid_map[sc.unique_id] = new_uid

                updated_tracks.setdefault((t_type, t_idx), []).append(SavedClipState(
                    mp_media_id=sc.mp_media_id,
                    mp_name=sc.mp_name,
                    track_type=sc.track_type,
                    track_index=sc.track_index,
                    start_frame=sc.start_frame,
                    duration=sc.duration,
                    source_start=sc.source_start,
                    speed_pct=sc.speed_pct,
                    pitch_correction=sc.pitch_correction,
                    enabled=sc.enabled,
                    unique_id=new_uid,
                    linked_unique_ids=sc.linked_unique_ids,
                    audio_volume_db=sc.audio_volume_db,
                    source_end=sc.source_end,
                    mp_item=mp_item,
                ))
        else:
            for (t_type, t_idx, sc, mp_item) in resolved_plan:
                m_type = 1 if t_type == "video" else 2
                speed_scale = (sc.speed_pct / 100.0) if sc.speed_pct > 0 else 1.0
                src_out = sc.source_end if sc.source_end > sc.source_start else (
                    sc.source_start + max(1, int(round(sc.duration * speed_scale)))
                )
                res = self._append_subclip_with_speed(
                    mp_item=mp_item,
                    src_start=sc.source_start,
                    src_end=src_out,
                    track_index=t_idx,
                    record_frame=sc.start_frame,
                    media_type=m_type,
                    speed_pct=sc.speed_pct,
                    pitch_correction=sc.pitch_correction,
                    safe_scratch_frame=base_scratch,
                    audio_volume_db=sc.audio_volume_db,
                )
                if not res:
                    raise RuntimeError(f"Не удалось восстановить клип '{sc.mp_name}'.")
                item = res[0]
                self._configure_timeline_item(
                    item,
                    media_type=m_type,
                    speed_pct=sc.speed_pct,
                    pitch_correction=sc.pitch_correction,
                    audio_volume_db=sc.audio_volume_db,
                    enabled=sc.enabled,
                )
                new_uid = sc.unique_id
                if hasattr(item, "GetUniqueId"):
                    uid_val = str(item.GetUniqueId() or "")
                    if uid_val:
                        new_uid = uid_val
                if sc.unique_id:
                    restored_by_old_uid[sc.unique_id] = item
                    new_uid_map[sc.unique_id] = new_uid
                updated_tracks.setdefault((t_type, t_idx), []).append(SavedClipState(
                    mp_media_id=sc.mp_media_id,
                    mp_name=sc.mp_name,
                    track_type=sc.track_type,
                    track_index=sc.track_index,
                    start_frame=sc.start_frame,
                    duration=sc.duration,
                    source_start=sc.source_start,
                    speed_pct=sc.speed_pct,
                    pitch_correction=sc.pitch_correction,
                    enabled=sc.enabled,
                    unique_id=new_uid,
                    linked_unique_ids=sc.linked_unique_ids,
                    audio_volume_db=sc.audio_volume_db,
                    source_end=sc.source_end,
                    mp_item=mp_item,
                ))

        # Update linked_unique_ids to new UIDs and re-link pairs
        for clist in updated_tracks.values():
            for sc in clist:
                if sc.linked_unique_ids:
                    sc.linked_unique_ids = tuple(new_uid_map.get(u, u) for u in sc.linked_unique_ids)

        if hasattr(self.timeline, "SetClipsLinked"):
            visited_pairs = set()
            for clist in target_tracks.values():
                for sc in clist:
                    if not sc.unique_id or sc.unique_id not in restored_by_old_uid:
                        continue
                    group = [restored_by_old_uid[sc.unique_id]]
                    pair_ids = [sc.unique_id]
                    for luid in sc.linked_unique_ids:
                        if luid in restored_by_old_uid:
                            group.append(restored_by_old_uid[luid])
                            pair_ids.append(luid)
                    sig = tuple(sorted(pair_ids))
                    if len(group) >= 2 and sig not in visited_pairs:
                        visited_pairs.add(sig)
                        try:
                            self.timeline.SetClipsLinked(group, True)
                        except Exception:
                            pass

        # Rescan live restored items so ±1 frame Resolve rounding still matches exact fingerprints
        try:
            post_all = self.rtl.get_all_clips()
            post_by_uid = {c.unique_id: c for cl in post_all.values() for c in cl if c.unique_id}
            for clist in updated_tracks.values():
                for idx, sc in enumerate(clist):
                    live_c = post_by_uid.get(sc.unique_id) if sc.unique_id else None
                    if live_c is not None:
                        clist[idx] = SavedClipState.from_clip_meta(live_c)
        except Exception:
            pass

        return updated_tracks

    def apply_silence_removal(
        self,
        all_track_clips: Dict[Tuple[str, int], List[ClipMeta]],
        silence_ranges: List[TimeRange],
        *,
        target_clip_metas: Optional[List[ClipMeta]] = None,
        silence_ranges_by_clip_key: Optional[Dict[str, List[TimeRange]]] = None,
        apply_fades: bool = False,
        fade_frames: int = 0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[Any] = None,
    ) -> Dict[str, object]:
        """Executes ripple deletion of silence ranges and records a full Undo/Redo snapshot."""
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled("Нарезка остановлена пользователем.")
        if not silence_ranges and not silence_ranges_by_clip_key:
            return {"status": "no_silence", "message": "Тишина не обнаружена."}

        sorted_global_silence = _merge_overlapping_ranges(silence_ranges)

        if progress_cb:
            progress_cb(91.0, "Расчёт разрезов по трекам...")

        is_partial = target_clip_metas is not None and len(target_clip_metas) > 0
        if is_partial:
            by_uid: Dict[str, ClipMeta] = {}
            for clist in all_track_clips.values():
                for c in clist:
                    if c.unique_id:
                        by_uid[c.unique_id] = c

            expanded: List[ClipMeta] = []
            seen_keys = set()

            def _add_meta(cm: ClipMeta) -> None:
                key = clip_meta_key(cm)
                if key not in seen_keys:
                    seen_keys.add(key)
                    expanded.append(cm)

            for c in target_clip_metas:
                _add_meta(c)
                for luid in c.linked_unique_ids:
                    if luid in by_uid:
                        _add_meta(by_uid[luid])

            active_clips_dict: Dict[Tuple[str, int], List[ClipMeta]] = {}
            for c in expanded:
                active_clips_dict.setdefault((c.track_type, c.track_index), []).append(c)
            for clist in active_clips_dict.values():
                clist.sort(key=lambda c: c.start_frame)
        else:
            active_clips_dict = {
                k: sorted(v, key=lambda c: c.start_frame)
                for k, v in all_track_clips.items()
                if v
            }

        selected_keys_set = {
            clip_meta_key(c)
            for clist in active_clips_dict.values()
            for c in clist
        }
        unselected_by_track: Dict[Tuple[str, int], List[ClipMeta]] = {}
        max_timeline_end = 108000
        for tk, clist in all_track_clips.items():
            for c in clist:
                max_timeline_end = max(max_timeline_end, c.end_frame)
                if clip_meta_key(c) not in selected_keys_set:
                    unselected_by_track.setdefault(tk, []).append(c)

        # 1. Plan subclips
        plans_by_track: Dict[Tuple[str, int], List[SubClipPlan]] = {}
        kept_timeline_frames_by_track: Dict[Tuple[str, int], int] = {}

        for (t_type, t_idx), clips in active_clips_dict.items():
            track_plans: List[SubClipPlan] = []
            track_kept = 0
            m_type = 1 if t_type == "video" else 2
            track_unselected = unselected_by_track.get((t_type, t_idx), [])

            prev_clip: Optional[ClipMeta] = None
            prev_rec_end: int = 0

            for clip in clips:
                ck = clip_meta_key(clip)
                if silence_ranges_by_clip_key is not None:
                    clip_silences = _merge_overlapping_ranges(silence_ranges_by_clip_key.get(ck, []))
                else:
                    clip_silences = sorted_global_silence

                spans = slice_clip_by_silence(clip, clip_silences)

                if prev_clip is None:
                    rec_cursor = clip.start_frame
                else:
                    has_unselected_between = any(
                        u.end_frame > prev_clip.end_frame and u.start_frame < clip.start_frame
                        for u in track_unselected
                    )
                    if has_unselected_between:
                        rec_cursor = clip.start_frame
                    else:
                        gap = max(0, clip.start_frame - prev_clip.end_frame)
                        rec_cursor = prev_rec_end + gap

                speed_scale = (clip.speed_pct / 100.0) if clip.speed_pct > 0 else 1.0
                for sub_s, sub_e in spans:
                    dur = sub_e - sub_s
                    if dur <= 0:
                        continue

                    offset_from_clip_start = sub_s - clip.start_frame
                    src_in = clip.source_start + int(round(offset_from_clip_start * speed_scale))
                    src_dur = max(1, int(round(dur * speed_scale)))
                    src_out = src_in + src_dur

                    track_plans.append(SubClipPlan(
                        mp_item=clip.mp_item,
                        src_start=src_in,
                        src_end=src_out,
                        track_type=t_type,
                        track_index=t_idx,
                        record_frame=rec_cursor,
                        media_type=m_type,
                        timeline_dur=dur,
                        orig_clip=clip,
                    ))
                    rec_cursor += dur
                    track_kept += dur

                prev_clip = clip
                prev_rec_end = rec_cursor

            if track_plans:
                plans_by_track[(t_type, t_idx)] = track_plans
                kept_timeline_frames_by_track[(t_type, t_idx)] = track_kept

        if not plans_by_track:
            raise RuntimeError("В результате нарезки не осталось ни одного фрагмента речи.")

        full_before_fp = _timeline_fingerprint(all_track_clips)
        # Save before-snapshot of replaced & untouched clips
        before_saved: Dict[Tuple[str, int], List[SavedClipState]] = {
            k: [SavedClipState.from_clip_meta(c) for c in cl]
            for k, cl in active_clips_dict.items()
        }
        replaced_uid_set = {
            c.unique_id
            for clist in active_clips_dict.values()
            for c in clist
            if c.unique_id
        }
        untouched_before: Dict[str, int] = {}
        for clist in all_track_clips.values():
            for c in clist:
                if c.unique_id and c.unique_id not in replaced_uid_set:
                    untouched_before[c.unique_id] = c.start_frame

        # 2. Stage cut subclips BEFORE deleting originals when MoveItems is available
        items_to_delete = []
        seen_obj_ids = set()
        for clips in active_clips_dict.values():
            for c in clips:
                if c.item and id(c.item) not in seen_obj_ids:
                    seen_obj_ids.add(id(c.item))
                    items_to_delete.append(c.item)

        created_audio_items: List[Any] = []
        created_uid_set = set()
        appended_by_link_slot: Dict[Tuple[int, str], List[Any]] = {}
        fallback_after: Dict[Tuple[str, int], List[SavedClipState]] = {}

        ordered_keys = sorted(
            plans_by_track.keys(),
            key=lambda k: (0 if k[0] == "video" else 1, k[1]),
        )
        safe_scratch = max_timeline_end + 10000
        can_stage_cut = hasattr(self.timeline, "MoveItems")

        if can_stage_cut:
            if progress_cb:
                progress_cb(94.0, "Подготовка очищенных фрагментов...")
            staged_cuts: List[Tuple[str, int, SubClipPlan, List[Any], float, bool, float]] = []
            scratch_cursor_by_track: Dict[Tuple[str, int], int] = {}
            all_staged_cut_items: List[Any] = []
            try:
                for (t_type, t_idx) in ordered_keys:
                    for p in plans_by_track[(t_type, t_idx)]:
                        if cancel_event is not None and cancel_event.is_set():
                            raise OperationCancelled("Нарезка остановлена пользователем.")
                        if p.mp_item is None:
                            raise RuntimeError("Отсутствует ссылка на медиафайл при нарезке — таймлайн сохранён.")
                        sp = p.orig_clip.speed_pct if p.orig_clip else 100.0
                        pc = p.orig_clip.pitch_correction if p.orig_clip else True
                        vol_db = p.orig_clip.audio_volume_db if p.orig_clip else 0.0
                        scratch_pos = scratch_cursor_by_track.get((t_type, t_idx), safe_scratch)
                        res = self._append_subclip_raw(
                            mp_item=p.mp_item,
                            src_start=p.src_start,
                            src_end=p.src_end,
                            track_index=p.track_index,
                            place_frame=scratch_pos,
                            media_type=p.media_type,
                        )
                        if not res:
                            raise RuntimeError(
                                "Resolve не принял нарезанный фрагмент — исходный таймлайн сохранён без изменений."
                            )
                        for item in res:
                            all_staged_cut_items.append(item)
                            self._configure_timeline_item(
                                item,
                                media_type=p.media_type,
                                speed_pct=sp,
                                pitch_correction=pc,
                                audio_volume_db=vol_db,
                            )
                        scratch_cursor_by_track[(t_type, t_idx)] = scratch_pos + max(1, p.timeline_dur) + 60
                        staged_cuts.append((t_type, t_idx, p, res, sp, pc, vol_db))
            except Exception:
                self._delete_timeline_items(all_staged_cut_items)
                raise

            if cancel_event is not None and cancel_event.is_set():
                self._delete_timeline_items(all_staged_cut_items)
                raise OperationCancelled("Нарезка остановлена пользователем.")

            if progress_cb:
                progress_cb(96.0, f"Замена исходных клипов ({len(items_to_delete)} шт)...")
            self._delete_timeline_items(items_to_delete)

            for (t_type, t_idx, p, res, sp, pc, vol_db) in staged_cuts:
                final_items: List[Any] = []
                for item in res:
                    moved_ok = False
                    try:
                        moved_ok = bool(self.timeline.MoveItems([item], {"startFrame": p.record_frame}, False))
                    except Exception:
                        moved_ok = False
                    if moved_ok:
                        final_items.append(item)
                    else:
                        self._delete_timeline_items([item])
                        res2 = self._append_subclip_raw(
                            mp_item=p.mp_item,
                            src_start=p.src_start,
                            src_end=p.src_end,
                            track_index=p.track_index,
                            place_frame=p.record_frame,
                            media_type=p.media_type,
                        )
                        for it2 in res2:
                            self._configure_timeline_item(
                                it2,
                                media_type=p.media_type,
                                speed_pct=sp,
                                pitch_correction=pc,
                                audio_volume_db=vol_db,
                            )
                            final_items.append(it2)

                for item in final_items:
                    if t_type == "audio":
                        created_audio_items.append(item)
                    uid = ""
                    if hasattr(item, "GetUniqueId"):
                        uid = str(item.GetUniqueId() or "")
                        if uid:
                            created_uid_set.add(uid)
                    if p.orig_clip is not None and p.orig_clip.linked_unique_ids:
                        group_uids = tuple(sorted([p.orig_clip.unique_id] + list(p.orig_clip.linked_unique_ids)))
                        pair_key = (p.record_frame, "|".join(group_uids))
                        appended_by_link_slot.setdefault(pair_key, []).append(item)
                    fallback_after.setdefault((t_type, t_idx), []).append(SavedClipState(
                        mp_media_id=str(getattr(p.mp_item, "GetMediaId", lambda: "")() or ""),
                        mp_name=str(getattr(p.mp_item, "GetName", lambda: "")() or ""),
                        track_type=t_type,
                        track_index=t_idx,
                        start_frame=p.record_frame,
                        duration=p.timeline_dur,
                        source_start=p.src_start,
                        speed_pct=sp,
                        pitch_correction=pc,
                        enabled=True,
                        unique_id=uid,
                        linked_unique_ids=(),
                        audio_volume_db=vol_db,
                        mp_item=p.mp_item,
                    ))
        else:
            if cancel_event is not None and cancel_event.is_set():
                raise OperationCancelled("Нарезка остановлена пользователем.")
            if progress_cb:
                progress_cb(93.0, f"Замена исходных клипов ({len(items_to_delete)} шт)...")
            self._delete_timeline_items(items_to_delete)

            if progress_cb:
                progress_cb(96.0, "Добавление очищенных фрагментов...")
            for (t_type, t_idx) in ordered_keys:
                for p in plans_by_track[(t_type, t_idx)]:
                    sp = p.orig_clip.speed_pct if p.orig_clip else 100.0
                    pc = p.orig_clip.pitch_correction if p.orig_clip else True
                    vol_db = p.orig_clip.audio_volume_db if p.orig_clip else 0.0
                    res = self._append_subclip_with_speed(
                        mp_item=p.mp_item,
                        src_start=p.src_start,
                        src_end=p.src_end,
                        track_index=p.track_index,
                        record_frame=p.record_frame,
                        media_type=p.media_type,
                        speed_pct=sp,
                        pitch_correction=pc,
                        safe_scratch_frame=safe_scratch,
                        audio_volume_db=vol_db,
                    )

                    for item in res:
                        if t_type == "audio":
                            created_audio_items.append(item)
                        uid = ""
                        if hasattr(item, "GetUniqueId"):
                            uid = str(item.GetUniqueId() or "")
                            if uid:
                                created_uid_set.add(uid)
                        if p.orig_clip is not None and p.orig_clip.linked_unique_ids:
                            group_uids = tuple(sorted([p.orig_clip.unique_id] + list(p.orig_clip.linked_unique_ids)))
                            pair_key = (p.record_frame, "|".join(group_uids))
                            appended_by_link_slot.setdefault(pair_key, []).append(item)
                        fallback_after.setdefault((t_type, t_idx), []).append(SavedClipState(
                            mp_media_id=str(getattr(p.mp_item, "GetMediaId", lambda: "")() or ""),
                            mp_name=str(getattr(p.mp_item, "GetName", lambda: "")() or ""),
                            track_type=t_type,
                            track_index=t_idx,
                            start_frame=p.record_frame,
                            duration=p.timeline_dur,
                            source_start=p.src_start,
                            speed_pct=sp,
                            pitch_correction=pc,
                            enabled=True,
                            unique_id=uid,
                            linked_unique_ids=(),
                            audio_volume_db=vol_db,
                            mp_item=p.mp_item,
                        ))

        if hasattr(self.timeline, "SetClipsLinked"):
            for items_group in appended_by_link_slot.values():
                if len(items_group) >= 2:
                    try:
                        self.timeline.SetClipsLinked(items_group, True)
                    except Exception:
                        pass

        # 4. Close residual timeline gaps
        try:
            self.timeline.DeleteGaps()
        except Exception:
            pass

        # 5. Optional micro audio fades
        if apply_fades and fade_frames > 0 and created_audio_items:
            if progress_cb:
                progress_cb(99.0, "Применение мягких переходов звука на стыках...")
            self._apply_audio_fades(created_audio_items, fade_frames)

        # Capture post-edit after_clips & untouched_after positions directly from Resolve for exact Redo & detection
        after_all = self.rtl.get_all_clips()
        after_saved: Dict[Tuple[str, int], List[SavedClipState]] = {}
        untouched_after: Dict[str, int] = {}

        for tk, clist in after_all.items():
            for c in clist:
                if c.unique_id and c.unique_id in untouched_before:
                    untouched_after[c.unique_id] = c.start_frame
                elif (c.unique_id and c.unique_id in created_uid_set) or (
                    not created_uid_set and tk in active_clips_dict
                ):
                    after_saved.setdefault(tk, []).append(SavedClipState.from_clip_meta(c))

        if not after_saved:
            after_saved = fallback_after

        primary_key = ordered_keys[0]
        total_orig_frames = sum(c.duration for c in active_clips_dict[primary_key])
        total_kept_frames = kept_timeline_frames_by_track[primary_key]
        total_removed_frames = max(0, total_orig_frames - total_kept_frames)
        fps = self.rtl.fps
        silence_sec = total_removed_frames / fps
        kept_sec = total_kept_frames / fps
        segs_count = sum(len(plans_by_track[k]) for k in ordered_keys if k[0] == primary_key[0])

        entry = HistoryEntry(
            timeline_id=self._get_timeline_id(),
            is_partial=is_partial,
            before_clips=before_saved,
            after_clips=after_saved,
            untouched_before=untouched_before,
            untouched_after=untouched_after,
            summary=f"Удалено {silence_sec:.1f} с ({segs_count} сегм.)",
            full_before=full_before_fp,
            full_after=_timeline_fingerprint(after_all),
        )
        TimelineEditor._undo_stack.append(entry)
        if len(TimelineEditor._undo_stack) > MAX_HISTORY_ENTRIES:
            TimelineEditor._undo_stack = TimelineEditor._undo_stack[-MAX_HISTORY_ENTRIES:]
        TimelineEditor._redo_stack.clear()
        TimelineEditor.save_history()

        if progress_cb:
            progress_cb(100.0, f"Готово! Удалено {silence_sec:.1f} с тишины и мусора.")

        return {
            "status": "success",
            "silence_frames": total_removed_frames,
            "silence_sec": silence_sec,
            "kept_sec": kept_sec,
            "segments_count": segs_count,
        }

    def undo_silence_removal(
        self, progress_cb: Optional[Callable[[float, str], None]] = None
    ) -> Dict[str, object]:
        """Restores the timeline state prior to the last silence removal and pushes onto Redo stack."""
        if not self._undo_stack:
            # Memory can be empty while the file still holds a usable entry
            # (fresh process, failed load, another instance's write).
            self.reload_if_empty()
        if not TimelineEditor._undo_stack:
            return {"status": "error", "message": "Нет сохранённой операции для отмены."}

        entry = TimelineEditor._undo_stack.pop()
        if progress_cb:
            progress_cb(30.0, "Отмена нарезки: восстановление исходного вида...")

        try:
            updated_before = self._restore_track_states(
                target_tracks=entry.before_clips,
                delete_tracks=entry.after_clips,
                restore_untouched=entry.untouched_before,
            )
            entry.before_clips = updated_before
            entry.full_before = _timeline_fingerprint(self.rtl.get_all_clips())
            TimelineEditor._redo_stack.append(entry)
            if len(TimelineEditor._redo_stack) > MAX_HISTORY_ENTRIES:
                TimelineEditor._redo_stack = TimelineEditor._redo_stack[-MAX_HISTORY_ENTRIES:]
            TimelineEditor.save_history()
        except Exception:
            TimelineEditor._undo_stack.append(entry)
            raise

        if progress_cb:
            progress_cb(100.0, "Изменения успешно отменены!")

        return {"status": "success", "message": "Исходное состояние восстановлено."}

    def redo_silence_removal(
        self, progress_cb: Optional[Callable[[float, str], None]] = None
    ) -> Dict[str, object]:
        """Re-applies the last undone silence removal without re-running AI."""
        if not self._redo_stack:
            self.reload_if_empty()
        if not TimelineEditor._redo_stack:
            return {"status": "error", "message": "Нет отменённой операции для возврата."}

        entry = TimelineEditor._redo_stack.pop()
        if progress_cb:
            progress_cb(30.0, "Возврат нарезки на таймлайн...")

        try:
            updated_after = self._restore_track_states(
                target_tracks=entry.after_clips,
                delete_tracks=entry.before_clips,
                restore_untouched=entry.untouched_after,
            )
            entry.after_clips = updated_after
            entry.full_after = _timeline_fingerprint(self.rtl.get_all_clips())
            TimelineEditor._undo_stack.append(entry)
            if len(TimelineEditor._undo_stack) > MAX_HISTORY_ENTRIES:
                TimelineEditor._undo_stack = TimelineEditor._undo_stack[-MAX_HISTORY_ENTRIES:]
            TimelineEditor.save_history()
        except Exception:
            TimelineEditor._redo_stack.append(entry)
            raise

        if progress_cb:
            progress_cb(100.0, "Нарезка успешно возвращена!")

        return {"status": "success", "message": "Нарезка возвращена."}

    @staticmethod
    def _apply_audio_fades(items: List[Any], fade_frames: int = 1) -> None:
        """Applies short fade-in/out to newly cut audio items to eliminate cut pops."""
        for it in items:
            try:
                dur = int(it.GetDuration()) if hasattr(it, "GetDuration") else 10
                f = min(fade_frames, max(0, (dur - 1) // 2))
                if f > 0:
                    it.SetFades({"FadeIn": f, "FadeOut": f})
            except Exception:
                pass
