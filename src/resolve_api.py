"""
resolve_api.py - DaVinci Resolve Studio 20/21 Scripting API interface.
Handles connection, timeline inspection, track enumeration, and frame calculations.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


def setup_resolve_paths() -> None:
    """Configures sys.path and environment variables for DaVinci Resolve scripting."""
    module_paths = [
        os.path.join(
            os.environ.get("PROGRAMDATA", r"C:\ProgramData"),
            "Blackmagic Design", "DaVinci Resolve", "Support", "Developer", "Scripting", "Modules"
        ),
        os.path.join(
            os.environ.get("APPDATA", ""),
            "Blackmagic Design", "DaVinci Resolve", "Support", "Developer", "Scripting", "Modules"
        ),
    ]
    for p in module_paths:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    # Set library DLL path
    dll_candidates = [
        r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll",
        r"C:\Program Files (x86)\Blackmagic Design\DaVinci Resolve\fusionscript.dll",
    ]
    for dll in dll_candidates:
        if os.path.isfile(dll):
            os.environ.setdefault("RESOLVE_SCRIPT_LIB", dll)
            break


def get_resolve() -> Any:
    """Connect to the running DaVinci Resolve instance."""
    setup_resolve_paths()
    try:
        import DaVinciResolveScript as dvr
    except ImportError as exc:
        raise RuntimeError(
            "Не удалось импортировать DaVinciResolveScript.\n"
            "Убедитесь, что DaVinci Resolve Studio установлен."
        ) from exc

    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        raise RuntimeError(
            "DaVinci Resolve не запущен или внешнее управление выключено.\n"
            "В DaVinci Resolve откройте: Preferences -> System -> General ->\n"
            "установите 'External scripting using' в значение 'Local' или 'Network'."
        )
    return resolve


@dataclass
class ClipMeta:
    """Metadata for a single clip on a timeline track."""
    item: Any                   # TimelineItem
    mp_item: Any                # MediaPoolItem
    file_path: str
    track_type: str             # 'video' or 'audio'
    track_index: int            # 1-based index
    start_frame: int            # Timeline start frame
    end_frame: int              # Timeline end frame (exclusive)
    duration: int               # Item duration in frames
    source_start: int           # Source in-point frame in original media
    source_end: int             # Source out-point frame in original media
    left_offset: int            # Left handle offset
    fps: float


class ResolveTimeline:
    """High-level wrapper around the active timeline in DaVinci Resolve."""

    def __init__(self):
        self.resolve = get_resolve()
        self.project_manager = self.resolve.GetProjectManager()
        self.project = self.project_manager.GetCurrentProject()
        if not self.project:
            raise RuntimeError("В DaVinci Resolve не открыт ни один проект.")
        self.timeline = self.project.GetCurrentTimeline()
        if not self.timeline:
            raise RuntimeError("В текущем проекте не открыт таймлайн. Откройте нужный таймлайн.")
        self.media_pool = self.project.GetMediaPool()

    @property
    def name(self) -> str:
        return self.timeline.GetName()

    @property
    def fps(self) -> float:
        try:
            val = self.timeline.GetSetting("timelineFrameRate")
            return float(val) if val else 24.0
        except (TypeError, ValueError):
            return 24.0

    @property
    def start_frame(self) -> int:
        try:
            return int(self.timeline.GetStartFrame())
        except Exception:
            return 86400  # Default standard 01:00:00:00

    def get_track_counts(self) -> Tuple[int, int]:
        """Returns (video_track_count, audio_track_count)."""
        v_count = self.timeline.GetTrackCount("video") or 0
        a_count = self.timeline.GetTrackCount("audio") or 0
        return int(v_count), int(a_count)

    def get_all_clips(self) -> Dict[Tuple[str, int], List[ClipMeta]]:
        """
        Retrieves all clips organized by (track_type, track_index).
        track_type is 'video' or 'audio'.
        """
        result: Dict[Tuple[str, int], List[ClipMeta]] = {}
        fps = self.fps
        v_count, a_count = self.get_track_counts()

        for t_type, count in [("video", v_count), ("audio", a_count)]:
            for t_idx in range(1, count + 1):
                items = self.timeline.GetItemListInTrack(t_type, t_idx) or []
                track_clips: List[ClipMeta] = []
                for it in items:
                    mp = it.GetMediaPoolItem()
                    if not mp:
                        continue
                    props = mp.GetClipProperty() or {}
                    fp = props.get("File Path", "")
                    
                    # Calculate frame numbers
                    tl_start = int(it.GetStart())
                    tl_end = int(it.GetEnd())
                    dur = int(it.GetDuration())
                    
                    # Source frames
                    src_start = int(it.GetSourceStartFrame()) if hasattr(it, "GetSourceStartFrame") else 0
                    src_end = int(it.GetSourceEndFrame()) if hasattr(it, "GetSourceEndFrame") else (src_start + dur)
                    left_off = int(it.GetLeftOffset()) if hasattr(it, "GetLeftOffset") else 0

                    track_clips.append(ClipMeta(
                        item=it,
                        mp_item=mp,
                        file_path=fp,
                        track_type=t_type,
                        track_index=t_idx,
                        start_frame=tl_start,
                        end_frame=tl_end,
                        duration=dur,
                        source_start=src_start,
                        source_end=src_end,
                        left_offset=left_off,
                        fps=fps,
                    ))
                result[(t_type, t_idx)] = track_clips
        return result
