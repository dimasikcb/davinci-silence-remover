"""
resolve_api.py - DaVinci Resolve Studio 20/21 Scripting API interface.
Handles connection, timeline inspection, track enumeration, frame calculations,
and audio rendering fallback for Compound/Multicam/Speed-changed clips.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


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
    unique_id: str = ""
    clip_type: str = ""
    source_start_sec: Optional[float] = None
    source_end_sec: Optional[float] = None
    start_tc_sec: float = 0.0
    clip_fps: float = 0.0
    speed_pct: float = 100.0
    pitch_correction: bool = True
    audio_volume_db: float = 0.0
    linked_unique_ids: Tuple[str, ...] = ()
    enabled: bool = True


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
            return 86400

    def get_track_counts(self) -> Tuple[int, int]:
        """Returns (video_track_count, audio_track_count)."""
        v_count = self.timeline.GetTrackCount("video") or 0
        a_count = self.timeline.GetTrackCount("audio") or 0
        return int(v_count), int(a_count)

    def is_track_enabled(self, track_type: str, track_index: int) -> bool:
        try:
            if hasattr(self.timeline, "GetIsTrackEnabled"):
                return bool(self.timeline.GetIsTrackEnabled(track_type, track_index))
        except Exception:
            pass
        return True

    def get_mark_in_out_range(self) -> Optional[Tuple[int, int]]:
        """Returns normalized (in_frame, out_frame_exclusive) if timeline In/Out marks are set."""
        if not hasattr(self.timeline, "GetMarkInOut"):
            return None
        try:
            marks = self.timeline.GetMarkInOut() or {}
        except Exception:
            return None

        tl_start = self.start_frame
        for key in ("audio", "video"):
            rng = marks.get(key) or {}
            if "in" in rng and "out" in rng:
                raw_in = int(rng["in"])
                raw_out = int(rng["out"])
                in_f = (tl_start + raw_in) if (tl_start > 0 and raw_in < tl_start) else raw_in
                out_f = (tl_start + raw_out) if (tl_start > 0 and raw_out < tl_start) else raw_out
                if out_f > in_f:
                    return (in_f, out_f + 1)
        return None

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
                    fp = str(props.get("File Path", "") or "")
                    clip_type = str(props.get("Type", "") or "")

                    try:
                        clip_fps = float(props.get("FPS") or fps)
                    except (TypeError, ValueError):
                        clip_fps = fps

                    start_tc_sec = 0.0
                    tc_str = str(props.get("Start TC", "") or "").strip()
                    if tc_str:
                        try:
                            parts = tc_str.replace(";", ":").split(":")
                            if len(parts) == 4:
                                hh, mm, ss, ff = (int(p) for p in parts)
                                start_tc_sec = hh * 3600.0 + mm * 60.0 + ss + (ff / max(1.0, clip_fps))
                        except Exception:
                            start_tc_sec = 0.0

                    tl_start = int(it.GetStart())
                    tl_end = int(it.GetEnd())
                    dur = int(it.GetDuration())

                    src_start = int(it.GetSourceStartFrame()) if hasattr(it, "GetSourceStartFrame") else 0
                    src_end = int(it.GetSourceEndFrame()) if hasattr(it, "GetSourceEndFrame") else (src_start + dur)
                    left_off = int(it.GetLeftOffset()) if hasattr(it, "GetLeftOffset") else 0

                    src_start_sec: Optional[float] = None
                    src_end_sec: Optional[float] = None
                    try:
                        if hasattr(it, "GetSourceStartTime"):
                            src_start_sec = float(it.GetSourceStartTime())
                        if hasattr(it, "GetSourceEndTime"):
                            src_end_sec = float(it.GetSourceEndTime())
                    except Exception:
                        pass

                    speed_pct = 100.0
                    pitch_corr = True
                    try:
                        if hasattr(it, "GetSpeed"):
                            sp = it.GetSpeed() or {}
                            speed_pct = float(sp.get("Percentage", 100.0))
                            pitch_corr = bool(sp.get("PitchCorrection", True))
                    except Exception:
                        pass

                    audio_vol_db = 0.0
                    try:
                        if hasattr(it, "GetProperties"):
                            it_props = it.GetProperties() or {}
                            if it_props.get("AudioVolumeEnabled", True):
                                audio_vol_db = float(it_props.get("AudioVolume", 0.0) or 0.0)
                    except Exception:
                        pass

                    uid = ""
                    try:
                        if hasattr(it, "GetUniqueId"):
                            uid = str(it.GetUniqueId() or "")
                    except Exception:
                        pass

                    linked_uids: List[str] = []
                    try:
                        for lk in (it.GetLinkedItems() or []):
                            if hasattr(lk, "GetUniqueId"):
                                luid = str(lk.GetUniqueId() or "")
                                if luid:
                                    linked_uids.append(luid)
                    except Exception:
                        pass

                    enabled = True
                    try:
                        if hasattr(it, "GetClipEnabled"):
                            enabled = bool(it.GetClipEnabled())
                    except Exception:
                        pass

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
                        unique_id=uid,
                        clip_type=clip_type,
                        source_start_sec=src_start_sec,
                        source_end_sec=src_end_sec,
                        start_tc_sec=start_tc_sec,
                        clip_fps=clip_fps,
                        speed_pct=speed_pct,
                        pitch_correction=pitch_corr,
                        audio_volume_db=audio_vol_db,
                        linked_unique_ids=tuple(linked_uids),
                        enabled=enabled,
                    ))
                result[(t_type, t_idx)] = track_clips
        return result

    def render_clip_audio_wav(
        self,
        clip: ClipMeta,
        all_track_clips: Dict[Tuple[str, int], List[ClipMeta]],
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Renders a temporary WAV file of `clip`'s exact timeline span directly from DaVinci Resolve.
        Used for Compound Clips, Multicam, Nested Timelines, or speed-changed clips where no direct
        source File Path exists on disk.
        Caller is responsible for deleting the returned temp WAV path.
        """
        if progress_cb:
            progress_cb(f"Экспорт аудио из Resolve: {clip.item.GetName()}...")

        orig_page = self.resolve.GetCurrentPage()
        _, a_count = self.get_track_counts()
        orig_audio_enabled: Dict[int, bool] = {}
        for idx in range(1, a_count + 1):
            orig_audio_enabled[idx] = self.is_track_enabled("audio", idx)

        orig_fmt_codec = self.project.GetCurrentRenderFormatAndCodec() or {}

        # Determine which audio track(s) carry this clip's sound
        keep_audio_tracks: set[int] = set()
        if clip.track_type == "audio":
            keep_audio_tracks.add(clip.track_index)
        else:
            for (t_type, t_idx), clist in all_track_clips.items():
                if t_type == "audio":
                    for ac in clist:
                        if ac.unique_id and ac.unique_id in clip.linked_unique_ids:
                            keep_audio_tracks.add(t_idx)

        tmp_dir = tempfile.mkdtemp(prefix="dvr_sr_")
        custom_name = f"clip_audio_{uuid.uuid4().hex[:8]}"
        job_id = None

        try:
            if keep_audio_tracks and hasattr(self.timeline, "SetTrackEnable"):
                for idx in range(1, a_count + 1):
                    self.timeline.SetTrackEnable("audio", idx, idx in keep_audio_tracks)

            presets = self.project.GetRenderPresetList() or []
            if "Audio Only" in presets:
                self.project.LoadRenderPreset("Audio Only")

            self.project.SetCurrentRenderMode(1)  # 1 = Single clip
            render_settings = {
                "MarkIn": int(clip.start_frame),
                "MarkOut": max(int(clip.start_frame), int(clip.end_frame) - 1),
                "TargetDir": tmp_dir,
                "CustomName": custom_name,
                "UseUniqueFilenames": False,
                "ExportVideo": False,
                "ExportAudio": True,
                "AudioFormat": "wav",
                "AudioBitDepth": 16,
                "AudioSampleRate": 48000,
            }
            ok_settings = self.project.SetRenderSettings(render_settings)
            if not ok_settings:
                # Fallback minimal settings if bit depth/sample rate differs in preset
                ok_settings = self.project.SetRenderSettings({
                    "MarkIn": int(clip.start_frame),
                    "MarkOut": max(int(clip.start_frame), int(clip.end_frame) - 1),
                    "TargetDir": tmp_dir,
                    "CustomName": custom_name,
                    "ExportVideo": False,
                    "ExportAudio": True,
                    "AudioFormat": "wav",
                })
            if not ok_settings:
                raise RuntimeError("Resolve не принял настройки аудио-рендера.")

            job_id = self.project.AddRenderJob()
            if not job_id:
                raise RuntimeError("Не удалось создать задачу рендера аудио в DaVinci Resolve.")

            if not self.project.StartRendering(job_id):
                raise RuntimeError("Не удалось запустить рендер аудио в DaVinci Resolve.")

            while self.project.IsRenderingInProgress():
                time.sleep(0.15)

            status = self.project.GetRenderJobStatus(job_id) or {}
            if status.get("JobStatus") not in ("Complete", None):
                err = status.get("Error", status.get("JobStatus"))
                raise RuntimeError(f"Ошибка рендера аудио в Resolve: {err}")

            # Find generated wav file
            wav_files = [
                os.path.join(tmp_dir, fn)
                for fn in os.listdir(tmp_dir)
                if fn.lower().endswith((".wav", ".mov", ".mp4", ".flac", ".mp3"))
            ]
            if not wav_files:
                raise RuntimeError("Resolve завершил рендер, но файл аудио не создан.")
            return wav_files[0]

        finally:
            if job_id:
                try:
                    self.project.DeleteRenderJob(job_id)
                except Exception:
                    pass
            # Restore track states
            if hasattr(self.timeline, "SetTrackEnable"):
                for idx, was_on in orig_audio_enabled.items():
                    try:
                        self.timeline.SetTrackEnable("audio", idx, was_on)
                    except Exception:
                        pass
            # Restore format/codec
            fmt = orig_fmt_codec.get("format")
            codec = orig_fmt_codec.get("codec")
            if fmt and fmt != "unknown":
                try:
                    self.project.SetCurrentRenderFormatAndCodec(fmt, codec or "")
                except Exception:
                    pass
            # Restore original page (Edit/Cut/Fairlight, avoiding getting stuck on Deliver)
            target_page = orig_page if (orig_page and orig_page != "deliver") else "edit"
            if self.resolve.GetCurrentPage() != target_page:
                try:
                    time.sleep(0.1)
                    self.resolve.OpenPage(target_page)
                except Exception:
                    pass
