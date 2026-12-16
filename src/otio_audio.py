"""
otio_audio.py - Silent background audio reconstructor via DaVinci Resolve OTIO export.
Reads audio directly from the original .wav / .mp4 files already saved on disk
(including deeply nested Compound Clips and retimed clips), avoiding any Resolve
Deliver-page switching or rendering.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.audio_loader import TARGET_SAMPLE_RATE, load_audio
from src.resolve_api import ClipMeta, ResolveTimeline


def _normalize_target_url(url: str) -> str:
    if not url:
        return ""
    if url.startswith("file://"):
        parsed = urllib.parse.urlparse(url)
        path = urllib.parse.unquote(parsed.path)
        if len(path) >= 3 and path[0] == "/" and path[2] == ":":
            path = path[1:]
        return os.path.normpath(path)
    return os.path.normpath(url)


def _node_time_scalar(node: dict) -> float:
    scalar = 1.0
    for eff in node.get("effects") or []:
        if "LinearTimeWarp" in str(eff.get("OTIO_SCHEMA", "")):
            try:
                scalar *= float(eff.get("time_scalar", 1.0))
            except (TypeError, ValueError):
                pass
    return scalar


def _rt_to_sec(rt: Optional[dict], default_rate: float = 30.0) -> float:
    if not rt:
        return 0.0
    rate = float(rt.get("rate") or default_rate)
    val = float(rt.get("value") or 0.0)
    return val / rate if rate > 0 else 0.0


def _resample_speed(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resamples 1D audio array to `target_len` samples to match LinearTimeWarp."""
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if len(audio) == 0:
        return np.zeros(target_len, dtype=np.float32)
    if len(audio) == target_len:
        return audio
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class OTIOAudioResolver:
    """
    Exports active timeline structure to OTIO once in background (without touching
    Resolve's UI/Deliver page) and decodes any timeline clip directly from disk files.
    """

    def __init__(self, rtl: ResolveTimeline):
        self.rtl = rtl
        self.fps = rtl.fps
        self._otio_data: Optional[dict] = None
        self._tracks_by_key: Dict[Tuple[str, int], List[Tuple[float, float, dict]]] = {}
        self._file_cache: Dict[str, np.ndarray] = {}

    def _ensure_otio_loaded(self) -> bool:
        if self._otio_data is not None:
            return True

        export_type = getattr(self.rtl.resolve, "EXPORT_OTIO", None)
        if export_type is None:
            return False

        tmp_dir = tempfile.mkdtemp(prefix="dvr_otio_")
        out_path = os.path.join(tmp_dir, "timeline.otio")
        try:
            ok = self.rtl.timeline.Export(out_path, export_type)
            if not ok or not os.path.isfile(out_path):
                return False
            with open(out_path, "r", encoding="utf-8") as f:
                self._otio_data = json.load(f)
            self._index_top_tracks()
            return True
        except Exception:
            return False
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _index_top_tracks(self) -> None:
        self._tracks_by_key.clear()
        if not self._otio_data:
            return

        global_start = self._otio_data.get("global_start_time")
        tl_start_sec = _rt_to_sec(global_start, self.fps) if global_start else (self.rtl.start_frame / self.fps)

        tracks_stack = self._otio_data.get("tracks") or {}
        v_counter = 0
        a_counter = 0

        for tr in tracks_stack.get("children") or []:
            if "Track" not in str(tr.get("OTIO_SCHEMA", "")):
                continue
            t_name = str(tr.get("name", ""))
            kind = str(tr.get("kind", "")).lower()

            if kind == "audio" or t_name.lower().startswith("audio"):
                a_counter += 1
                try:
                    t_idx = int(t_name.split()[-1])
                except Exception:
                    t_idx = a_counter
                key = ("audio", t_idx)
            elif kind == "video" or t_name.lower().startswith("video"):
                v_counter += 1
                try:
                    t_idx = int(t_name.split()[-1])
                except Exception:
                    t_idx = v_counter
                key = ("video", t_idx)
            else:
                continue

            entries: List[Tuple[float, float, dict]] = []
            cursor_sec = tl_start_sec
            for ch in tr.get("children") or []:
                schema = str(ch.get("OTIO_SCHEMA", ""))
                if schema.startswith("Transition"):
                    continue
                sr = ch.get("source_range")
                dur_sec = _rt_to_sec((sr or {}).get("duration"), self.fps)
                if dur_sec <= 0:
                    continue
                end_sec = cursor_sec + dur_sec
                if not schema.startswith("Gap"):
                    entries.append((cursor_sec, end_sec, ch))
                cursor_sec = end_sec

            self._tracks_by_key[key] = entries

    def _read_disk_slice(self, file_path: str, start_sec: float, dur_sec: float) -> Optional[np.ndarray]:
        if not file_path or not os.path.isfile(file_path):
            return None

        start_sec = max(0.0, float(start_sec))
        target_samples = max(0, int(round(dur_sec * TARGET_SAMPLE_RATE)))
        if target_samples == 0:
            return np.zeros(0, dtype=np.float32)

        # Cache full decoded audio for WAV / reasonably sized audio files (< 60 MB) for instant nested slicing
        if file_path in self._file_cache:
            full = self._file_cache[file_path]
        elif file_path.lower().endswith((".wav", ".flac", ".ogg", ".mp3", ".m4a")) or os.path.getsize(file_path) < 60 * 1024 * 1024:
            try:
                full = load_audio(file_path, start_sec=0.0, duration_sec=None, target_sr=TARGET_SAMPLE_RATE)
                self._file_cache[file_path] = full
            except Exception:
                return None
        else:
            try:
                seg = load_audio(file_path, start_sec=start_sec, duration_sec=dur_sec, target_sr=TARGET_SAMPLE_RATE)
                if len(seg) < target_samples:
                    seg = np.pad(seg, (0, target_samples - len(seg)))
                return seg[:target_samples]
            except Exception:
                return None

        s0 = int(round(start_sec * TARGET_SAMPLE_RATE))
        s1 = s0 + target_samples
        if s0 >= len(full):
            return np.zeros(target_samples, dtype=np.float32)
        seg = full[s0:s1]
        if len(seg) < target_samples:
            seg = np.pad(seg, (0, target_samples - len(seg)))
        return seg.astype(np.float32, copy=False)

    def _decode_node(
        self,
        node: dict,
        req_local_start_sec: Optional[float] = None,
        req_local_dur_sec: Optional[float] = None,
        apply_top_timewarp: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Recursively extracts 16 kHz mono audio from an OTIO Clip, Stack (Compound Clip), or Gap.
        If `apply_top_timewarp` is False, returns natural 1.0x pre-warp audio for cleaner AI analysis.
        """
        schema = str(node.get("OTIO_SCHEMA", ""))
        if schema.startswith("Gap"):
            dur_sec = req_local_dur_sec if req_local_dur_sec is not None else _rt_to_sec(
                (node.get("source_range") or {}).get("duration"), self.fps
            )
            return np.zeros(max(0, int(round(dur_sec * TARGET_SAMPLE_RATE))), dtype=np.float32)

        sr = node.get("source_range") or {}
        sr_start_sec = _rt_to_sec(sr.get("start_time"), self.fps) if sr else 0.0
        sr_dur_sec = _rt_to_sec(sr.get("duration"), self.fps) if sr else 0.0
        scalar = _node_time_scalar(node)

        if abs(scalar) < 1e-4:
            # Freeze frame
            dur_sec = req_local_dur_sec if req_local_dur_sec is not None else sr_dur_sec
            return np.zeros(max(0, int(round(dur_sec * TARGET_SAMPLE_RATE))), dtype=np.float32)

        if schema.startswith("Clip"):
            mr_key = node.get("active_media_reference_key", "DEFAULT_MEDIA")
            mr = (node.get("media_references") or {}).get(mr_key) or node.get("media_reference") or {}
            url = _normalize_target_url(str(mr.get("target_url", "")))
            if not url or not os.path.isfile(url):
                return None

            avail = mr.get("available_range")
            avail_start_sec = _rt_to_sec(avail.get("start_time"), self.fps) if avail else 0.0

            base_start = sr_start_sec - avail_start_sec
            if req_local_start_sec is not None:
                base_start += req_local_start_sec * scalar
            tl_dur = req_local_dur_sec if req_local_dur_sec is not None else sr_dur_sec
            src_dur = tl_dur * scalar

            raw = self._read_disk_slice(url, base_start, src_dur)
            if raw is None:
                return None
            if apply_top_timewarp and abs(scalar - 1.0) >= 1e-4:
                return _resample_speed(raw, max(0, int(round(tl_dur * TARGET_SAMPLE_RATE))))
            return raw

        if schema.startswith("Stack"):
            # Compound Clip / Nested Timeline
            if req_local_start_sec is None:
                win_start = sr_start_sec
                tl_dur = sr_dur_sec
            else:
                win_start = sr_start_sec + req_local_start_sec * scalar
                tl_dur = req_local_dur_sec if req_local_dur_sec is not None else sr_dur_sec

            src_dur = tl_dur * scalar
            win_end = win_start + src_dur
            buf_len = max(0, int(round(src_dur * TARGET_SAMPLE_RATE)))
            if buf_len == 0:
                return np.zeros(0, dtype=np.float32)

            tracks = [
                ch for ch in (node.get("children") or [])
                if "Track" in str(ch.get("OTIO_SCHEMA", ""))
            ]
            audio_tracks = [
                t for t in tracks
                if str(t.get("kind", "")).lower() == "audio" or str(t.get("name", "")).lower().startswith("audio")
            ]
            target_tracks = audio_tracks if audio_tracks else tracks
            if not target_tracks:
                return np.zeros(buf_len, dtype=np.float32)

            mixed = np.zeros(buf_len, dtype=np.float32)
            decoded_any = False

            for tr in target_tracks:
                if tr.get("enabled") is False:
                    continue
                cursor = 0.0
                for ch in tr.get("children") or []:
                    ch_schema = str(ch.get("OTIO_SCHEMA", ""))
                    if ch_schema.startswith("Transition"):
                        continue
                    ch_sr = ch.get("source_range") or {}
                    ch_dur = _rt_to_sec(ch_sr.get("duration"), self.fps)
                    if ch_dur <= 0:
                        continue
                    ch_start = cursor
                    ch_end = cursor + ch_dur
                    cursor = ch_end

                    if ch_end <= win_start:
                        continue
                    if ch_start >= win_end:
                        break
                    if ch_schema.startswith("Gap") or ch.get("enabled") is False:
                        continue

                    ov_start = max(win_start, ch_start)
                    ov_end = min(win_end, ch_end)
                    ov_dur = ov_end - ov_start
                    if ov_dur <= 0:
                        continue

                    seg = self._decode_node(
                        ch,
                        req_local_start_sec=ov_start - ch_start,
                        req_local_dur_sec=ov_dur,
                        apply_top_timewarp=True,
                    )
                    if seg is None:
                        return None
                    decoded_any = True

                    dst_s = int(round((ov_start - win_start) * TARGET_SAMPLE_RATE))
                    dst_e = min(buf_len, dst_s + len(seg))
                    if dst_e > dst_s:
                        mixed[dst_s:dst_e] += seg[: dst_e - dst_s]

            if not decoded_any and len(audio_tracks) > 0:
                # Could be all gaps (silence) inside the requested window
                pass

            mixed = np.clip(mixed, -1.0, 1.0)
            if apply_top_timewarp and abs(scalar - 1.0) >= 1e-4:
                return _resample_speed(mixed, max(0, int(round(tl_dur * TARGET_SAMPLE_RATE))))
            return mixed

        return None

    def extract_clip_audio(self, clip: ClipMeta) -> Optional[Tuple[np.ndarray, float]]:
        """
        Extracts 16 kHz natural-speed (1.0x) audio for `clip` directly from saved disk files
        via Resolve OTIO metadata.
        Returns `(audio_1x, time_scalar)` or `None` if unavailable.
        """
        if not self._ensure_otio_loaded():
            return None

        entries = self._tracks_by_key.get((clip.track_type, clip.track_index))
        if not entries and clip.track_type == "video":
            # Look for linked audio track entry at same timeline span
            for (tt, _ti), cand_entries in self._tracks_by_key.items():
                if tt == "audio":
                    entries = cand_entries
                    break
        if not entries:
            return None

        clip_start_sec = clip.start_frame / self.fps
        clip_end_sec = clip.end_frame / self.fps

        best_node: Optional[dict] = None
        best_overlap = 0.0
        for s_sec, e_sec, node in entries:
            ov = min(clip_end_sec, e_sec) - max(clip_start_sec, s_sec)
            if ov > best_overlap:
                best_overlap = ov
                best_node = node

        if best_node is None or best_overlap <= 0.0:
            return None

        scalar = _node_time_scalar(best_node)
        audio = self._decode_node(best_node, apply_top_timewarp=False)
        if audio is None:
            return None
        return audio, (scalar if scalar > 0 else 1.0)
