"""Почему кашель в конце клипа остаётся: аудио короче клипа.

Прямое чтение файла обрезается на длине файла, а клип длиннее.
Хвост клипа не попадает в анализ вообще -> всё, что там есть, не режется.
Сравниваем прямой файл и OTIO-разрешение.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from tests._tkstub import install as _install_tkstub
_install_tkstub()

from src.audio_loader import load_audio
from src.main import _pick_primary_timeline_track
from src.otio_audio import OTIOAudioResolver
from src.resolve_api import ResolveTimeline
from src.vad_engine import VAD_SAMPLE_RATE


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)

    print(f"{'клип':>9} {'длит клипа':>11} {'прямой файл':>12} {'OTIO':>8}  вывод")
    for clip in ref:
        clip_s = clip.duration / fps
        direct = 0.0
        try:
            clip_fps = clip.clip_fps if clip.clip_fps > 0 else fps
            frame_based = max(0.0, clip.source_start / clip_fps)
            if clip.source_start_sec is not None:
                tc_adj = max(0.0, float(clip.source_start_sec) - float(clip.start_tc_sec))
                start_sec = tc_adj if abs(tc_adj - frame_based) < 0.25 else frame_based
            else:
                start_sec = frame_based
            a = load_audio(clip.file_path, start_sec=start_sec, duration_sec=clip_s)
            direct = len(a) / VAD_SAMPLE_RATE
        except Exception as e:  # noqa: BLE001
            direct = -1.0

        otio_s = -1.0
        try:
            res = resolver.extract_clip_audio(clip)
            if res is not None:
                otio_s = len(res[0]) / VAD_SAMPLE_RATE
        except Exception:
            pass

        short = clip_s - direct
        note = ""
        if direct > 0 and short > 0.5:
            note = f"КОРОЧЕ на {short:.1f}s -> хвост не анализируется"
            if otio_s > direct + 0.5:
                note += f"; OTIO даёт {otio_s:.1f}s"
        print(f"{clip.start_frame/fps:9.2f} {clip_s:11.2f} {direct:12.2f} {otio_s:8.2f}  {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
