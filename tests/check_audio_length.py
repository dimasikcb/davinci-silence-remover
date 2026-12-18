"""Совпадает ли загруженное аудио с длиной клипа.

Если аудио короче клипа, хвост клипа вообще не анализируется — и всё, что там
есть (кашель в конце), остаётся нетронутым.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from tests._tkstub import install as _install_tkstub
_install_tkstub()

from src.main import _load_clip_audio, _pick_primary_timeline_track
from src.otio_audio import OTIOAudioResolver
from src.resolve_api import ResolveTimeline
from src.vad_engine import VAD_SAMPLE_RATE


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)

    print(f"{'клип старт':>10} {'длина клипа':>12} {'длина аудио':>12} {'разница':>9}  вердикт")
    bad = 0
    for clip in ref:
        audio, meta = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        clip_s = clip.duration / fps
        audio_s = len(audio) / VAD_SAMPLE_RATE
        diff = audio_s - clip_s
        verdict = "ОК"
        if diff < -0.5:
            verdict = f"АУДИО КОРОЧЕ на {-diff:.1f}s — хвост не анализируется"
            bad += 1
        elif diff > 1.0:
            verdict = f"аудио длиннее на {diff:.1f}s (норма для скорости/ретайма)"
        print(f"{clip.start_frame/fps:10.2f} {clip_s:12.2f} {audio_s:12.2f} {diff:9.2f}  {verdict}")
        try:
            fp = clip.item.GetClipProperty("File Path") if clip.item else ""
            print(f"           файл: {fp}")
        except Exception:
            pass
    print(f"\nпроблемных клипов: {bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
