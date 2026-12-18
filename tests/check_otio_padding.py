"""Действительно ли OTIO даёт реальный звук в хвосте, или добивает нулями."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from tests._tkstub import install as _install_tkstub
_install_tkstub()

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

    for clip in ref:
        res = resolver.extract_clip_audio(clip)
        if res is None:
            print(f"клип {clip.start_frame/fps:.2f}: OTIO нет")
            continue
        audio, speed = res
        total = len(audio) / VAD_SAMPLE_RATE
        # Где кончается реальный звук
        nz = np.flatnonzero(np.abs(audio) > 1e-4)
        last = (nz[-1] / VAD_SAMPLE_RATE) if len(nz) else 0.0
        silent_ratio = float(np.mean(np.abs(audio) <= 1e-4))
        print(f"клип {clip.start_frame/fps:8.2f} длит {clip.duration/fps:7.2f}s: "
              f"OTIO {total:7.2f}s, звук до {last:7.2f}s, "
              f"доля тишины {silent_ratio*100:5.1f}%")
        if last < total - 1.0:
            print(f"    хвост {last:.2f}..{total:.2f}s — ПУСТО (нули)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
