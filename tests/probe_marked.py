"""Точечная акустика помеченных участков живого проекта: речь это или тишина."""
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
from src.vad_engine import WINDOW_SIZE, VAD_SAMPLE_RATE

TARGETS = [226.23, 244.37, 400.33, 403.17, 448.17, 518.93, 658.90]


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, clips)
    resolver = OTIOAudioResolver(rtl)

    origin_s = ref[0].start_frame / fps

    for clip in ref:
        audio, _ = _load_clip_audio(rtl, clip, clips, fps, resolver)
        if not len(audio):
            continue
        n = len(audio) // WINDOW_SIZE
        rms = np.array([float(np.sqrt(np.mean(audio[k * WINDOW_SIZE:(k + 1) * WINDOW_SIZE] ** 2)))
                        for k in range(n)])
        # В аудите времена печатались относительно первого клипа.
        base = clip.start_frame / fps
        for t_rel in TARGETS:
            t = t_rel + origin_s
            off = t - base
            if off < 0 or off > clip.duration / fps:
                continue
            k = min(n - 1, int(off * VAD_SAMPLE_RATE) // WINDOW_SIZE)
            around = rms[max(0, k - 40):k + 40]
            speech = np.percentile(rms, 75)
            print(f"{t:7.2f}s  rms={rms[k]:.4f}  вокруг медиана={np.median(around):.4f} "
                  f"макс={around.max():.4f}  | уровень речи p75={speech:.4f} "
                  f"-> {'ТИШИНА' if rms[k] < speech * 0.35 else 'есть звук'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
