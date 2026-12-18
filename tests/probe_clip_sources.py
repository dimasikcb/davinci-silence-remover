"""Что за файлы стоят за клипами и какова их реальная длительность."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests._tkstub import install as _install_tkstub
_install_tkstub()

from src.main import _pick_primary_timeline_track
from src.resolve_api import ResolveTimeline


def probe(path: str) -> tuple[float, float]:
    try:
        import av
        with av.open(path) as c:
            if not c.streams.audio:
                return 0.0, 0.0
            st = c.streams.audio[0]
            dur = float(st.duration * st.time_base) if st.duration else 0.0
            return dur, float(st.sample_rate or 0)
    except Exception as e:  # noqa: BLE001
        return -1.0, 0.0


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)

    for clip in ref:
        print(f"\nклип {clip.start_frame/fps:.2f}s  длит {clip.duration/fps:.2f}s")
        print(f"  file_path: {clip.file_path or '(нет)'}")
        print(f"  speed_pct: {clip.speed_pct}")
        print(f"  source_start: {clip.source_start}  source_start_sec: {clip.source_start_sec}")
        print(f"  start_tc_sec: {clip.start_tc_sec}  clip_fps: {clip.clip_fps}")
        fp = clip.file_path
        if fp and os.path.isfile(fp):
            dur, sr = probe(fp)
            print(f"  ФАЙЛ: {dur:.2f}s @ {sr:.0f} Hz  ({os.path.getsize(fp)/1e6:.1f} MB)")
            print(f"  разница файл-клип: {dur - clip.duration/fps:+.2f}s")
            # Что занимает клип по времени: source_start .. source_start+dur*speed
            sp = (clip.speed_pct / 100.0) if clip.speed_pct else 1.0
            need = (clip.duration / fps) * sp
            print(f"  клипу нужно из файла: {need:.2f}s (при speed {sp:.2f})")
            if clip.source_start_sec is not None:
                tail = clip.source_start_sec + need
                print(f"  конец чтения: {tail:.2f}s  -> {'ЗА КОНЦОМ ФАЙЛА' if tail > dur + 0.5 else 'в пределах'}")
        else:
            print("  файла нет на диске")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
