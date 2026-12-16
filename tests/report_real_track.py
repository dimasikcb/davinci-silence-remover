"""Полный прогон по дорожке пользователя: что программа вырежет и почему.

Собирает все клипы дорожки в одну дорожку времени, анализирует каждый
и печатает итог. Ничего не меняет — только отчёт.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.main import _load_clip_audio, _pick_primary_timeline_track
from src.otio_audio import OTIOAudioResolver
from src.resolve_api import ResolveTimeline
from src.vad_engine import VADEngine, VAD_SAMPLE_RATE


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    engine = VADEngine(whisper_size="small")

    total_cut_frames = 0
    total_frames = 0
    per_clip = []

    for idx, clip in enumerate(ref):
        audio, scale = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < 512:
            per_clip.append((clip.start_frame / fps, clip.duration / fps, 0.0, "нет аудио"))
            continue
        ranges = engine.get_silence_timeline_ranges(
            audio=audio,
            clip_tl_start=clip.start_frame,
            clip_duration=clip.duration,
            fps=fps,
            use_whisper=True,
            cut_coughs=True,
            language="ru",
        )
        cut = sum(r.end - r.start for r in ranges)
        total_cut_frames += cut
        total_frames += clip.duration
        per_clip.append(
            (
                clip.start_frame / fps,
                clip.duration / fps,
                cut / fps,
                f"{len(audio)/VAD_SAMPLE_RATE:.2f}s audio",
            )
        )
        if (idx + 1) % 50 == 0:
            print(f"  обработано {idx+1}/{len(ref)}...")

    print(f"\nклипов: {len(ref)}, всего {total_frames/fps:.1f} с")
    print(f"будет вырезано: {total_cut_frames/fps:.1f} с ({total_cut_frames/total_frames*100:.0f}%)")

    print("\n=== фрагменты, где режется больше 40% ===")
    shown = 0
    for start_s, dur_s, cut_s, note in per_clip:
        if dur_s > 0 and cut_s / dur_s > 0.4 and shown < 25:
            print(f"  {start_s:7.2f}s  длина {dur_s:5.2f}s  режется {cut_s:5.2f}s ({cut_s/dur_s*100:3.0f}%)  {note}")
            shown += 1
    if shown == 0:
        print("  (нет)")

    print("\n=== фрагменты, где не режется ничего ===")
    zeros = [p for p in per_clip if p[2] == 0.0]
    print(f"  {len(zeros)} шт.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
