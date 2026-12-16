"""Проверка на реальном таймлайне пользователя.

Читает текущий таймлайн, достаёт аудио (в т.ч. Compound Clip через OTIO)
и показывает, что программа видит: сколько речи, что вырежет.
Ничего не меняет.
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
    print(f"таймлайн: fps={fps}")

    all_clips = rtl.get_all_clips()
    for key, clips in all_clips.items():
        if clips:
            print(f"  дорожка {key}: {len(clips)} клипов")

    ref = _pick_primary_timeline_track(rtl, all_clips)
    if not ref:
        print("нет клипов")
        return 1

    print(f"\nопорная дорожка: {len(ref)} клипов, первый из {len(ref)}")
    resolver = OTIOAudioResolver(rtl)

    # Берём только первый элемент: нужно понять, читается ли звук вообще.
    clip = ref[0]
    print(f"клип: file={clip.file_path!r} dur={clip.duration} type={clip.clip_type!r}")

    audio, scale = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
    print(f"аудио: {len(audio)/VAD_SAMPLE_RATE:.2f} с @ {VAD_SAMPLE_RATE} Гц, speed={scale}")
    if len(audio) == 0:
        print("!!! аудио пустое — источник не читается")
        return 2

    rms = float(np.sqrt(np.mean(audio**2)))
    print(f"rms={rms:.4f} peak={float(np.max(np.abs(audio))):.3f}")

    engine = VADEngine(whisper_size="small")
    ranges = engine.get_silence_timeline_ranges(
        audio=audio,
        clip_tl_start=clip.start_frame,
        clip_duration=clip.duration,
        fps=fps,
        use_whisper=True,
        cut_coughs=True,
        language="ru",
    )
    cut = sum(r.end - r.start for r in ranges) / fps
    total = clip.duration / fps
    print(f"\nна удаление: {len(ranges)} интервалов, {cut:.2f} с из {total:.2f} с "
          f"({cut/total*100:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
