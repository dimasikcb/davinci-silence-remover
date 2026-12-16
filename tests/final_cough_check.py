"""Финальная проверка: кашель вырезается через тот метод, который зовёт программа.

get_silence_timeline_ranges возвращает интервалы НА ТАЙМЛАЙНЕ (кадры),
которые потом удаляются. Проверяем, что кадры кашля в них попали.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.vad_engine import VADEngine, VAD_SAMPLE_RATE
from tests.verify_cough_cut import COUGHS, load_wav, resample, SRC

FPS = 30.0
TL_START = 108000  # 01:00:00:00 при 30 fps


def main() -> int:
    audio, sr = load_wav(SRC)
    audio = resample(audio, sr, VAD_SAMPLE_RATE)
    duration_frames = int(round(len(audio) / VAD_SAMPLE_RATE * FPS))

    engine = VADEngine(whisper_size="small")
    print("прогон через get_silence_timeline_ranges...\n")

    for flag in (False, True):
        ranges = engine.get_silence_timeline_ranges(
            audio=audio,
            clip_tl_start=TL_START,
            clip_duration=duration_frames,
            fps=FPS,
            use_whisper=True,
            cut_coughs=flag,
            language="ru",
        )
        print(f"=== cut_coughs={flag}: {len(ranges)} интервалов на удаление, "
              f"{sum(r.end - r.start for r in ranges) / FPS:.2f} с ===")
        for c0, c1 in COUGHS:
            # Кашель в кадрах таймлайна (относительно начала клипа + старт).
            f0 = TL_START + int(round(c0 * FPS))
            f1 = TL_START + int(round(c1 * FPS))
            covered = sum(
                max(0, min(r.end, f1) - max(r.start, f0)) for r in ranges
            )
            total = f1 - f0
            pct = covered / total * 100 if total else 0
            print(f"   кашель {c0:.2f}-{c1:.2f}: покрыто {pct:5.1f}% ({covered} из {total} кадров)")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
