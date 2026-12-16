"""Точная регрессия: сравнивает маски вырезания по кадрам, а не по склеенным интервалам.

Склеенные интервалы врут: участок 70-78 с может быть склейкой тишины и кашля,
и его середина попадает в речь, хотя реальный прирост — только кашель.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.vad_engine import VADEngine, VAD_SAMPLE_RATE, WINDOW_SIZE
from tests.verify_cough_cut import COUGHS, load_wav, resample, SRC


def speech_mask(speech_ranges, n_frames: int) -> np.ndarray:
    mask = np.zeros(n_frames, dtype=bool)
    for it in speech_ranges:
        f0 = max(0, it.start // WINDOW_SIZE)
        f1 = min(n_frames, (it.end + WINDOW_SIZE - 1) // WINDOW_SIZE)
        mask[f0:f1] = True
    return mask


def main() -> int:
    audio, sr = load_wav(SRC)
    audio = resample(audio, sr, VAD_SAMPLE_RATE)
    n_frames = len(audio) // WINDOW_SIZE

    engine = VADEngine(whisper_size="small")
    print("анализ без фильтра кашля...")
    off = speech_mask(engine.analyze_audio(audio, use_whisper=True, cut_coughs=False), n_frames)
    print("анализ с фильтром кашля...")
    on = speech_mask(engine.analyze_audio(audio, use_whisper=True, cut_coughs=True), n_frames)

    # Кадры, которые фильтр перевёл из речи в вырезаемое.
    newly_removed = off & ~on
    idx = np.flatnonzero(newly_removed)
    print(f"\nкадров дополнительно вырезано: {len(idx)} "
          f"({len(idx) * WINDOW_SIZE / VAD_SAMPLE_RATE:.2f} с)")

    if len(idx) == 0:
        print("фильтр ничего не изменил")
        return 0

    # Группируем в участки
    groups = [[int(idx[0])]]
    for j in idx[1:]:
        if j - groups[-1][-1] <= 3:
            groups[-1].append(int(j))
        else:
            groups.append([int(j)])

    ok = True
    for g in groups:
        t0 = g[0] * WINDOW_SIZE / VAD_SAMPLE_RATE
        t1 = (g[-1] + 1) * WINDOW_SIZE / VAD_SAMPLE_RATE
        near = any(t1 >= c0 - 0.30 and t0 <= c1 + 0.30 for c0, c1 in COUGHS)
        if not near:
            ok = False
        print(f"  {t0:7.2f}-{t1:7.2f} с ({t1-t0:.2f} с)  {'кашель' if near else '!!! РЕЧЬ !!!'}")

    print()
    print("ИТОГ:", "всё вырезанное — кашель" if ok else "ВНИМАНИЕ: задето место вне кашля")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
