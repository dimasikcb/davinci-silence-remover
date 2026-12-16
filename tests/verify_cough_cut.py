"""Проверка детектора кашля внутри настоящего VADEngine.

Загружает реальный файл с кашлем, прогоняет анализ и печатает,
попал ли кашель в интервалы, которые программа вырезает.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wave

import numpy as np

from src.vad_engine import VADEngine, VAD_SAMPLE_RATE, WINDOW_SIZE

SRC = r"C:\Users\admin\DaVinci Resolve Media\New Project 3\Audio Files\Voiceover\Timeline 1\Audio 1_001_2L4JD6.wav"

# Известные кашли в этом файле (по анализу энергии выше).
COUGHS = [(17.20, 18.00), (76.90, 77.90)]


def load_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path) as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
        width = w.getsampwidth()
    if width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        v = np.where(v >= (1 << 23), v - (1 << 24), v).astype(np.float32)
        return v / 8388608.0, sr
    v = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    return v / 32768.0, sr


def resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    """Простой линейный ресемпл до 16 кГц — столько ждёт движок."""
    if sr == target:
        return audio.astype(np.float32)
    n_out = int(round(len(audio) * target / sr))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def main() -> int:
    audio, sr = load_wav(SRC)
    audio = resample(audio, sr, VAD_SAMPLE_RATE)
    print(f"файл: {len(audio)/VAD_SAMPLE_RATE:.1f} с @ {VAD_SAMPLE_RATE} Гц")

    engine = VADEngine(whisper_size="small")
    print("модели грузятся...")

    for flag in (False, True):
        speech = engine.analyze_audio(
            audio,
            use_whisper=True,
            cut_coughs=flag,
            language="ru",
            progress_cb=lambda p, m: None,
        )
        # Интервалы, которые будут вырезаны — это всё, что НЕ речь.
        cut: list[tuple[float, float]] = []
        prev_end = 0
        for it in speech:
            if it.start > prev_end:
                cut.append((prev_end / VAD_SAMPLE_RATE, it.start / VAD_SAMPLE_RATE))
            prev_end = max(prev_end, it.end)
        if prev_end < len(audio):
            cut.append((prev_end / VAD_SAMPLE_RATE, len(audio) / VAD_SAMPLE_RATE))

        print(f"\n=== cut_coughs={flag} ===")
        print(f"интервалов речи: {len(speech)}, вырезается: {len(cut)} участков, "
              f"суммарно {sum(b-a for a,b in cut):.2f} с")
        for c0, c1 in COUGHS:
            hit = [ (a,b) for a,b in cut if a < c1 and b > c0 ]
            if hit:
                covered = sum(min(b, c1) - max(a, c0) for a, b in hit)
                total = c1 - c0
                print(f"  кашель {c0:.2f}-{c1:.2f}: ВЫРЕЗАН на {covered/total*100:.0f}%")
            else:
                print(f"  кашель {c0:.2f}-{c1:.2f}: ОСТАЛСЯ в речи")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
