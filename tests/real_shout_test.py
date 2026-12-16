"""Честная проверка: берём НАСТОЯЩУЮ речь и делаем её громкой (крик).

Любой крик — это тот же голос, но громче. Если усилить реальный речевой
фрагмент в 6 раз и детектор его не тронет, значит крик тоже защищён.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.vad_engine import VADEngine, VAD_SAMPLE_RATE, WINDOW_SIZE
from tests.verify_cough_cut import load_wav, resample, SRC
from tests.shout_vs_cough import features


def main() -> int:
    audio, sr = load_wav(SRC)
    audio = resample(audio, sr, VAD_SAMPLE_RATE)

    # Берём участок нормальной речи (10-14 с) и участок с кашлем (17.2-18 с).
    speech = audio[int(10 * VAD_SAMPLE_RATE) : int(14 * VAD_SAMPLE_RATE)]
    cough = audio[int(17.15 * VAD_SAMPLE_RATE) : int(18.05 * VAD_SAMPLE_RATE)]

    base = float(np.sqrt(np.mean(speech**2)))
    print(f"уровень речи: {base:.4f}\n")

    engine = VADEngine(whisper_size="small")

    def check(name, sig, level):
        rms, flat, cent, low = features(sig)
        # ZCR так, как его считает движок — покадрово на том же окне.
        n = len(sig) // WINDOW_SIZE
        zcr = np.zeros(n, dtype=np.float32)
        for i in range(n):
            ch = sig[i * WINDOW_SIZE:(i + 1) * WINDOW_SIZE]
            zcr[i] = float(np.mean(np.diff(np.sign(ch)) != 0))
        bursts = engine._detect_cough_bursts(
            sig, rms, flat, cent, low, VAD_SAMPLE_RATE, speech_level=level, zcr=zcr
        )
        dur = sum(b.end - b.start for b in bursts) / VAD_SAMPLE_RATE
        peak_ratio = float(np.max(rms)) / level
        verdict = f"РЕЖЕТ {dur:.2f}s" if bursts else "оставляет"
        print(f"{name:<32} peak x{peak_ratio:4.1f}  flat={np.median(flat):.3f} "
              f"cent={np.median(cent):5.0f}  {verdict}")
        return bool(bursts)

    print("=== реальная речь, усиленная как крик ===")
    cut_any = False
    for gain in (1, 2, 4, 6, 10, 20):
        cut_any |= check(f"речь x{gain}", (speech * gain).astype(np.float32), base)

    print("\n=== реальный кашель (контроль) ===")
    cough_cut = check("кашель как есть", cough, base)
    for gain in (0.5, 1, 2):
        check(f"кашель x{gain}", (cough * gain).astype(np.float32), base)

    print()
    if cut_any:
        print("ИТОГ: КРИК РЕЖЕТСЯ — нужен новый признак")
    else:
        print("ИТОГ: крик защищён при любом усилении до 20x")
    print(f"кашель ловится: {cough_cut}")
    return 0 if not cut_any else 2


if __name__ == "__main__":
    raise SystemExit(main())
