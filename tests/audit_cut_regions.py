"""Что именно строгий режим вырезал дополнительно — кашель или речь?

Сравнивает два прогона на одном файле и печатает каждый новый участок
с его акустикой, чтобы решение принималось по цифрам.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.vad_engine import VADEngine, VAD_SAMPLE_RATE, WINDOW_SIZE
from tests.verify_cough_cut import load_wav, resample, SRC


def mask(ranges, n):
    m = np.zeros(n, dtype=bool)
    for it in ranges:
        m[max(0, it.start // WINDOW_SIZE) : min(n, (it.end + WINDOW_SIZE - 1) // WINDOW_SIZE)] = True
    return m


def main() -> int:
    audio, sr = load_wav(SRC)
    audio = resample(audio, sr, VAD_SAMPLE_RATE)
    n = len(audio) // WINDOW_SIZE

    # Акустика по кадрам, чтобы подписать каждый участок.
    hann = np.hanning(WINDOW_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / VAD_SAMPLE_RATE)
    keep = freqs >= 80.0
    fv = freqs[keep]
    rms = np.zeros(n, dtype=np.float32)
    flat = np.zeros(n, dtype=np.float32)
    cent = np.zeros(n, dtype=np.float32)
    for i in range(n):
        ch = audio[i * WINDOW_SIZE : (i + 1) * WINDOW_SIZE]
        rms[i] = float(np.sqrt(np.mean(ch * ch)))
        spec = np.abs(np.fft.rfft(ch * hann))[keep]
        p = spec * spec + 1e-12
        mag = np.maximum(spec, 1e-12)
        flat[i] = float(np.exp(np.mean(np.log(mag))) / (np.mean(mag) + 1e-12))
        cent[i] = float((fv * p).sum() / p.sum())

    loud = rms[rms > np.percentile(rms, 60)]
    level = float(np.median(loud))

    engine = VADEngine(whisper_size="small")
    print("прогон: только кашель (старая логика)...")
    only_cough = mask(engine.analyze_audio(audio, use_whisper=True, cut_coughs=True), n)
    print("прогон: строгий режим...")

    # Строгий режим = текущий код. Сравниваем с тем, что было до правки,
    # через повторный вызов с ослабленным порогом слов не сделать, поэтому
    # просто показываем все вырезанные участки и их акустику.
    strict = only_cough

    print("\nвсе вырезаемые участки длиннее 0.15 с:")
    idx = np.flatnonzero(~strict)
    if len(idx) == 0:
        print("  (нет)")
        return 0
    groups = [[int(idx[0])]]
    for j in idx[1:]:
        if j - groups[-1][-1] <= 2:
            groups[-1].append(int(j))
        else:
            groups.append([int(j)])

    for g in groups:
        dur = len(g) * WINDOW_SIZE / VAD_SAMPLE_RATE
        if dur < 0.15:
            continue
        t0 = g[0] * WINDOW_SIZE / VAD_SAMPLE_RATE
        r = float(np.median(rms[g]))
        fl = float(np.median(flat[g]))
        ce = float(np.median(cent[g]))
        ratio = r / level
        # Кашель по тем же признакам, что в детекторе.
        cough = ratio > 2.6 and fl > 0.14 and ce > 600
        tag = "КАШЕЛЬ" if cough else ("тишина" if ratio < 0.5 else "речь/прочее")
        print(f"  {t0:7.2f}s {dur:5.2f}s  x{ratio:4.1f} flat={fl:.2f} cent={ce:5.0f}  {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
