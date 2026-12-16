"""Проверка риска: режет ли детектор КРИК.

Синтезирует два сигнала одинаковой громкости:
  - крик: гармонический, основной тон + обертоны (так устроен голос)
  - кашель: шумовой взрыв (так устроен кашель)
Оба в 6 раз громче «речи». Если детектор ловит только второй — крик защищён.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.vad_engine import VADEngine, VAD_SAMPLE_RATE, WINDOW_SIZE

SR = VAD_SAMPLE_RATE


def speech_like(seconds: float, level: float, f0: float = 130.0) -> np.ndarray:
    """Гармонический сигнал с формантной окраской — модель голоса."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n, dtype=np.float32)
    for k, amp in ((1, 1.0), (2, 0.6), (3, 0.4), (4, 0.25), (5, 0.15)):
        sig += amp * np.sin(2 * np.pi * f0 * k * t + k * 0.7)
    # Плавная огибающая слогов
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3.5 * t) ** 2
    sig *= env
    return (sig / np.max(np.abs(sig)) * level).astype(np.float32)


def shout(seconds: float, level: float, f0: float = 320.0) -> np.ndarray:
    """КРИК: тот же гармонический голос, но выше тон и сильно громче.

    Форманты сдвинуты вверх (как при крике), но гармоническая структура
    сохраняется — это принципиальное отличие от кашля.
    """
    n = int(seconds * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n, dtype=np.float32)
    for k, amp in ((1, 1.0), (2, 0.7), (3, 0.5), (4, 0.35), (5, 0.2), (6, 0.1)):
        sig += amp * np.sin(2 * np.pi * f0 * k * t + k * 1.1)
    env = np.minimum(1.0, np.minimum(t / 0.03, (seconds - t) / 0.06))
    sig *= np.clip(env, 0, 1)
    return (sig / np.max(np.abs(sig)) * level).astype(np.float32)


def cough(seconds: float, level: float) -> np.ndarray:
    """КАШЕЛЬ: широкополосный шумовой взрыв с резкой атакой."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, n).astype(np.float32)
    # Полосовой окрас: кашель шумный, но с энергией выше речевой
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spec *= (freqs > 200) * (freqs < 6000) * (1.0 / (1.0 + np.abs(freqs - 1200) / 1800))
    noise = np.fft.irfft(spec, n).astype(np.float32)
    env = np.minimum(1.0, np.minimum(t / 0.005, (seconds - t) / 0.08))
    noise *= np.clip(env, 0, 1)
    return (noise / np.max(np.abs(noise)) * level).astype(np.float32)


def features(audio):
    n = len(audio) // WINDOW_SIZE
    rms = np.zeros(n, np.float32)
    flat = np.zeros(n, np.float32)
    cent = np.zeros(n, np.float32)
    low = np.zeros(n, np.float32)
    hann = np.hanning(WINDOW_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / SR)
    keep = freqs >= 80.0
    fv = freqs[keep]
    lowk = fv < 800.0
    for i in range(n):
        ch = audio[i * WINDOW_SIZE : (i + 1) * WINDOW_SIZE]
        rms[i] = float(np.sqrt(np.mean(ch * ch)))
        spec = np.abs(np.fft.rfft(ch * hann))[keep]
        p = spec * spec + 1e-12
        mag = np.maximum(spec, 1e-12)
        flat[i] = float(np.exp(np.mean(np.log(mag))) / (np.mean(mag) + 1e-12))
        cent[i] = float((fv * p).sum() / p.sum())
        low[i] = float(p[lowk].sum() / p.sum())
    return rms, flat, cent, low


def main() -> int:
    level = 0.08  # типичный уровень речи
    engine = VADEngine(whisper_size="small")

    print(f"уровень речи: {level:.3f}\n")
    print(f"{'сигнал':<28} {'rms':>7} {'flat':>6} {'cent':>6} {'low':>5}  вердикт")
    print("-" * 76)

    cases = [
        ("речь обычная", speech_like(1.0, level)),
        ("КРИК 6x (короткий)", shout(0.25, level * 6)),
        ("КРИК 6x (длинный)", shout(1.5, level * 6)),
        ("КРИК 10x", shout(0.5, level * 10)),
        ("крик с F0=200", shout(0.5, level * 6, f0=200)),
        ("крик с F0=500", shout(0.5, level * 6, f0=500)),
        ("КАШЕЛЬ 6x", cough(0.25, level * 6)),
    ]

    for name, sig in cases:
        rms, flat, cent, low = features(sig)
        bursts = engine._detect_cough_bursts(
            sig, rms, flat, cent, low, SR, speech_level=level
        )
        dur = sum(b.end - b.start for b in bursts) / SR
        verdict = f"РЕЖЕТ {dur:.2f}s" if bursts else "оставляет"
        print(
            f"{name:<28} {np.median(rms):7.3f} {np.median(flat):6.3f} "
            f"{np.median(cent):6.0f} {np.median(low):5.2f}  {verdict}"
        )

    print("\nпояснение: детектор режет только если flat>0.14, cent>600, low<0.86 "
          "при громкости >3x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
