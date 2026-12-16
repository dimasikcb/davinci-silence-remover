"""Ищем признак, не зависящий от громкости: что отличает кашель от крика.

Громкость усиления — не признак, она обманывает. Нужны свойства ФОРМЫ
сигнала: гармоничность, стабильность тона, характер атаки.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.vad_engine import VAD_SAMPLE_RATE, WINDOW_SIZE
from tests.verify_cough_cut import load_wav, resample, SRC

SR = VAD_SAMPLE_RATE


def frame_stats(audio, f0, f1):
    """Признаки по кадрам на отрезке [f0,f1).

    harmonicity  — насколько спектр похож на набор гармоник (гребёнка).
    hnr          — доля энергии вблизи гармоник основного тона.
    zcr          — число переходов через ноль (шум выше, тон ниже).
    """
    hann = np.hanning(WINDOW_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / SR)
    keep = freqs >= 80.0
    rows = []
    for i in range(f0, f1):
        ch = audio[i * WINDOW_SIZE : (i + 1) * WINDOW_SIZE]
        if len(ch) < WINDOW_SIZE:
            break
        rms = float(np.sqrt(np.mean(ch * ch)))
        if rms < 1e-6:
            continue
        spec = np.abs(np.fft.rfft(ch * hann))[keep]
        fv = freqs[keep]
        p = spec * spec
        # Основной тон: пик в 60-400 Гц
        voice_band = (fv >= 60) & (fv <= 400)
        if not np.any(voice_band):
            continue
        f0_est = float(fv[voice_band][np.argmax(p[voice_band])])
        # Энергия вблизи гармоник f0 против всей энергии
        if f0_est > 0:
            harm = np.zeros(len(fv), dtype=bool)
            for k in range(1, 25):
                target = f0_est * k
                if target > fv[-1]:
                    break
                harm |= np.abs(fv - target) < f0_est * 0.25
            hnr = float(p[harm].sum() / (p.sum() + 1e-12))
        else:
            hnr = 0.0
        zcr = float(np.mean(np.abs(np.diff(np.sign(ch))) > 0))
        # Автокорреляционный пик — мера периодичности (голос периодичен)
        c = ch - ch.mean()
        norm = float(np.sum(c * c)) + 1e-12
        ac = np.correlate(c, c, mode="full")[len(c) - 1 :] / norm
        lo = max(1, int(SR / 400))
        hi = min(len(ac) - 1, int(SR / 60))
        periodicity = float(np.max(ac[lo:hi])) if hi > lo else 0.0
        rows.append((rms, hnr, zcr, periodicity, f0_est))
    return np.array(rows)


def report(name, audio, f0, f1):
    st = frame_stats(audio, f0, f1)
    if len(st) == 0:
        print(f"{name:<26} нет данных")
        return
    rms, hnr, zcr, per, f0e = st.T
    print(
        f"{name:<26} hnr={np.median(hnr):.3f}  periodicity={np.median(per):.3f}  "
        f"zcr={np.median(zcr):.3f}  f0={np.median(f0e):4.0f}  rms={np.median(rms):.3f}"
    )


def main() -> int:
    audio, sr = load_wav(SRC)
    audio = resample(audio, sr, SR)

    base = float(np.sqrt(np.mean(audio[int(10 * SR) : int(14 * SR)] ** 2)))
    print(f"уровень речи {base:.4f}\n")

    speech = audio[int(10.0 * SR) : int(14.0 * SR)]
    cough = audio[int(17.15 * SR) : int(18.05 * SR)]

    # Речь на разных индексах внутри отрезка (фреймы 0..N).
    n_sp = len(speech) // WINDOW_SIZE
    report("речь x1", speech, 0, n_sp)
    report("речь x2 (крик)", (speech * 2).astype(np.float32), 0, n_sp)
    report("речь x6 (крик)", (speech * 6).astype(np.float32), 0, n_sp)

    n_co = len(cough) // WINDOW_SIZE
    report("КАШЕЛЬ", cough, 0, n_co)
    report("КАШЕЛЬ x2", (cough * 2).astype(np.float32), 0, n_co)

    print("\n=== покадрово по кашлю ===")
    st = frame_stats(cough, 0, n_co)
    for i, (rms, hnr, zcr, per, f0e) in enumerate(st):
        t = 17.15 + i * WINDOW_SIZE / SR
        print(f"  {t:6.2f}s rms={rms:.3f} hnr={hnr:.2f} per={per:.2f} zcr={zcr:.2f} f0={f0e:4.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
