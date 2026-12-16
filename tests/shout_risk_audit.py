"""Риск-анализ: сколько громкой РЕЧИ (крика) попадёт под фильтр кашля.

Считает кадры, которые детектор считает взрывом, и делит их на:
  - шумные (flatness высокий) => настоящий кашель
  - гармонические (flatness низкий) => крик/громкая речь, резать нельзя
Плюс проверяет, сколько таких участков длиннее COUGH_MAX_MS (они уже
защищены ограничением длительности).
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
from src.vad_engine import (
    COUGH_LOUD_RATIO,
    COUGH_MAX_LOW_RATIO,
    COUGH_MIN_CENTROID,
    COUGH_MIN_FLATNESS,
    COUGH_MAX_MS,
    VAD_SAMPLE_RATE,
    WINDOW_SIZE,
)


def feats(audio):
    n = len(audio) // WINDOW_SIZE
    rms = np.zeros(n, np.float32)
    flat = np.zeros(n, np.float32)
    cent = np.zeros(n, np.float32)
    low = np.zeros(n, np.float32)
    hann = np.hanning(WINDOW_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / VAD_SAMPLE_RATE)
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
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    origin = ref[0].start_frame

    # Уровень речи по ВСЕЙ дорожке, а не по фрагменту.
    all_rms = []
    cache = []
    for clip in ref:
        audio, _ = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < 512:
            continue
        r, f, c, l = feats(audio)
        cache.append((clip, r, f, c, l))
        all_rms.append(r)
    joined = np.concatenate(all_rms)
    loud = joined[joined > np.percentile(joined, 60)]
    level = float(np.median(loud))
    print(f"уровень речи по дорожке: {level:.4f}")
    print(f"кадров всего: {len(joined)}\n")

    frame_ms = WINDOW_SIZE / VAD_SAMPLE_RATE * 1000
    max_frames = int(round(COUGH_MAX_MS / frame_ms))

    n_cough_frames = 0
    n_shout_frames = 0
    shout_examples = []
    long_loud = 0

    for clip, r, f, c, l in cache:
        loudf = r > level * COUGH_LOUD_RATIO
        spectral = (f > COUGH_MIN_FLATNESS) & (c > COUGH_MIN_CENTROID) & (l < COUGH_MAX_LOW_RATIO)
        cough = loudf & spectral
        shout = loudf & ~spectral

        n_cough_frames += int(cough.sum())
        n_shout_frames += int(shout.sum())

        # Непрерывные громкие прогоны длиннее лимита — они уже не режутся.
        idx = np.flatnonzero(loudf)
        if len(idx):
            groups = [[int(idx[0])]]
            for j in idx[1:]:
                if j - groups[-1][-1] <= 3:
                    groups[-1].append(int(j))
                else:
                    groups.append([int(j)])
            for g in groups:
                if len(g) > max_frames:
                    long_loud += 1

        # Примеры громкого, но гармонического (крик/громкая речь)
        sidx = np.flatnonzero(shout)
        for j in sidx[:2]:
            if len(shout_examples) < 12:
                t = (clip.start_frame - origin) / fps + j * frame_ms / 1000
                shout_examples.append((t, r[j] / level, f[j], c[j], l[j]))

    print(f"кадры-кашель (шумные, попадут под нож): {n_cough_frames} "
          f"({n_cough_frames*frame_ms/1000:.2f} с)")
    print(f"кадры громкой РЕЧИ (гармонические, защищены): {n_shout_frames} "
          f"({n_shout_frames*frame_ms/1000:.2f} с)")
    print(f"громких прогонов длиннее {COUGH_MAX_MS} мс (крик — уже защищён длиной): {long_loud}")

    print("\nпримеры громкой гармонической речи (крик):")
    for t, ratio, fl, ce, lo in shout_examples:
        print(f"  {t:7.2f}s  x{ratio:4.1f}  flat={fl:.3f}  cent={ce:5.0f}  low={lo:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
