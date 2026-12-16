"""Ищет кашель/неречевые взрывы прямо в текущей дорожке пользователя.

Ничего не меняет. Печатает таймкоды найденных взрывов, чтобы можно было
сверить с тем, что видно на таймлайне.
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
    COUGH_MAX_LOW_RATIO,
    COUGH_MIN_CENTROID,
    COUGH_MIN_FLATNESS,
    COUGH_LOUD_RATIO,
    VAD_SAMPLE_RATE,
    VADEngine,
    WINDOW_SIZE,
)


def features(audio):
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
    engine = VADEngine(whisper_size="small")

    print(f"клипов на дорожке: {len(ref)}")
    hits_total = 0
    for idx, clip in enumerate(ref):
        audio, _ = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < 512:
            continue
        rms, flat, cent, low = features(audio)
        if len(rms) < 4:
            continue
        bursts = engine._detect_cough_bursts(audio, rms, flat, cent, low, VAD_SAMPLE_RATE)
        if not bursts:
            continue
        hits_total += len(bursts)
        for b in bursts:
            t0 = clip.start_frame / fps - 3600.0 + b.start / VAD_SAMPLE_RATE
            t1 = clip.start_frame / fps - 3600.0 + b.end / VAD_SAMPLE_RATE
            print(
                f"  взрыв @ {t0:8.2f}-{t1:8.2f} с  "
                f"({(b.end-b.start)/VAD_SAMPLE_RATE:.2f} с)"
            )
    print(f"\nвсего найдено неречевых взрывов: {hits_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
