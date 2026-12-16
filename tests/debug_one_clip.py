"""Разбор одного клипа с кашлем: почему он не вырезался в реальном проекте."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.main import _load_clip_audio, _pick_primary_timeline_track
from src.otio_audio import OTIOAudioResolver
from src.resolve_api import ResolveTimeline
from src.vad_engine import VAD_SAMPLE_RATE, VADEngine, WINDOW_SIZE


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
    engine = VADEngine(whisper_size="small")
    origin = ref[0].start_frame

    # Ищем клип, накрывающий 449.5 с от начала таймлайна.
    target = None
    for c in ref:
        t0 = (c.start_frame - origin) / fps
        t1 = t0 + c.duration / fps
        if t0 <= 449.6 <= t1:
            target = c
            print(f"клип @ {t0:.2f}-{t1:.2f}s, dur={c.duration}, file={c.file_path.split(chr(92))[-1]}")
            break
    if target is None:
        print("клип не найден")
        return 1

    audio, scale = _load_clip_audio(rtl, target, all_clips, fps, resolver)
    print(f"аудио {len(audio)/VAD_SAMPLE_RATE:.2f}s, speed={scale}")

    rms, flat, cent, low = feats(audio)
    bursts = engine._detect_cough_bursts(audio, rms, flat, cent, low, VAD_SAMPLE_RATE)
    print(f"\nдетектор нашёл взрывов: {len(bursts)}")
    for b in bursts:
        print(f"  {b.start/VAD_SAMPLE_RATE:.2f}-{b.end/VAD_SAMPLE_RATE:.2f}s внутри клипа")

    ranges = engine.get_silence_timeline_ranges(
        audio=audio,
        clip_tl_start=target.start_frame,
        clip_duration=target.duration,
        fps=fps,
        use_whisper=True,
        cut_coughs=True,
        language="ru",
    )
    print(f"\nвырезается: {len(ranges)} участков, {sum(r.end-r.start for r in ranges)/fps:.2f}s")

    # Попадает ли взрыв в вырезаемое?
    for b in bursts:
        b0 = target.start_frame + int(b.start / VAD_SAMPLE_RATE * fps)
        b1 = target.start_frame + int(b.end / VAD_SAMPLE_RATE * fps)
        cov = sum(max(0, min(r.end, b1) - max(r.start, b0)) for r in ranges)
        print(f"  взрыв {b0}-{b1} кадров: покрыто {cov}/{b1-b0}")

    speech = engine.analyze_audio(audio, use_whisper=True, cut_coughs=True, language="ru")
    print(f"\nречи в клипе: {len(speech)} интервалов")
    for s in speech[:20]:
        print(f"  {s.start/VAD_SAMPLE_RATE:6.2f}-{s.end/VAD_SAMPLE_RATE:6.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
