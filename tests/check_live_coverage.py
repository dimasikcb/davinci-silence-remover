"""Покрыт ли кашель вырезаемыми участками на живом проекте."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from tests._tkstub import install as _install_tkstub
_install_tkstub()

from src.main import _load_clip_audio, _pick_primary_timeline_track
from src.otio_audio import OTIOAudioResolver
from src.resolve_api import ResolveTimeline
from src.vad_engine import VAD_SAMPLE_RATE, VADEngine, WINDOW_SIZE


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    engine = VADEngine(whisper_size="small")

    for i, clip in enumerate(ref):
        audio, _ = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < 512:
            continue

        rms = np.array([
            float(np.sqrt(np.mean(audio[k * WINDOW_SIZE:(k + 1) * WINDOW_SIZE] ** 2)))
            for k in range(len(audio) // WINDOW_SIZE)
        ])
        bursts = engine._detect_cough_bursts(
            audio, rms,
            np.zeros(len(rms)), np.full(len(rms), 900.0), np.full(len(rms), 0.5),
            VAD_SAMPLE_RATE,
        )
        # пересчёт с настоящими признаками
        hann = np.hanning(WINDOW_SIZE).astype(np.float32)
        freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / VAD_SAMPLE_RATE)
        valid = freqs >= 80.0
        lowm = (freqs >= 80.0) & (freqs <= 800.0)
        fv = freqs[valid]
        n = len(rms)
        flat = np.zeros(n); cent = np.zeros(n); low = np.zeros(n); zcr = np.zeros(n)
        for k in range(n):
            ch = audio[k * WINDOW_SIZE:(k + 1) * WINDOW_SIZE]
            zcr[k] = float(np.mean(np.diff(np.sign(ch)) != 0))
            spec = np.abs(np.fft.rfft(ch * hann))
            sv = spec[valid]; pv = sv * sv
            tot = float(np.sum(pv)) + 1e-12
            cent[k] = float(np.sum(fv * pv) / tot)
            low[k] = float(np.sum(spec[lowm] ** 2)) / tot
            mm = float(np.mean(sv)) + 1e-12
            flat[k] = float(np.exp(np.mean(np.log(sv + 1e-12)))) / mm
        bursts = engine._detect_cough_bursts(
            audio, rms, flat, cent, low, VAD_SAMPLE_RATE, zcr=zcr
        )
        if not bursts:
            continue

        ranges = engine.get_silence_timeline_ranges(
            audio=audio, clip_tl_start=clip.start_frame, clip_duration=clip.duration,
            fps=fps, use_whisper=True, cut_coughs=True, language="ru",
        )
        for b in bursts:
            c0 = clip.start_frame + int(round(b.start / VAD_SAMPLE_RATE * fps))
            c1 = clip.start_frame + int(round(b.end / VAD_SAMPLE_RATE * fps))
            covered = sum(max(0, min(r.end, c1) - max(r.start, c0)) for r in ranges)
            pct = covered / max(1, c1 - c0) * 100
            print(f"клип {i}: кашель {b.start/VAD_SAMPLE_RATE:.2f}-{b.end/VAD_SAMPLE_RATE:.2f}s "
                  f"-> покрыт {pct:.0f}% ({covered}/{c1-c0} кадров)")
            for r in ranges:
                if r.start < c1 and r.end > c0:
                    print(f"    участок {r.start}-{r.end} "
                          f"({(r.start-clip.start_frame)/fps:.2f}-{(r.end-clip.start_frame)/fps:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
