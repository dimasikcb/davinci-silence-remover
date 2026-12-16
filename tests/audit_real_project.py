"""Что строгий режим вырежет на текущем проекте — с акустикой каждого участка.

Отвечает на вопрос «убираются ли все лишние звуки, а речь цела».
"""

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


def frames_features(audio):
    n = len(audio) // WINDOW_SIZE
    rms = np.zeros(n, np.float32)
    flat = np.zeros(n, np.float32)
    cent = np.zeros(n, np.float32)
    hann = np.hanning(WINDOW_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / VAD_SAMPLE_RATE)
    keep = freqs >= 80.0
    fv = freqs[keep]
    for i in range(n):
        ch = audio[i * WINDOW_SIZE : (i + 1) * WINDOW_SIZE]
        rms[i] = float(np.sqrt(np.mean(ch * ch)))
        spec = np.abs(np.fft.rfft(ch * hann))[keep]
        p = spec * spec + 1e-12
        mag = np.maximum(spec, 1e-12)
        flat[i] = float(np.exp(np.mean(np.log(mag))) / (np.mean(mag) + 1e-12))
        cent[i] = float((fv * p).sum() / p.sum())
    return rms, flat, cent


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    engine = VADEngine(whisper_size="small")

    origin = ref[0].start_frame
    print(f"клипов: {len(ref)}\n")

    total_cut = 0.0
    total_dur = 0.0
    suspicious = []

    for clip in ref:
        audio, _ = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < 512:
            continue
        rms, flat, cent = frames_features(audio)
        loud = rms[rms > np.percentile(rms, 60)]
        level = float(np.median(loud)) if len(loud) else 0.01
        level = max(level, 0.01)

        ranges = engine.get_silence_timeline_ranges(
            audio=audio,
            clip_tl_start=clip.start_frame,
            clip_duration=clip.duration,
            fps=fps,
            use_whisper=True,
            cut_coughs=True,
            language="ru",
        )
        dur_s = clip.duration / fps
        cut_s = sum(r.end - r.start for r in ranges) / fps
        total_cut += cut_s
        total_dur += dur_s
        print(f"клип {clip.start_frame/fps - origin/fps:7.1f}s  длина {dur_s:7.1f}s  "
              f"режется {cut_s:6.2f}s ({cut_s/dur_s*100:4.0f}%)")

        # Подписываем каждый вырезаемый участок акустикой.
        # ВНИМАНИЕ: r.start/r.end — КАДРЫ таймлайна, а rms/flat — на сетке
        # сэмплов VAD. Раньше здесь кадры делились на WINDOW_SIZE, из-за чего
        # индекс всегда был 0 и «звуковых» участков не находилось вовсе.
        for r in ranges:
            s_off = int(round((r.start - clip.start_frame) / fps * VAD_SAMPLE_RATE))
            e_off = int(round((r.end - clip.start_frame) / fps * VAD_SAMPLE_RATE))
            f0 = max(0, s_off // WINDOW_SIZE)
            f1 = min(len(rms), e_off // WINDOW_SIZE + 1)
            if f1 <= f0:
                continue
            seg = rms[f0:f1]
            ratio = float(np.median(seg)) / level
            fl = float(np.median(flat[f0:f1]))
            ce = float(np.median(cent[f0:f1]))
            loud_frames = int(np.sum(seg > level * 1.2))
            if loud_frames >= 3:
                suspicious.append(
                    (
                        (r.start - origin) / fps,
                        (r.end - r.start) / fps,
                        ratio,
                        fl,
                        ce,
                    )
                )

    print(f"\nвсего: {total_dur:.1f}s, режется {total_cut:.1f}s ({total_cut/total_dur*100:.1f}%)")

    print(f"\n=== вырезаемые участки, где есть ЗВУК (не тишина): {len(suspicious)} ===")
    for t0, dur, ratio, fl, ce in suspicious:
        kind = "взрыв/кашель" if ratio > 2.5 else ("шум" if fl > 0.35 else "речь?")
        print(f"  {t0:8.2f}s  {dur:6.2f}s  x{ratio:4.1f}  flat={fl:.2f}  cent={ce:5.0f}  {kind}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
