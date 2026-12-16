"""Есть ли кашель в текущем проекте и вырезается ли он — прямой прогон детектора."""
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
from src.vad_engine import (
    VAD_SAMPLE_RATE, VADEngine, WINDOW_SIZE, SileroVAD,
    COUGH_LOUD_RATIO, COUGH_MIN_FLATNESS, COUGH_MIN_CENTROID,
    COUGH_MAX_LOW_RATIO, COUGH_MIN_ZCR,
)


def feats(sig):
    n = len(sig) // WINDOW_SIZE
    keys = ("rms", "flat", "cent", "low", "zcr")
    out = {k: np.zeros(n) for k in keys}
    hann = np.hanning(WINDOW_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / VAD_SAMPLE_RATE)
    valid = freqs >= 80.0
    lowm = (freqs >= 80.0) & (freqs <= 800.0)
    fv = freqs[valid]
    for i in range(n):
        ch = sig[i * WINDOW_SIZE:(i + 1) * WINDOW_SIZE]
        out["rms"][i] = float(np.sqrt(np.mean(ch * ch)))
        out["zcr"][i] = float(np.mean(np.diff(np.sign(ch)) != 0))
        spec = np.abs(np.fft.rfft(ch * hann))
        sv = spec[valid]; pv = sv * sv
        tot = float(np.sum(pv)) + 1e-12
        out["cent"][i] = float(np.sum(fv * pv) / tot)
        out["low"][i] = float(np.sum(spec[lowm] ** 2)) / tot
        mm = float(np.mean(sv)) + 1e-12
        out["flat"][i] = float(np.exp(np.mean(np.log(sv + 1e-12)))) / mm
    return out


def main():
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    engine = VADEngine(whisper_size="small")

    if not ref:
        print("нет клипов")
        return
    print(f"клипов {len(ref)}\n")

    total_loud_noisy = 0
    found = []
    for i, c in enumerate(ref):
        try:
            audio, _ = _load_clip_audio(rtl, c, all_clips, fps, resolver)
        except Exception as e:  # noqa: BLE001
            print(f"клип {i}: не загрузился: {e}")
            continue
        if audio is None or len(audio) < WINDOW_SIZE:
            continue
        f = feats(audio)
        base = float(np.median(f["rms"][f["rms"] > np.percentile(f["rms"], 60)])) if len(f["rms"]) else 0.0

        # Сырые попадания в шумовые критерии (без атаки) — сколько их
        noisy = ((f["rms"] > base * COUGH_LOUD_RATIO) & (f["flat"] > COUGH_MIN_FLATNESS)
                 & (f["cent"] > COUGH_MIN_CENTROID) & (f["low"] < COUGH_MAX_LOW_RATIO)
                 & (f["zcr"] > COUGH_MIN_ZCR))
        total_loud_noisy += int(noisy.sum())
        bursts = engine._detect_cough_bursts(
            audio, f["rms"], f["flat"], f["cent"], f["low"], VAD_SAMPLE_RATE,
            zcr=f["zcr"],
        )
        if bursts:
            for b in bursts:
                found.append((i, b.start / VAD_SAMPLE_RATE, b.end / VAD_SAMPLE_RATE))
                print(f"клип {i} (tl {c.start_frame / fps:.1f}s): кашель "
                      f"{b.start/VAD_SAMPLE_RATE:.2f}-{b.end/VAD_SAMPLE_RATE:.2f}s")

    print(f"\nшумных громких кадров всего: {total_loud_noisy}")
    print(f"найдено всплесков-кашлей: {len(found)}")


if __name__ == "__main__":
    main()
