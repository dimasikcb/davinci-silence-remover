"""Все громкие всплески на дорожке, включая почти-попадания, с временем таймлайна."""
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
from src.vad_engine import VAD_SAMPLE_RATE, WINDOW_SIZE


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


def runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def main() -> int:
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    frame_ms = WINDOW_SIZE / VAD_SAMPLE_RATE * 1000.0

    events = []
    for clip in ref:
        audio, _ = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < WINDOW_SIZE:
            continue
        f = feats(audio)
        r = f["rms"]
        local = np.array([
            float(np.median(np.concatenate([r[max(0, i - 12):i], r[i + 1:min(len(r), i + 13)]])))
            if len(r[max(0, i - 12):i]) + len(r[i + 1:min(len(r), i + 13)]) >= 3 else r[i]
            for i in range(len(r))
        ])
        with np.errstate(divide="ignore", invalid="ignore"):
            spike = np.where(local > 1e-6, r / local, 1.0)
        # Всё, что в 4 раза громче окружения
        for (a, b) in runs(spike > 4.0):
            peak = float(np.max(r[a:b]))
            pk_i = a + int(np.argmax(r[a:b]))
            events.append({
                "tl": clip.start_frame / fps + a * frame_ms / 1000,
                "dur": (b - a) * frame_ms / 1000,
                "spike": float(np.max(spike[a:b])),
                "rms": peak,
                "flat": float(f["flat"][pk_i]),
                "cent": float(f["cent"][pk_i]),
                "low": float(f["low"][pk_i]),
                "zcr": float(f["zcr"][pk_i]),
                "clip": clip.start_frame / fps,
            })

    events.sort(key=lambda e: e["tl"])
    print(f"всплесков (громче окружения в 4x): {len(events)}\n")
    print(f"{'таймлайн':>10} {'в клипе':>8} {'длит':>6} {'всплеск':>8} {'rms':>7} "
          f"{'flat':>5} {'cent':>6} {'low':>4} {'zcr':>5}  вердикт")
    for e in events:
        in_clip = e["tl"] - e["clip"]
        noisy = e["flat"] > 0.14 and e["cent"] > 600 and e["low"] < 0.86
        verdict = "ШУМ/кашель" if (noisy and e["zcr"] > 0.13) else ("шум?" if noisy else "речь")
        print(f"{e['tl']:10.2f} {in_clip:8.2f} {e['dur']:6.2f} {e['spike']:8.1f} "
              f"{e['rms']:7.4f} {e['flat']:5.3f} {e['cent']:6.0f} {e['low']:4.2f} "
              f"{e['zcr']:5.3f}  {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
