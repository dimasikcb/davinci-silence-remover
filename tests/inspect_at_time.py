"""Разбор участка вокруг заданного времени: что там за звук и почему не режется."""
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

WINDOW_S = 10.0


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


def main() -> int:
    targets = [float(x) for x in sys.argv[1:]] or [3667.0]
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)

    for want in targets:
        print(f"\n===== {want:.2f}s =====")
        hit = None
        for clip in ref:
            s = clip.start_frame / fps
            e = s + clip.duration / fps
            if s <= want <= e:
                hit = clip
                break
        if hit is None:
            print(f"  вне клипов основной дорожки (её диапазон "
                  f"{ref[0].start_frame/fps:.1f}-{max(c.start_frame/c.fps if hasattr(c,'fps') else (c.start_frame+c.duration)/fps for c in ref):.1f})")
            continue

        audio, _ = _load_clip_audio(rtl, hit, all_clips, fps, resolver)
        if len(audio) < WINDOW_SIZE:
            print("  аудио пустое")
            continue
        f = feats(audio)
        base = hit.start_frame / fps
        off = want - base

        lo_t = max(0.0, off - WINDOW_S / 2)
        hi_t = min(len(audio) / VAD_SAMPLE_RATE, off + WINDOW_S / 2)
        i0 = int(lo_t * VAD_SAMPLE_RATE) // WINDOW_SIZE
        i1 = int(hi_t * VAD_SAMPLE_RATE) // WINDOW_SIZE
        print(f"  клип {base:.2f}s, смещение {off:.2f}s, кадры {i0}..{i1}")

        level = float(np.median(f["rms"][f["rms"] > np.percentile(f["rms"], 60)]))
        print(f"  уровень речи клипа: {level:.4f}")
        frame_ms = WINDOW_SIZE / VAD_SAMPLE_RATE * 1000.0
        print(f"  {'t':>7} {'rms':>7} {'x':>5} {'flat':>5} {'cent':>6} {'low':>4} {'zcr':>5} "
              f"{'атака':>6}  шум?")
        for i in range(i0, min(i1, len(f["rms"]))):
            pre = f["rms"][max(0, i - 5):i]
            atk = f["rms"][i] / max(float(np.median(pre)), 1e-6) if len(pre) >= 2 else 1.0
            t = i * WINDOW_SIZE / VAD_SAMPLE_RATE
            noisy = (f["flat"][i] > 0.14 and f["cent"][i] > 600 and f["low"][i] < 0.86)
            mark = "ШУМ" if noisy else ""
            print(f"  {t:7.2f} {f['rms'][i]:7.4f} {f['rms'][i]/level:5.1f} "
                  f"{f['flat'][i]:5.3f} {f['cent'][i]:6.0f} {f['low'][i]:4.2f} "
                  f"{f['zcr'][i]:5.3f} {atk:6.1f}  {mark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
