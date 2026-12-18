"""Найти кашель в текущем проекте, в том числе около заданной точки (1:07)."""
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
    rtl = ResolveTimeline()
    fps = rtl.fps
    all_clips = rtl.get_all_clips()
    tl = rtl.timeline
    print(f"таймлайн: {tl.GetName() if hasattr(tl, 'GetName') else '?'}  fps={fps}")
    print(f"дорожек с клипами: {len([k for k, v in all_clips.items() if v])}")

    for (tt, ti), clist in sorted(all_clips.items()):
        print(f"  {tt}{ti}: {len(clist)} клипов")

    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    engine = VADEngine(whisper_size="small")
    origin = min(c.start_frame for c in ref) if ref else 0
    print(f"\nосновная дорожка: {len(ref)} клипов, начало {origin/fps:.2f}s (кадр {origin})")

    # Уровень речи по всей дорожке
    all_rms = []
    loaded = []
    for clip in ref:
        audio, _ = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < WINDOW_SIZE:
            loaded.append(None)
            continue
        f = feats(audio)
        loaded.append((clip, audio, f))
        all_rms.append(f["rms"])

    if not all_rms:
        print("аудио не загрузилось")
        return 1

    cat = np.concatenate(all_rms)
    loud = cat[cat > np.percentile(cat, 60)]
    level = float(np.median(loud)) if len(loud) else 0.02
    print(f"уровень речи p60-median: {level:.4f}")

    total = 0
    for item in loaded:
        if item is None:
            continue
        clip, audio, f = item
        bursts = engine._detect_cough_bursts(
            audio, f["rms"], f["flat"], f["cent"], f["low"], VAD_SAMPLE_RATE, zcr=f["zcr"]
        )
        base_s = clip.start_frame / fps
        for b in bursts:
            t0 = b.start / VAD_SAMPLE_RATE
            t1 = b.end / VAD_SAMPLE_RATE
            abs0 = base_s + t0
            total += 1
            print(f"  КАШЕЛЬ в клипе {base_s:7.2f}s -> {t0:6.2f}-{t1:6.2f}s "
                  f"(на таймлайне {abs0:7.2f}s)")
    print(f"\nвсего найдено: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
