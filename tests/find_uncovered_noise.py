"""Главная проверка: какие кашлеподобные события приложение НЕ режет.

Не «нашёл ли детектор кашель», а «остаётся ли на таймлайне что-то, что не голос».
Для каждого события проверяем, покрыто ли оно вырезаемыми участками.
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
    ref = _pick_primary_timeline_track(rtl, all_clips)
    resolver = OTIOAudioResolver(rtl)
    engine = VADEngine(whisper_size="small")
    frame_ms = WINDOW_SIZE / VAD_SAMPLE_RATE * 1000.0

    rows = []
    for clip in ref:
        audio, _ = _load_clip_audio(rtl, clip, all_clips, fps, resolver)
        if len(audio) < WINDOW_SIZE:
            continue
        f = feats(audio)
        r = f["rms"]
        level = float(np.median(r[r > np.percentile(r, 60)])) if len(r) else 0.02
        level = max(level, 0.01)

        # Что реально вырежет приложение на этом клипе.
        ranges = engine.get_silence_timeline_ranges(
            audio=audio, clip_tl_start=clip.start_frame, clip_duration=clip.duration,
            fps=fps, use_whisper=False, cut_coughs=True, language="ru",
        )

        # Кандидаты в «не голос»: не громкий голос, а шум с атакой ИЛИ
        # просто нечто шумное и громкое, что не похоже на гласную.
        n = len(r)
        pre = 5
        for i in range(n):
            is_noisy = (f["flat"][i] > 0.25 and f["low"][i] < 0.80 and f["cent"][i] > 500)
            if not is_noisy:
                continue
            prev = float(np.median(r[max(0, i - pre):i])) if i >= 2 else 1.0
            atk = r[i] / max(prev, 1e-6)
            lvl = r[i] / level
            if not ((atk > 3.0 and lvl > 1.5) or lvl > 2.5):
                continue
            # Уже покрыто вырезанием?
            tl_f = clip.start_frame + int(round(i * WINDOW_SIZE / VAD_SAMPLE_RATE * fps))
            covered = any(rg.start - 1 <= tl_f <= rg.end + 1 for rg in ranges)
            if covered:
                continue
            rows.append({
                "tl": tl_f / fps,
                "rms": r[i], "lvl": lvl, "atk": atk,
                "flat": f["flat"][i], "cent": f["cent"][i],
                "low": f["low"][i], "zcr": f["zcr"][i],
            })

    # Схлопываем соседние кадры
    rows.sort(key=lambda x: x["tl"])
    merged = []
    for row in rows:
        if merged and row["tl"] - merged[-1][-1]["tl"] < 0.25:
            merged[-1].append(row)
        else:
            merged.append([row])

    print(f"НЕ вырезано, но похоже на шум/всплеск: {len(merged)} мест\n")
    print(f"{'таймлайн':>10} {'длит':>6} {'rms':>7} {'x':>5} {'flat':>5} {'cent':>6} "
          f"{'low':>4} {'zcr':>5} {'атака':>6}")
    for grp in merged:
        peak = max(grp, key=lambda x: x["rms"])
        dur = grp[-1]["tl"] - grp[0]["tl"]
        print(f"{grp[0]['tl']:10.2f} {dur:6.2f} {peak['rms']:7.4f} {peak['lvl']:5.1f} "
              f"{peak['flat']:5.3f} {peak['cent']:6.0f} {peak['low']:4.2f} "
              f"{peak['zcr']:5.3f} {peak['atk']:6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
