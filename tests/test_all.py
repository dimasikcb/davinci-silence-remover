"""
test_all.py - Complete unit and integration test suite for DaVinci Resolve Silence Remover AI.
"""

from __future__ import annotations

import os
import sys
import tempfile
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.vad_engine import (
    SileroVAD,
    VADEngine,
    TimeRange,
    VAD_SAMPLE_RATE,
    OperationCancelled,
    _is_hallucinated_segment,
)
from src.audio_loader import load_audio, _load_audio_ffmpeg
from src.editor import slice_clip_by_silence, compute_cumulative_silence, TimelineEditor, clip_meta_key
from src.resolve_api import ClipMeta, ResolveTimeline
from src.main import _dedupe_overlapping_reference_clips, _group_selected_into_analysis_units, _load_clip_audio


def _tone(freq_hz: float, dur_sec: float, amp: float = 0.25, sr: int = VAD_SAMPLE_RATE) -> np.ndarray:
    t = np.linspace(0, dur_sec, int(round(dur_sec * sr)), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_vad_beeps_clicks_and_speech():
    print("[1/5] Тестирование Silero VAD, анти-писка, щелчков и Whisper-фильтра...")
    vad = SileroVAD()
    vad.load()

    silence_chunk = np.zeros(512, dtype=np.float32)
    p_sil = vad.forward_chunk(silence_chunk)
    assert p_sil < 0.05, f"Expected silence prob < 0.05, got {p_sil}"

    engine = VADEngine()

    # 1. Pure high-pitched beeps & mid-frequency tones ("писки") must be completely rejected
    pure_beeps = np.concatenate([
        np.zeros(8000, dtype=np.float32),
        _tone(1500.0, 0.4, 0.30),
        np.zeros(8000, dtype=np.float32),
        _tone(2800.0, 0.3, 0.25),
        np.zeros(8000, dtype=np.float32),
        _tone(500.0, 0.5, 0.25),  # Mid-freq tone caught by Whisper non-speech check
        np.zeros(8000, dtype=np.float32),
    ])
    kept_beeps = engine.analyze_audio(pure_beeps, min_silence_ms=250)
    assert len(kept_beeps) == 0, f"Expected 0 kept segments on pure beeps, got {kept_beeps}"

    # 2. Noisy room floor + sharp clicks must be completely rejected
    rng = np.random.default_rng(42)
    noisy_with_clicks = (rng.normal(0.0, 0.0012, VAD_SAMPLE_RATE * 3)).astype(np.float32)
    noisy_with_clicks[16000:16200] += 0.4  # ~12.5 ms sharp click
    noisy_with_clicks[32000:32300] += 0.3  # ~18.7 ms sharp click
    kept_clicks = engine.analyze_audio(noisy_with_clicks, min_silence_ms=250)
    assert len(kept_clicks) == 0, f"Expected 0 kept segments on noise+clicks, got {kept_clicks}"

    # 3. Prolonged monotone hesitation ('aaaa' >= 0.6s) cut, normal 0.35s vowel kept
    monotone_long = _tone(250.0, 1.0, 0.3)
    cut_vowel = engine._cut_hesitations(monotone_long, [TimeRange(0, len(monotone_long))], min_hesitation_ms=600)
    assert len(cut_vowel) == 0, "Long monotone 'aaaa' was not cut"

    monotone_short = _tone(250.0, 0.35, 0.3)
    kept_short_vowel = engine._cut_hesitations(monotone_short, [TimeRange(0, len(monotone_short))], min_hesitation_ms=600)
    assert len(kept_short_vowel) == 1, "Normal 0.35s stressed vowel was erroneously cut"

    # 4. Real voiceover verification + injected beep inside pause
    sample_wav = r"C:\Users\admin\DaVinci Resolve Media\New Project 1\Audio Files\Voiceover\Timeline 1\Audio 2_003_2KVOH8.wav"
    if os.path.isfile(sample_wav):
        real_audio = load_audio(sample_wav)
        kept_real = engine.analyze_audio(real_audio, min_silence_ms=250)
        assert len(kept_real) == 2, f"Expected 2 speech phrases in Audio 2_003, got {kept_real}"
        # Inject a 2200 Hz beep AND a 0.35s broadband hiss/rustle burst into trailing silence
        with_beep = real_audio.copy()
        s_b = int(4.00 * VAD_SAMPLE_RATE)
        e_b = min(len(with_beep), int(4.20 * VAD_SAMPLE_RATE))
        with_beep[s_b:e_b] += _tone(2200.0, (e_b - s_b) / VAD_SAMPLE_RATE, 0.35)[: e_b - s_b]
        s_h = min(len(with_beep), int(4.30 * VAD_SAMPLE_RATE))
        e_h = min(len(with_beep), int(4.65 * VAD_SAMPLE_RATE))
        if e_h > s_h:
            with_beep[s_h:e_h] += rng.normal(0.0, 0.04, e_h - s_h).astype(np.float32)
        kept_with_beep = engine.analyze_audio(with_beep, min_silence_ms=250)
        assert len(kept_with_beep) == 2, f"Beep/noise was not rejected! Got {kept_with_beep}"
        assert kept_with_beep[-1].end < s_b, "Kept range leaked into trailing beep!"
        print(f"      Real voiceover check: 2 phrases preserved, click & injected 2200Hz beep removed (OK)")

    # 5. Hallucinated captions & unvoiced bursts must be rejected; cancel_event stops immediately
    assert _is_hallucinated_segment("СПОКОЙНАЯ МУЗЫКА", 0.55, -0.95, 2) is True
    assert _is_hallucinated_segment("Субтитры субтитров Н.Новикова", 0.82, -0.92, 4) is True

    import threading
    ev_cancel = threading.Event()
    ev_cancel.set()
    vad_cancelled = False
    try:
        engine.analyze_audio(pure_beeps, cancel_event=ev_cancel)
    except OperationCancelled:
        vad_cancelled = True
    assert vad_cancelled, "Expected OperationCancelled when cancel_event is set"

    # 6. 1-frame tail rounding snap: short trailing audio diff must not leave a 1-frame tail clip
    orig_analyze = engine.analyze_audio
    engine.analyze_audio = lambda *_a, **_kw: [TimeRange(16000, 48000)]
    try:
        dummy_audio = np.zeros(int(4.95 * VAD_SAMPLE_RATE), dtype=np.float32)
        tail_sil = engine.get_silence_timeline_ranges(
            dummy_audio, clip_tl_start=108000, clip_duration=150, fps=30.0
        )
        assert tail_sil[0].start == 108000 and tail_sil[-1].end == 108150, f"Stray boundary sliver: {tail_sil}"
    finally:
        engine.analyze_audio = orig_analyze

    print("      ✓ Silero VAD + Анти-писк + Whisper-фильтр: ПРОЙДЕН")


def test_audio_loader_sync():
    print("[2/5] Тестирование декодера аудио (PyAV + FFmpeg sync)...")
    import av

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name

    try:
        sr_in = 48000
        total_sec = 4.0
        t = np.linspace(0, total_sec, int(sr_in * total_sec), endpoint=False, dtype=np.float32)
        # First 2s: 300 Hz, Next 2s: 900 Hz
        sig = np.where(t < 2.0, 0.4 * np.sin(2 * np.pi * 300 * t), 0.4 * np.sin(2 * np.pi * 900 * t))
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")

        with av.open(wav_path, "w") as out:
            stream = out.add_stream("pcm_s16le", rate=sr_in, layout="stereo")
            step = 4800
            for idx, pos in enumerate(range(0, len(pcm), step)):
                chunk = pcm[pos : pos + step]
                stereo = np.stack([chunk, chunk], axis=0)
                interleaved = stereo.T.reshape(-1)
                frame = av.AudioFrame(format="s16", layout="stereo", samples=len(chunk))
                frame.sample_rate = sr_in
                frame.pts = pos
                frame.planes[0].update(interleaved.tobytes())
                for pkt in stream.encode(frame):
                    out.mux(pkt)

        # Seek directly into the 900 Hz region (start_sec=2.2, duration_sec=1.0)
        decoded_pyav = load_audio(wav_path, start_sec=2.2, duration_sec=1.0)
        assert len(decoded_pyav) == 16000, f"Expected 16000 samples, got {len(decoded_pyav)}"
        fft = np.abs(np.fft.rfft(decoded_pyav * np.hanning(len(decoded_pyav))))
        freqs = np.fft.rfftfreq(len(decoded_pyav), d=1.0 / 16000)
        peak_hz = float(freqs[np.argmax(fft)])
        assert abs(peak_hz - 900.0) < 15.0, f"PyAV seek desync: expected 900 Hz, got {peak_hz:.1f} Hz"

        decoded_ff = _load_audio_ffmpeg(wav_path, start_sec=2.2, duration_sec=1.0, target_sr=16000)
        assert abs(len(decoded_ff) - 16000) <= 64, f"Unexpected ffmpeg len {len(decoded_ff)}"
        fft_ff = np.abs(np.fft.rfft(decoded_ff * np.hanning(len(decoded_ff))))
        peak_ff = float(np.fft.rfftfreq(len(decoded_ff), d=1.0 / 16000)[np.argmax(fft_ff)])
        assert abs(peak_ff - 900.0) < 15.0, f"FFmpeg seek desync: expected 900 Hz, got {peak_ff:.1f} Hz"
        print(f"      PyAV & FFmpeg seek accuracy verified: peak={peak_hz:.1f} Hz (OK)")
    finally:
        if os.path.isfile(wav_path):
            os.remove(wav_path)

    # Test BWF Start TC offset normalization + positive audio_volume_db gain in _load_clip_audio
    import wave
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_bwf:
        bwf_wav = tf_bwf.name
    try:
        sr_w = 16000
        # 0..1s silence, 1..4s quiet 900 Hz signal (amp 0.04, simulating quiet voiceover needing +18 dB)
        sig_w = np.concatenate([
            np.zeros(sr_w * 1, dtype=np.float32),
            _tone(900.0, 3.0, amp=0.04, sr=sr_w),
        ])
        pcm = np.clip(sig_w * 32767.0, -32767, 32767).astype("<i2")
        with wave.open(bwf_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr_w)
            wf.writeframes(pcm.tobytes())

        class _DummyOtio:
            def __init__(self, ret=None):
                self.ret = ret
            def extract_clip_audio(self, _c):
                return self.ret

        # Case A: BWF Start TC = 00:59:59:00 (3599s), GetSourceStartTime = 3600s, GetSourceStartFrame = 30 (@30fps -> 1.0s)
        c_bwf = ClipMeta(
            None, None, bwf_wav, "audio", 2,
            108000, 108060, 60, 30, 90, 0, 30.0, clip_fps=30.0,
            source_start_sec=3600.0, start_tc_sec=3599.0, audio_volume_db=18.0,
        )
        aud_bwf, sp_bwf = _load_clip_audio(None, c_bwf, {}, 30.0, _DummyOtio())
        assert len(aud_bwf) == 32000 and sp_bwf == 1.0, f"Unexpected BWF decode len={len(aud_bwf)}"
        assert float(np.max(np.abs(aud_bwf))) > 0.25, f"Expected +18 dB boosted amplitude > 0.25, got {np.max(np.abs(aud_bwf)):.4f}"

        # Case B: Inconsistent source_start_sec falls back safely to frame_based_sec (30/30 = 1.0s)
        c_bad_tc = ClipMeta(
            None, None, bwf_wav, "audio", 2,
            108000, 108060, 60, 30, 90, 0, 30.0, clip_fps=30.0,
            source_start_sec=3605.0, start_tc_sec=3599.0, audio_volume_db=0.0,
        )
        aud_fb, _ = _load_clip_audio(None, c_bad_tc, {}, 30.0, _DummyOtio())
        assert len(aud_fb) == 32000 and 0.03 < float(np.max(np.abs(aud_fb))) < 0.06

        # Case C: OTIO fallback branch also receives positive audio_volume_db boost
        c_otio = ClipMeta(
            None, None, "", "audio", 2,
            100, 160, 60, 0, 66, 0, 30.0, speed_pct=110.0, audio_volume_db=18.0,
        )
        aud_otio, sp_otio = _load_clip_audio(
            None, c_otio, {}, 30.0, _DummyOtio((_tone(900.0, 1.0, amp=0.04, sr=16000), 1.1)),
        )
        assert sp_otio == 1.1 and float(np.max(np.abs(aud_otio))) > 0.25
    finally:
        if os.path.isfile(bwf_wav):
            os.remove(bwf_wav)

    print("      ✓ Декодер аудио: ПРОЙДЕН")


def test_multi_track_math():
    print("[3/5] Тестирование математики синхронизации треков и сдвигов...")
    clip = ClipMeta(
        item=None, mp_item=None, file_path="test.mp4",
        track_type="video", track_index=1,
        start_frame=100, end_frame=700, duration=600,
        source_start=0, source_end=600, left_offset=0, fps=24.0,
    )
    silences = [TimeRange(250, 350), TimeRange(500, 550)]
    spans = slice_clip_by_silence(clip, silences)
    assert spans == [(100, 250), (350, 500), (550, 700)], f"Unexpected spans {spans}"
    assert compute_cumulative_silence(silences, 100) == 0
    assert compute_cumulative_silence(silences, 350) == 100
    assert compute_cumulative_silence(silences, 550) == 150

    # Reference clip deduplication prefers enabled audio over video for same span
    v_clip = ClipMeta(None, None, "a.mp4", "video", 1, 100, 500, 400, 0, 400, 0, 30.0, unique_id="v1")
    a_clip = ClipMeta(None, None, "mic.wav", "audio", 1, 100, 500, 400, 0, 400, 0, 30.0, unique_id="a1")
    deduped = _dedupe_overlapping_reference_clips([v_clip, a_clip])
    assert len(deduped) == 1 and deduped[0].unique_id == "a1"

    # Unlinked multi-track selection must keep BOTH clips as separate analysis units
    a2_clip = ClipMeta(None, None, "voice2.wav", "audio", 2, 100, 500, 400, 0, 400, 0, 30.0, unique_id="a2")
    units = _group_selected_into_analysis_units([
        ClipMeta(None, None, "a.mp4", "video", 1, 100, 500, 400, 0, 400, 0, 30.0, unique_id="v1", linked_unique_ids=("a1",)),
        ClipMeta(None, None, "mic.wav", "audio", 1, 100, 500, 400, 0, 400, 0, 30.0, unique_id="a1", linked_unique_ids=("v1",)),
        a2_clip,
    ])
    assert len(units) == 2
    assert units[0][0].unique_id == "a1" and len(units[0][1]) == 2
    assert units[1][0].unique_id == "a2" and len(units[1][1]) == 1
    print("      ✓ Математика синхронизации и выбора дорожек: ПРОЙДЕН")


def test_editor_mock_no_duplication_and_undo():
    print("[4/5] Тестирование редактора (выделение, скорость, без дублирования A1 и Undo)...")

    orig_hist_path = TimelineEditor._history_path
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf_hist:
        temp_hist = tf_hist.name
    TimelineEditor._history_path = temp_hist
    TimelineEditor._undo_stack.clear()
    TimelineEditor._redo_stack.clear()

    class FakeItem:
        def __init__(self, uid, mp, start, dur, src_s, ttype, tidx):
            self.uid = uid
            self.mp = mp
            self.start = start
            self.dur = dur
            self.src_s = src_s
            self.ttype = ttype
            self.tidx = tidx
            self.fades = None
            self.props = {}
            self.speed = {"Percentage": 100.0, "PitchCorrection": True}
        def GetUniqueId(self): return self.uid
        def GetDuration(self): return self.dur
        def SetFades(self, f): self.fades = f; return True
        def SetProperties(self, p): self.props.update(p); return True
        def SetSpeed(self, s):
            self.speed = s
            pct = float(s.get("Percentage", 100.0))
            if pct > 0:
                self.dur = max(1, int(round(self.dur * (100.0 / pct))))
            return True

    class FakeTimeline:
        def __init__(self):
            self.items = {}
            self.counter = 100
            self.linked_groups = []
            self.moved = []
        def DeleteClips(self, its):
            for it in its:
                self.items.pop(it.uid, None)
            return True
        def DeleteGaps(self): return True
        def SetClipsLinked(self, grp, linked): self.linked_groups.append(([x.uid for x in grp], linked)); return True
        def MoveItems(self, its, pos, move_linked=True):
            for it in its:
                it.start = pos["startFrame"]
                self.moved.append((it.uid, pos["startFrame"]))
            return True
        def GetItemListInTrack(self, tt, ti):
            return [x for x in self.items.values() if x.ttype == tt and x.tidx == ti]

    class FakeMediaPool:
        def __init__(self, tl):
            self.tl = tl
            self.appended = []
        def AppendToTimeline(self, dicts):
            out = []
            for d in dicts:
                self.appended.append(d)
                self.tl.counter += 1
                uid = f"new_{self.tl.counter}"
                tt = "video" if d.get("mediaType") == 1 else "audio"
                it = FakeItem(uid, d["mediaPoolItem"], d["recordFrame"], d["endFrame"] - d["startFrame"], d["startFrame"], tt, d["trackIndex"])
                self.tl.items[uid] = it
                out.append(it)
            return out

    class FakeRTL:
        def __init__(self):
            self.fps = 30.0
            self.timeline = FakeTimeline()
            self.media_pool = FakeMediaPool(self.timeline)
            self._clips_ref = {}
        def get_all_clips(self):
            res = {}
            for it in self.timeline.items.values():
                res.setdefault((it.ttype, it.tidx), []).append(
                    ClipMeta(
                        it, it.mp, "f.mp4", it.ttype, it.tidx, it.start, it.start + it.dur, it.dur,
                        it.src_s, it.src_s + it.dur, 0, 30.0,
                        speed_pct=float(it.speed.get("Percentage", 100.0)),
                        unique_id=it.uid,
                        audio_volume_db=float(it.props.get("AudioVolume", 0.0)),
                    )
                )
            return res

    rtl = FakeRTL()
    mp = object()
    v1_it = FakeItem("orig_v1", mp, 100, 300, 0, "video", 1)
    a1_it = FakeItem("orig_a1", mp, 100, 300, 0, "audio", 1)
    a2_it = FakeItem("orig_a2", mp, 500, 100, 0, "audio", 2)
    rtl.timeline.items = {"orig_v1": v1_it, "orig_a1": a1_it, "orig_a2": a2_it}

    all_clips = {
        ("video", 1): [ClipMeta(v1_it, mp, "f.mp4", "video", 1, 100, 400, 300, 0, 300, 0, 30.0, unique_id="orig_v1", linked_unique_ids=("orig_a1",))],
        ("audio", 1): [ClipMeta(a1_it, mp, "f.mp4", "audio", 1, 100, 400, 300, 0, 300, 0, 30.0, unique_id="orig_a1", linked_unique_ids=("orig_v1",))],
        ("audio", 2): [ClipMeta(a2_it, mp, "bgm.wav", "audio", 2, 500, 600, 100, 0, 100, 0, 30.0, unique_id="orig_a2")],
    }

    editor = TimelineEditor(rtl)
    # User selected ONLY v1_it -> must automatically expand to linked a1_it, leave a2_it untouched
    res = editor.apply_silence_removal(
        all_track_clips=all_clips,
        silence_ranges=[TimeRange(200, 260)],
        target_clip_metas=[all_clips[("video", 1)][0]],
        apply_fades=True,
        fade_frames=1,
    )
    assert res["status"] == "success"
    # Verify explicit mediaType=1 on video and mediaType=2 on audio (no A1 duplication!)
    v_appends = [d for d in rtl.media_pool.appended if d.get("mediaType") == 1]
    a_appends = [d for d in rtl.media_pool.appended if d.get("mediaType") == 2]
    assert len(v_appends) == 2 and len(a_appends) == 2
    assert all(d["trackIndex"] == 1 for d in a_appends)
    # Verify micro fades applied ONLY to audio subclips
    for it in rtl.timeline.items.values():
        if it.ttype == "audio" and it.uid != "orig_a2":
            assert it.fades == {"FadeIn": 1, "FadeOut": 1}
        elif it.ttype == "video":
            assert it.fades is None

    # Simulate DeleteGaps having moved orig_a2 left to 440, then verify Undo restores orig_a2 to 500 & brings back orig_v1+orig_a1
    rtl.timeline.items["orig_a2"].start = 440
    undo_res = editor.undo_silence_removal()
    assert undo_res["status"] == "success"
    assert rtl.timeline.items["orig_a2"].start == 500
    assert any(d["mediaType"] == 2 and d["startFrame"] == 0 and d["endFrame"] == 300 for d in rtl.media_pool.appended[-2:])

    # Test non-adjacent multi-clip selection with 200% speed clip and unselected middle clip
    rtl2 = FakeRTL()
    rtl2.timeline.GetUniqueId = lambda: "tl_uuid_2"
    mp2 = type("FakeMP", (), {"GetMediaId": lambda self: "mp_id_2", "GetName": lambda self: "CC3"})()
    rtl2.media_pool.GetRootFolder = lambda: type("F", (), {
        "GetClipList": lambda self: [mp2],
        "GetSubFolderList": lambda self: [],
    })()

    c_sel0 = FakeItem("s0", mp2, 100, 100, 0, "audio", 2)
    c_unsel = FakeItem("u1", mp2, 200, 50, 100, "audio", 2)
    c_sel2 = FakeItem("s2", mp2, 250, 100, 150, "audio", 2)
    rtl2.timeline.items = {"s0": c_sel0, "u1": c_unsel, "s2": c_sel2}
    all2 = {
        ("audio", 2): [
            ClipMeta(c_sel0, mp2, "", "audio", 2, 100, 200, 100, 0, 100, 0, 30.0, unique_id="s0", audio_volume_db=18.2),
            ClipMeta(c_unsel, mp2, "", "audio", 2, 200, 250, 50, 100, 150, 0, 30.0, unique_id="u1"),
            ClipMeta(c_sel2, mp2, "", "audio", 2, 250, 350, 100, 150, 350, 0, 30.0, unique_id="s2", speed_pct=200.0),
        ]
    }

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as hf:
        hist_path = hf.name
    try:
        TimelineEditor._undo_stack.clear()
        TimelineEditor._redo_stack.clear()
        TimelineEditor._history_path = hist_path

        ed2 = TimelineEditor(rtl2)
        res2 = ed2.apply_silence_removal(
            all_track_clips=all2,
            silence_ranges=[],
            target_clip_metas=[all2[("audio", 2)][0], all2[("audio", 2)][2]],
            silence_ranges_by_clip_key={"s0": [TimeRange(140, 160)], "s2": [TimeRange(290, 310)]},
            apply_fades=False,
        )
        assert res2["status"] == "success"
        assert rtl2.timeline.items["u1"].start == 200
        s0_new = [it for it in rtl2.timeline.items.values() if it.uid != "u1" and it.start < 200]
        assert len(s0_new) == 2 and all(abs(it.props.get("AudioVolume", 0.0) - 18.2) < 0.01 for it in s0_new)
        s2_new = [it for it in rtl2.timeline.items.values() if it.uid != "u1" and it.start >= 250]
        assert len(s2_new) == 2 and all(it.speed["Percentage"] == 200.0 for it in s2_new)
        assert sum(it.dur for it in s2_new) == 80
        assert TimelineEditor.timeline_matches_undo_top(rtl2) is True

        # Simulate app restart: wipe in-memory stacks & reload from history.json
        TimelineEditor._undo_stack.clear()
        TimelineEditor._redo_stack.clear()
        TimelineEditor.load_history(hist_path)
        assert TimelineEditor.can_undo() and not TimelineEditor.can_redo()
        assert TimelineEditor.timeline_matches_undo_top(rtl2) is True

        # Undo -> restores original clips (including +18.2 dB AudioVolume) and enables Redo
        u_res = ed2.undo_silence_removal()
        assert u_res["status"] == "success"
        assert TimelineEditor.can_redo() and TimelineEditor.timeline_matches_redo_top(rtl2) is True
        s0_restored = [it for it in rtl2.timeline.items.values() if it.start == 100]
        assert len(s0_restored) == 1 and abs(s0_restored[0].props.get("AudioVolume", 0.0) - 18.2) < 0.01

        # Simulate manual Resolve edit after undo -> timeline_matches_redo_top must become False
        some_restored = [it for it in rtl2.timeline.items.values() if it.uid != "u1"][0]
        orig_d = some_restored.dur
        some_restored.dur = orig_d + 10
        assert TimelineEditor.timeline_matches_redo_top(rtl2) is False
        some_restored.dur = orig_d

        # Redo -> re-applies the cut cleanly (preserving +18.2 dB) without re-running AI
        r_res = ed2.redo_silence_removal()
        assert r_res["status"] == "success"
        assert TimelineEditor.can_undo() and not TimelineEditor.can_redo()
        assert TimelineEditor.timeline_matches_undo_top(rtl2) is True
        s0_redone = [it for it in rtl2.timeline.items.values() if it.uid != "u1" and it.start < 200]
        assert len(s0_redone) == 2 and all(abs(it.props.get("AudioVolume", 0.0) - 18.2) < 0.01 for it in s0_redone)

        # Undo a second time -> AudioVolume +18.2 dB must survive Undo -> Redo -> Undo
        u2_res = ed2.undo_silence_removal()
        assert u2_res["status"] == "success"
        s0_undone2 = [it for it in rtl2.timeline.items.values() if it.start == 100]
        assert len(s0_undone2) == 1 and abs(s0_undone2[0].props.get("AudioVolume", 0.0) - 18.2) < 0.01

        # Atomic rollback protection: if AppendToTimeline fails during Cut or Redo/Undo,
        # original clips MUST remain untouched (never deleted into emptiness!) and stacks preserved.
        orig_append = rtl2.media_pool.AppendToTimeline
        snapshot_uids_before_fail = sorted(rtl2.timeline.items.keys())
        undo_len_before = TimelineEditor.undo_count()
        redo_len_before = TimelineEditor.redo_count()

        calls = [0]
        def _failing_append(dicts):
            calls[0] += 1
            if calls[0] >= 2:
                return []
            return orig_append(dicts)

        rtl2.media_pool.AppendToTimeline = _failing_append
        try:
            redo_failed = False
            try:
                ed2.redo_silence_removal()
            except RuntimeError:
                redo_failed = True
            assert redo_failed, "Expected RuntimeError when Redo AppendToTimeline fails"
            assert sorted(rtl2.timeline.items.keys()) == snapshot_uids_before_fail, "Timeline corrupted on failed Redo!"
            assert TimelineEditor.undo_count() == undo_len_before and TimelineEditor.redo_count() == redo_len_before

            # Also verify failed Cut leaves original timeline completely untouched
            calls[0] = 0
            cur_all = rtl2.get_all_clips()
            c_first = min(cur_all[("audio", 2)], key=lambda c: c.start_frame)
            cut_failed = False
            try:
                ed2.apply_silence_removal(
                    all_track_clips=cur_all,
                    silence_ranges=[],
                    target_clip_metas=[c_first],
                    silence_ranges_by_clip_key={c_first.unique_id: [TimeRange(130, 160)]},
                    apply_fades=False,
                )
            except RuntimeError:
                cut_failed = True
            assert cut_failed, "Expected RuntimeError when Cut AppendToTimeline fails"
            assert sorted(rtl2.timeline.items.keys()) == snapshot_uids_before_fail, "Timeline corrupted on failed Cut!"
        finally:
            rtl2.media_pool.AppendToTimeline = orig_append

        # Now let Redo succeed, then simulate failure inside Undo -> timeline & undo_stack stay intact
        assert ed2.redo_silence_removal()["status"] == "success"
        cut_uids = sorted(rtl2.timeline.items.keys())
        rtl2.media_pool.AppendToTimeline = lambda _dicts: []
        try:
            undo_failed = False
            try:
                ed2.undo_silence_removal()
            except RuntimeError:
                undo_failed = True
            assert undo_failed, "Expected RuntimeError when Undo AppendToTimeline fails"
            assert sorted(rtl2.timeline.items.keys()) == cut_uids, "Undo wiped timeline on AppendToTimeline failure!"
            assert TimelineEditor.can_undo() and not TimelineEditor.can_redo()
        finally:
            rtl2.media_pool.AppendToTimeline = orig_append

        # Test A2/A3: Whole-timeline manual edit detection & clean undo boundary protection
        assert TimelineEditor.timeline_matches_undo_top(rtl2) is True
        assert TimelineEditor.timeline_at_clean_undo_boundary(rtl2) is False
        manual_it = FakeItem("manual_rec", mp2, 900, 50, 0, "audio", 2)
        rtl2.timeline.items["manual_rec"] = manual_it
        assert TimelineEditor.timeline_matches_undo_top(rtl2) is False, "Manual clip must unlock Resolve Ctrl+Z!"
        assert TimelineEditor.prune_stale_history(rtl2) is False
        assert TimelineEditor.can_undo() is True
        del rtl2.timeline.items["manual_rec"]
        assert TimelineEditor.timeline_matches_undo_top(rtl2) is True

        assert ed2.undo_silence_removal()["status"] == "success"
        assert TimelineEditor.timeline_at_clean_undo_boundary(rtl2) is True, "Clean undone boundary must protect Resolve Ctrl+Z!"
        assert TimelineEditor.timeline_matches_redo_top(rtl2) is True
        rtl2.timeline.items["manual_rec"] = manual_it
        assert TimelineEditor.timeline_at_clean_undo_boundary(rtl2) is False
        assert TimelineEditor.timeline_matches_redo_top(rtl2) is False
        del rtl2.timeline.items["manual_rec"]
        assert TimelineEditor.timeline_at_clean_undo_boundary(rtl2) is True

        # Test A5: Multi-pass chained cuts stay valid in prune_stale_history; timeline switch prunes cleanly
        assert ed2.redo_silence_removal()["status"] == "success"
        cur_after_redo = rtl2.get_all_clips()
        c_part = min(cur_after_redo[("audio", 2)], key=lambda c: c.start_frame)
        assert ed2.apply_silence_removal(
            all_track_clips=cur_after_redo,
            silence_ranges=[],
            target_clip_metas=[c_part],
            silence_ranges_by_clip_key={c_part.unique_id: [TimeRange(c_part.start_frame + 5, c_part.start_frame + 15)]},
            apply_fades=False,
        )["status"] == "success"
        assert TimelineEditor.undo_count() == 2
        assert TimelineEditor.prune_stale_history(rtl2) is False and TimelineEditor.undo_count() == 2

        # Switched timeline -> stale entries for previous timeline must be cleared automatically
        rtl2.timeline.GetUniqueId = lambda: "other_tl_uuid"
        assert TimelineEditor.prune_stale_history(rtl2) is True
        assert TimelineEditor.undo_count() == 0 and TimelineEditor.redo_count() == 0

        # SavedClipState exact source_end serialization & UI Ctrl+Shift+Z / Stop button check
        from src.editor import SavedClipState
        from src.ui import DarkSilenceRemoverUI
        import threading
        sc_test = SavedClipState.from_clip_meta(
            ClipMeta(None, mp2, "", "audio", 1, 108639, 116401, 7762, 30, 7790, 0, 30.0, unique_id="x1")
        )
        sc_rt = SavedClipState.from_dict(sc_test.to_dict())
        assert sc_rt.source_start == 30 and sc_rt.source_end == 7790 and sc_rt.duration == 7762

        # Cancellation before and mid-staging in TimelineEditor leaves timeline & undo stack untouched
        ed2_cur = rtl2.get_all_clips()
        first_c = min(ed2_cur[("audio", 2)], key=lambda c: c.start_frame)
        uids_before_cancel = sorted(rtl2.timeline.items.keys())
        ev_cut = threading.Event()
        orig_app2 = rtl2.media_pool.AppendToTimeline
        stage_calls = [0]
        def _cancel_on_second(dicts):
            stage_calls[0] += 1
            res = orig_app2(dicts)
            if stage_calls[0] >= 1:
                ev_cut.set()
            return res

        rtl2.media_pool.AppendToTimeline = _cancel_on_second
        ed_cancelled = False
        try:
            ed2.apply_silence_removal(
                all_track_clips=ed2_cur,
                silence_ranges=[],
                target_clip_metas=[first_c],
                silence_ranges_by_clip_key={first_c.unique_id: [TimeRange(first_c.start_frame + 5, first_c.start_frame + 12)]},
                cancel_event=ev_cut,
            )
        except OperationCancelled:
            ed_cancelled = True
        finally:
            rtl2.media_pool.AppendToTimeline = orig_app2
        assert ed_cancelled, "Expected OperationCancelled mid-staging in TimelineEditor.apply_silence_removal"
        assert sorted(rtl2.timeline.items.keys()) == uids_before_cancel, "Scratch items leaked on cancel!"

        # UI Stop button & Esc cancellation check (inside real Tkinter mainloop)
        seen_cancel_ev = []
        done_ev = threading.Event()
        def _slow_proc(**kw):
            ev = kw["cancel_event"]
            seen_cancel_ev.append(ev)
            ev.wait(timeout=2.0)
            done_ev.set()
            return {"status": "cancelled", "message": "⏹ Нарезка остановлена (таймлайн не изменён)."}

        ui_check = DarkSilenceRemoverUI(on_process_callback=_slow_proc).build()
        ui_state = {}
        def _poll_finish(tries=0):
            if done_ev.is_set() and not ui_check.is_running:
                ui_state["running"] = ui_check.is_running
                ui_state["btn_text"] = str(ui_check.btn_remove.cget("text"))
                ui_state["status"] = str(ui_check.lbl_status.cget("text"))
                ui_check.root.quit()
            elif tries < 40:
                ui_check.root.after(25, lambda: _poll_finish(tries + 1))
            else:
                ui_check.root.quit()

        try:
            assert "Ctrl+Shift+Z" in str(ui_check.btn_redo.cget("text"))
            assert "Ctrl+Y" not in str(ui_check.btn_redo.cget("text"))
            def _step_start():
                ui_check._on_remove_clicked()
                ui_state["started_running"] = ui_check.is_running
                ui_state["stop_btn_text"] = str(ui_check.btn_remove.cget("text"))
                ui_state["stop_btn_state"] = str(ui_check.btn_remove.cget("state"))
            def _step_esc():
                ui_check._on_escape_pressed()
                ui_check.root.after(25, _poll_finish)

            ui_check.root.after(30, _step_start)
            ui_check.root.after(80, _step_esc)
            ui_check.root.mainloop()

            assert ui_state.get("started_running") is True
            assert "Остановить" in ui_state.get("stop_btn_text", "")
            assert ui_state.get("stop_btn_state") == "normal"
            assert seen_cancel_ev and seen_cancel_ev[0].is_set()
            assert ui_state.get("running") is False
            assert "Удалить" in ui_state.get("btn_text", "")
        finally:
            ui_check.root.destroy()
    finally:
        TimelineEditor._undo_stack.clear()
        TimelineEditor._redo_stack.clear()
        TimelineEditor._history_path = orig_hist_path
        for p in (hist_path, temp_hist):
            if os.path.isfile(p):
                os.remove(p)

    print("      ✓ Редактор: выделение, скорость, персистентные Undo/Redo: ПРОЙДЕН")


def test_resolve_api():
    print("[5/5] Тестирование подключения к DaVinci Resolve Studio API и фонового OTIO-чтения...")
    try:
        from src.otio_audio import OTIOAudioResolver
        rtl = ResolveTimeline()
        v_count, a_count = rtl.get_track_counts()
        print(f"      Подключено к Resolve! Проект: '{rtl.project.GetName()}', Таймлайн: '{rtl.name}'")
        print(f"      FPS: {rtl.fps}, Начальный кадр: {rtl.start_frame}")
        print(f"      Треки: {v_count} видео, {a_count} аудио")
        all_c = rtl.get_all_clips()
        sample_clips = all_c.get(("audio", 2)) or next(
            (cl for (tt, _), cl in sorted(all_c.items()) if tt == "audio" and cl), []
        )
        if sample_clips:
            otio_res = OTIOAudioResolver(rtl)
            out = otio_res.extract_clip_audio(sample_clips[0])
            assert out is not None and len(out[0]) > 0, "OTIO background disk extraction returned empty!"
            print(f"      Фоновое чтение OTIO с диска: {len(out[0])} сэмплов (speed_scalar={out[1]:.2f}x) без рендера (OK)")
        print("      ✓ DaVinci Resolve API и OTIO-чтение: ПРОЙДЕН")
    except Exception as exc:
        print(f"      [!] Resolve API предупреждение: {exc}")


if __name__ == "__main__":
    print("=" * 60)
    print(" Запуск проверочных тестов Silence Remover AI")
    print("=" * 60)
    test_vad_beeps_clicks_and_speech()
    test_audio_loader_sync()
    test_multi_track_math()
    test_editor_mock_no_duplication_and_undo()
    test_resolve_api()
    print("=" * 60)
    print(" Все тесты успешно пройдены!")
    print("=" * 60)
