"""
vad_engine.py - Neural Voice Activity Detection (Silero VAD v5 ONNX)
with Spectral Breath & Sigh Filtering and Timeline Frame Mapping.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional
import numpy as np

# Silero VAD v5 model constants
VAD_SAMPLE_RATE = 16000
WINDOW_SIZE = 512      # 32 ms per chunk
CONTEXT_SIZE = 64      # prepended context samples
MODEL_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"


@dataclass
class TimeRange:
    """Interval defined by start and end (in samples, seconds, or frames)."""
    start: int
    end: int

    @property
    def duration(self) -> int:
        return max(0, self.end - self.start)


class SileroVAD:
    """Pure NumPy + ONNX Runtime runner for Silero VAD v5."""

    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            # Place model adjacent to project root
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "silero_vad.onnx")

        self.model_path = model_path
        self._session = None
        self._state = None
        self._context = None

    def ensure_model(self, progress_cb: Optional[Callable[[str], None]] = None) -> None:
        """Downloads the ONNX model if not already present."""
        if not os.path.isfile(self.model_path):
            if progress_cb:
                progress_cb("Загрузка нейросети Silero VAD v5 (~2 МБ)...")
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, self.model_path)
            if progress_cb:
                progress_cb("Нейросеть успешно загружена.")

    def load(self, progress_cb: Optional[Callable[[str], None]] = None) -> None:
        """Initializes the ONNX runtime inference session."""
        if self._session is not None:
            return
        self.ensure_model(progress_cb)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.reset_states()

    def reset_states(self, batch_size: int = 1) -> None:
        self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
        self._context = np.zeros((batch_size, CONTEXT_SIZE), dtype=np.float32)

    def forward_chunk(self, chunk: np.ndarray) -> float:
        """
        Accepts a chunk of 512 float32 samples.
        Returns speech probability [0.0 .. 1.0].
        """
        if len(chunk.shape) == 1:
            chunk = chunk[np.newaxis, :]
        batch_size = chunk.shape[0]

        full_x = np.concatenate([self._context, chunk], axis=1).astype(np.float32)
        ort_inputs = {
            "input": full_x,
            "state": self._state,
            "sr": np.array(VAD_SAMPLE_RATE, dtype=np.int64),
        }
        out, state = self._session.run(None, ort_inputs)
        self._state = state
        self._context = full_x[:, -CONTEXT_SIZE:]
        return float(out[0][0])


class VADEngine:
    """High-level voice activity detector with breath filtering and speech/silence mapping."""

    def __init__(self, model_path: Optional[str] = None):
        self.vad = SileroVAD(model_path)

    def analyze_audio(
        self,
        audio: np.ndarray,
        *,
        threshold: float = 0.45,
        min_speech_ms: int = 80,
        min_silence_ms: int = 250,
        pad_before_ms: int = 70,
        pad_after_ms: int = 90,
        filter_breaths: bool = True,
        cut_hesitations: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> List[TimeRange]:
        """
        Runs Silero VAD on audio array (16 kHz float32).
        Returns list of speech intervals (in sample indices), cutting out silence,
        breaths, and prolonged hesitation vowels ('aaaa', 'eeee', 'mmmm').
        """
        self.vad.load(progress_cb=lambda s: progress_cb(0.0, s) if progress_cb else None)
        self.vad.reset_states()

        audio_len = len(audio)
        if audio_len < WINDOW_SIZE:
            return []

        # 1. Compute chunk probabilities
        speech_probs = []
        neg_threshold = max(0.12, threshold - 0.15)
        total_chunks = audio_len // WINDOW_SIZE

        for idx, start_sample in enumerate(range(0, audio_len - WINDOW_SIZE + 1, WINDOW_SIZE)):
            chunk = audio[start_sample : start_sample + WINDOW_SIZE]
            prob = self.vad.forward_chunk(chunk)
            speech_probs.append(prob)

            if progress_cb and (idx % 100 == 0 or idx == total_chunks - 1):
                pct = (idx / max(1, total_chunks)) * 100.0
                progress_cb(pct, f"Нейросетевой анализ аудио: {pct:.0f}%")

        # 2. State-machine to extract raw speech intervals
        min_speech_samples = int(min_speech_ms * VAD_SAMPLE_RATE / 1000)
        min_silence_samples = int(min_silence_ms * VAD_SAMPLE_RATE / 1000)

        triggered = False
        speech_intervals: List[TimeRange] = []
        cur_speech_start = 0
        cur_silence_start = 0

        for i, prob in enumerate(speech_probs):
            sample_pos = i * WINDOW_SIZE

            if prob >= threshold and not triggered:
                # Speech onset
                triggered = True
                cur_speech_start = sample_pos
                continue

            if prob < neg_threshold and triggered:
                # Possible silence onset
                if cur_silence_start == 0:
                    cur_silence_start = sample_pos

                # Check if silence duration threshold reached
                if (sample_pos - cur_silence_start) >= min_silence_samples:
                    speech_end = cur_silence_start
                    if (speech_end - cur_speech_start) >= min_speech_samples:
                        speech_intervals.append(TimeRange(cur_speech_start, speech_end))
                    triggered = False
                    cur_silence_start = 0
            else:
                if triggered:
                    cur_silence_start = 0

        # Close tail interval if audio ended during speech
        if triggered:
            speech_end = audio_len
            if (speech_end - cur_speech_start) >= min_speech_samples:
                speech_intervals.append(TimeRange(cur_speech_start, speech_end))

        if not speech_intervals:
            return []

        # 3. Cut out prolonged monotone filler sounds ('aaaa', 'eeee', 'mmmm' > 0.55s)
        if cut_hesitations:
            speech_intervals = self._cut_hesitations(audio, speech_intervals)

        if not speech_intervals:
            return []

        # 4. Filter breaths and extraneous noises
        if filter_breaths:
            speech_intervals = self._filter_breaths(audio, speech_intervals)

        if not speech_intervals:
            return []

        # 5. Apply pre-speech and post-speech padding
        pad_b_samples = int(pad_before_ms * VAD_SAMPLE_RATE / 1000)
        pad_a_samples = int(pad_after_ms * VAD_SAMPLE_RATE / 1000)

        padded_intervals: List[TimeRange] = []
        for s in speech_intervals:
            padded_start = max(0, s.start - pad_b_samples)
            padded_end = min(audio_len, s.end + pad_a_samples)
            padded_intervals.append(TimeRange(padded_start, padded_end))

        # 6. Merge overlapping or closely adjacent intervals
        merged = self._merge_intervals(padded_intervals, gap_tolerance=min_silence_samples // 2)
        return merged

    @staticmethod
    def _cut_hesitations(
        audio: np.ndarray,
        intervals: List[TimeRange],
        min_hesitation_ms: int = 300,
        max_flux: float = 0.22,
    ) -> List[TimeRange]:
        """
        Detects and cuts out monotone filler sounds ('aaaa', 'eeee', 'mmmm', 'yyyy' >= 300ms).
        Articulate speech phonemes change rapidly every 40-100ms (flux > 0.35).
        Prolonged hesitation vowels have virtually stationary spectral envelope (flux < 0.22).
        """
        sr = VAD_SAMPLE_RATE  # 16000
        hop = 512  # 32ms
        min_frames = max(3, int((min_hesitation_ms / 1000.0) * sr / hop))
        result: List[TimeRange] = []

        for it in intervals:
            seg = audio[it.start : it.end]
            if len(seg) < hop * min_frames:
                result.append(it)
                continue

            frames = [seg[j : j + hop] for j in range(0, len(seg) - hop + 1, hop)]
            if len(frames) < 2:
                result.append(it)
                continue

            # Compute normalized FFT for each frame
            ffts = [np.abs(np.fft.rfft(f * np.hanning(len(f)))) for f in frames]
            ffts = [f / (np.linalg.norm(f) + 1e-9) for f in ffts]
            fluxes = np.array([np.sum((ffts[k] - ffts[k - 1]) ** 2) for k in range(1, len(ffts))])
            rms_vals = np.array([np.sqrt(np.mean(f ** 2)) for f in frames[1:]])

            # A frame is a monotone vowel filler if flux < max_flux and rms > 0.02
            is_filler_frame = (fluxes < max_flux) & (rms_vals > 0.02)

            # Mark contiguous runs of filler frames >= min_frames
            is_filler_sample = np.zeros(len(seg), dtype=bool)
            cur_start = None
            for i, val in enumerate(is_filler_frame):
                if val:
                    if cur_start is None:
                        cur_start = i
                else:
                    if cur_start is not None:
                        if (i - cur_start) >= min_frames:
                            s_s = (cur_start + 1) * hop
                            s_e = min(len(seg), (i + 1) * hop)
                            is_filler_sample[s_s:s_e] = True
                        cur_start = None
            if cur_start is not None and (len(is_filler_frame) - cur_start) >= min_frames:
                s_s = (cur_start + 1) * hop
                s_e = len(seg)
                is_filler_sample[s_s:s_e] = True

            # Convert kept non-filler segments back to TimeRange
            cursor = 0
            while cursor < len(seg):
                if not is_filler_sample[cursor]:
                    s_idx = cursor
                    while cursor < len(seg) and not is_filler_sample[cursor]:
                        cursor += 1
                    e_idx = cursor
                    if (e_idx - s_idx) >= int(0.08 * sr):  # keep spans >= 80ms
                        result.append(TimeRange(it.start + s_idx, it.start + e_idx))
                else:
                    cursor += 1

        return result

    def get_silence_timeline_ranges(
        self,
        audio: np.ndarray,
        clip_tl_start: int,
        clip_duration: int,
        fps: float,
        *,
        threshold: float = 0.45,
        min_silence_ms: int = 250,
        pad_before_ms: int = 70,
        pad_after_ms: int = 90,
        filter_breaths: bool = True,
        cut_hesitations: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> List[TimeRange]:
        """
        Returns list of SILENCE and noise intervals in timeline frame coordinates.
        """
        speech_intervals = self.analyze_audio(
            audio,
            threshold=threshold,
            min_speech_ms=80,
            min_silence_ms=min_silence_ms,
            pad_before_ms=pad_before_ms,
            pad_after_ms=pad_after_ms,
            filter_breaths=filter_breaths,
            cut_hesitations=cut_hesitations,
            progress_cb=progress_cb,
        )

        audio_len = len(audio)
        clip_end_frame = clip_tl_start + clip_duration

        if not speech_intervals:
            # Entire clip is silence
            return [TimeRange(clip_tl_start, clip_end_frame)]

        # Invert speech to silence (in samples)
        silence_samples: List[TimeRange] = []

        # Gap before first speech
        if speech_intervals[0].start > 0:
            silence_samples.append(TimeRange(0, speech_intervals[0].start))

        # Gaps between speech intervals
        for i in range(len(speech_intervals) - 1):
            gap_start = speech_intervals[i].end
            gap_end = speech_intervals[i + 1].start
            if gap_end > gap_start:
                silence_samples.append(TimeRange(gap_start, gap_end))

        # Gap after last speech
        if speech_intervals[-1].end < audio_len:
            silence_samples.append(TimeRange(speech_intervals[-1].end, audio_len))

        # Convert sample ranges to timeline frames
        silence_frames: List[TimeRange] = []
        for s in silence_samples:
            f_start = clip_tl_start + int(round((s.start / VAD_SAMPLE_RATE) * fps))
            f_end = clip_tl_start + int(round((s.end / VAD_SAMPLE_RATE) * fps))
            # Clamp to clip boundaries
            f_start = max(clip_tl_start, min(clip_end_frame, f_start))
            f_end = max(clip_tl_start, min(clip_end_frame, f_end))
            if f_end > f_start:
                silence_frames.append(TimeRange(f_start, f_end))

        return silence_frames

    @staticmethod
    def _filter_breaths(audio: np.ndarray, intervals: List[TimeRange]) -> List[TimeRange]:
        """
        Detects sharp inhalations/breaths while strictly preserving quiet whisper.
        - Only checks short segments (< 250 ms)
        - High spectral centroid (> 2600 Hz)
        - Very low RMS (< 0.04)
        - High zero-crossing rate (> 0.12)
        - High ratio of high-frequency energy (> 2800 Hz)
        """
        kept: List[TimeRange] = []
        for it in intervals:
            dur_ms = (it.end - it.start) / VAD_SAMPLE_RATE * 1000.0
            # Whisper and drawn-out vowels last > 250ms and are always preserved
            if dur_ms < 250.0:
                seg = audio[it.start : it.end]
                if len(seg) < 64:
                    continue

                # 1. RMS Energy
                rms = float(np.sqrt(np.mean(seg ** 2)))

                # 2. Zero Crossing Rate (ZCR)
                signs = np.sign(seg)
                diffs = np.abs(np.diff(signs))
                zcr = float(np.sum(diffs) / (2.0 * len(seg)))

                # 3. Spectral Centroid via FFT
                fft_vals = np.abs(np.fft.rfft(seg))
                freqs = np.linspace(0, VAD_SAMPLE_RATE / 2.0, len(fft_vals))
                total_energy = float(np.sum(fft_vals)) + 1e-12
                centroid = float(np.sum(freqs * fft_vals) / total_energy)

                # 4. High-frequency ratio (> 2800 Hz)
                hf_mask = freqs >= 2800.0
                hf_energy = float(np.sum(fft_vals[hf_mask]))
                hf_ratio = hf_energy / total_energy

                # Sharp inhalation signature: very short, quiet, high-frequency noise
                is_breath = (
                    centroid > 2600.0
                    and rms < 0.04
                    and zcr > 0.12
                    and hf_ratio > 0.55
                )
                if is_breath:
                    # Skip this segment (classified as breath)
                    continue

            kept.append(it)
        return kept

    @staticmethod
    def _merge_intervals(intervals: List[TimeRange], gap_tolerance: int = 0) -> List[TimeRange]:
        if not intervals:
            return []
        sorted_ints = sorted(intervals, key=lambda x: x.start)
        merged: List[TimeRange] = [TimeRange(sorted_ints[0].start, sorted_ints[0].end)]

        for current in sorted_ints[1:]:
            last = merged[-1]
            if current.start <= last.end + gap_tolerance:
                last.end = max(last.end, current.end)
            else:
                merged.append(TimeRange(current.start, current.end))
        return merged
