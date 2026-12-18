"""
vad_engine.py - Hybrid Neural Speech Purification Engine:
  1. True quiet-frame noise floor + Silero VAD v5 (no dense-speech threshold inflation)
  2. Sustained quiet-pause detection (catches quiet inhales/room pauses without clipping consonants)
  3. Multi-frame spectral anti-beep ("писки") and isolated click filters
  4. faster-whisper (small) word-level semantic verification (keeps real speech only,
     protects multi-word phrases from false hesitation cuts)
  5. Frame-accurate timeline silence mapping
"""

from __future__ import annotations

import os
import re
import threading
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import numpy as np

# Audio & Silero VAD v5 constants
VAD_SAMPLE_RATE = 16000
WINDOW_SIZE = 512      # 32 ms per chunk
CONTEXT_SIZE = 64      # prepended context samples
MODEL_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"

# Standalone hesitation / filler tokens (multi-char only inside phrases; isolated 1-char groans checked separately)
_HESITATION_WORD_RE = re.compile(r"^(?:э{2,}|а{2,}|м{2,}|у{2,}|о{2,}|ы{2,}|эм+|ам+|хм+|мм+|ээ*|аа*)$")
_STANDALONE_FILLER_TOKENS = frozenset({"а", "э", "у", "ы", "м", "х", "к", "п", "т", "о", "и", "эм", "ам", "хм", "мм", "ээ", "аа", "ну", "ага", "угу"})
_NON_WORD_CHAR_RE = re.compile(r"[^\wа-яА-ЯёЁ]")
_BRACKETED_TAG_RE = re.compile(r"^\s*[\[\(\*♪].*[\]\)\*♪]\s*$")
_HALLUCINATION_PHRASES = (
    "субтитр",
    "редактор",
    "корректор",
    "продолжение следует",
    "спасибо за просмотр",
    "подписывайтесь",
    "музыка",
    "мелодия",
    "аплодисменты",
    "смех",
    "вздох",
    "кашель",
    "тишина",
    "music",
    "applause",
    "laughter",
    "dimatorzok",
    "amara.org",
)

# Cough / sharp non-speech burst detector.
# A cough is a short, very loud, spectrally broad event: 5-8x louder than the
# speaker's own median level, much flatter spectrum (noise, not a voiced tone),
# and with energy pushed up into 600-1500 Hz instead of the 400 Hz vowel region.
# Silero marks it as "speech" (it is loud and voice-shaped) and Whisper often
# transcribes it as a word, which is why it survived the old pipeline.
COUGH_LOUD_RATIO = 3.0      # vs. median speech level of the same clip
COUGH_MIN_FLATNESS = 0.14   # spectral flatness; speech vowels sit at 0.07-0.09
COUGH_MIN_CENTROID = 600.0  # Hz; speech vowels sit at ~400 Hz
COUGH_MAX_LOW_RATIO = 0.86  # share of energy below 800 Hz; speech is ~0.93
COUGH_MIN_MS = 90
COUGH_MAX_MS = 900          # longer loud passages are shouting/singing, not a cough
COUGH_MERGE_GAP_MS = 130    # two-burst coughs are joined into one range
COUGH_TAIL_LOUD_RATIO = 2.6  # tail frames: still much louder than speech
COUGH_TAIL_MIN_FLATNESS = 0.30  # ...and still noise-flat, not a voiced vowel
COUGH_TAIL_GROW_MS = 110     # how far the tail may extend from a confirmed burst

# The loudness-independent cue. A shout is the same voice pushed louder, so any
# "loud vs. speech" ratio fires on it too; a cough is broadband noise and
# crosses zero far more often than any voiced sound, at any volume.
# Measured on real material: speech 0.074 (identical at x1, x2, x6 gain),
# cough 0.17-0.28.
COUGH_MIN_ZCR = 0.13

# The decisive cue: attack. A cough is born out of near-silence, so its first
# frames are tens to hundreds of times louder than the 150 ms before it
# (measured: 23x ... 406x on real coughs). A shout ramps up gradually, and a
# sibilant inside a shout is preceded by a loud vowel, so its attack stays near
# 1x - measured across x2...x20 gain, no frame ever exceeded 8x while every real
# cough did. This is what keeps shouting safe without weakening cough removal.
COUGH_MIN_ATTACK = 10.0
COUGH_ATTACK_WINDOW_MS = 150.0


@dataclass
class TimeRange:
    """Interval defined by start and end (in samples, seconds, or frames)."""
    start: int
    end: int

    @property
    def duration(self) -> int:
        return max(0, self.end - self.start)


class OperationCancelled(Exception):
    """Raised cleanly when the user stops an in-progress silence removal operation."""


class SileroVAD:
    """Pure NumPy + ONNX Runtime runner for Silero VAD v5."""

    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "silero_vad.onnx")

        self.model_path = model_path
        self._session = None
        self._state = None
        self._context = None
        self._lock = threading.Lock()

    def ensure_model(self, progress_cb: Optional[Callable[[str], None]] = None) -> None:
        """Downloads the ONNX model if not already present."""
        if not os.path.isfile(self.model_path):
            if progress_cb:
                progress_cb("Загрузка нейросети Silero VAD v5 (~2 МБ)...")
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, self.model_path)
            if progress_cb:
                progress_cb("Нейросеть Silero загружена.")

    def load(self, progress_cb: Optional[Callable[[str], None]] = None) -> None:
        """Initializes the ONNX runtime inference session."""
        with self._lock:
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


class WhisperVerifier:
    """Thread-safe shared loader & runner for faster-whisper word verification."""

    _instance_lock = threading.Lock()
    _shared_model = None
    _shared_model_name: Optional[str] = None

    @classmethod
    def load(cls, model_size: str = "small", progress_cb: Optional[Callable[[str], None]] = None):
        """Loads and caches WhisperModel on CPU int8 using all available threads."""
        with cls._instance_lock:
            if cls._shared_model is not None and cls._shared_model_name == model_size:
                return cls._shared_model

            if progress_cb:
                progress_cb(f"Загрузка речевой нейросети Whisper ({model_size})...")

            from faster_whisper import WhisperModel

            threads = max(4, os.cpu_count() or 4)
            try:
                model = WhisperModel(
                    model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=threads,
                )
            except Exception:
                if model_size != "base":
                    model = WhisperModel(
                        "base",
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=threads,
                    )
                    model_size = "base"
                else:
                    raise

            cls._shared_model = model
            cls._shared_model_name = model_size
            return model

    @classmethod
    def preload_async(cls, model_size: str = "small") -> None:
        """Warms up WhisperModel in background on app start."""
        def _bg():
            try:
                cls.load(model_size=model_size)
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()


def _is_valid_whisper_word(
    word_text: str,
    word_prob: float,
    seg_no_speech: float,
    seg_logprob: float,
    cut_hesitations: bool,
) -> bool:
    """Returns True when a Whisper token represents real spoken speech rather than filler/hallucination."""
    if not word_text or _BRACKETED_TAG_RE.match(word_text):
        return False
    clean = _NON_WORD_CHAR_RE.sub("", word_text).lower()
    if not clean:
        return False
    if cut_hesitations and len(clean) >= 2 and _HESITATION_WORD_RE.match(clean):
        return False
    if word_prob < 0.10 and seg_no_speech > 0.78 and len(clean) <= 2:
        return False
    if seg_logprob < -1.25 and seg_no_speech > 0.75:
        return False
    return True


def _is_hallucinated_segment(seg_text: str, seg_no_speech: float, seg_logprob: float, word_count: int) -> bool:
    """Detects common Whisper silence/noise/sound-effect hallucinations."""
    if _BRACKETED_TAG_RE.match(seg_text):
        return True
    stripped = seg_text.strip()
    low = stripped.lower()
    if any(h in low for h in _HALLUCINATION_PHRASES):
        if seg_no_speech > 0.35 or seg_logprob < -0.75 or word_count <= 4:
            return True
    # All-caps short non-speech sound descriptions (e.g. 'СПОКОЙНАЯ МУЗЫКА', 'ЗВУК КЛИКА')
    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) >= 4 and stripped == stripped.upper() and (seg_no_speech > 0.45 or seg_logprob < -0.90):
        return True
    if seg_logprob < -1.15 and seg_no_speech > 0.78:
        return True
    return False


def _island_pitch_harmonicity(seg: np.ndarray) -> Tuple[float, float]:
    """
    Fast vectorized pitch-range autocorrelation (75..450 Hz) via FFT.
    Returns `(max_harmonicity, p75_harmonicity)` across 32 ms frames (step 16 ms).
    Real vowels exceed 0.75-0.98; unvoiced clicks/hisses/rustles sit below 0.52.
    """
    if len(seg) < WINDOW_SIZE:
        return 0.0, 0.0
    hop = WINDOW_SIZE // 2
    n_lags = 214  # 16000 / 75 Hz
    min_lag = 35  # 16000 / 450 Hz
    peaks: List[float] = []
    for s in range(0, len(seg) - WINDOW_SIZE + 1, hop):
        w = seg[s : s + WINDOW_SIZE].astype(np.float64)
        w = w - float(np.mean(w))
        sq = w * w
        total_e = float(np.sum(sq))
        if total_e < 1e-7:
            continue
        cum = np.cumsum(sq)
        lags = np.arange(min_lag, n_lags)
        ea = cum[-1 - lags]
        eb = total_e - cum[lags - 1]
        denom = np.sqrt(np.maximum(ea * eb, 1e-18))
        ac = np.fft.irfft(np.abs(np.fft.rfft(w, n=1024)) ** 2)[:n_lags]
        peaks.append(float(np.max(ac[min_lag:n_lags] / denom)))
    if not peaks:
        return 0.0, 0.0
    arr = np.asarray(peaks, dtype=np.float32)
    return float(np.max(arr)), float(np.percentile(arr, 75))


class VADEngine:
    """
    High-precision hybrid voice activity & speech purifier:
      - True quiet-frame noise floor + Silero VAD v5
      - Sustained low-energy pause detection (catches quiet inhales/room pauses >= min_silence_ms)
      - Multi-frame spectral anti-beep ("писки") and isolated click filters
      - Whisper word-level verification on candidate regions
    """

    def __init__(self, model_path: Optional[str] = None, whisper_size: str = "small"):
        self.vad = SileroVAD(model_path)
        self.whisper_size = whisper_size

    @classmethod
    def preload_models(cls) -> None:
        """Preloads Silero VAD and Whisper in background threads."""
        def _bg():
            try:
                SileroVAD().load()
                WhisperVerifier.load("small")
            except Exception:
                pass
        threading.Thread(target=_bg, daemon=True).start()

    def analyze_audio(
        self,
        audio: np.ndarray,
        *,
        threshold: float = 0.40,
        min_speech_ms: int = 80,
        min_silence_ms: int = 250,
        pad_before_ms: int = 70,
        pad_after_ms: int = 85,
        filter_breaths: bool = True,
        cut_hesitations: bool = True,
        cut_coughs: bool = True,
        cough_speech_level: Optional[float] = None,
        use_whisper: bool = True,
        language: str = "ru",
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[TimeRange]:
        """
        Detects real spoken speech intervals (in sample indices), removing silence,
        sustained quiet inhales/pauses, tonal beeps/squeaks ("писки"), clicks,
        standalone fillers, and coughs / sharp non-speech bursts.

        ``cough_speech_level`` is the speaker's RMS level measured on
        neighbouring material. Pass it when analysing a short piece that may
        itself be a cough, otherwise the detector compares the cough to itself.
        """
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled("Нарезка остановлена пользователем.")

        audio_len = len(audio)
        if audio_len < WINDOW_SIZE:
            return []

        self.vad.load(progress_cb=lambda s: progress_cb(0.0, s) if progress_cb else None)
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled("Нарезка остановлена пользователем.")
        self.vad.reset_states()

        n_frames = audio_len // WINDOW_SIZE
        if n_frames == 0:
            return []

        # 1. Extract per-frame Silero VAD probability and acoustic features (32 ms grid)
        vad_probs = np.zeros(n_frames, dtype=np.float32)
        rms = np.zeros(n_frames, dtype=np.float32)
        pk_freq = np.zeros(n_frames, dtype=np.float32)
        pk_ratio = np.zeros(n_frames, dtype=np.float32)
        flatness = np.zeros(n_frames, dtype=np.float32)
        low_ratio = np.zeros(n_frames, dtype=np.float32)
        centroid = np.zeros(n_frames, dtype=np.float32)
        zcr = np.zeros(n_frames, dtype=np.float32)

        hann = np.hanning(WINDOW_SIZE).astype(np.float32)
        freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / VAD_SAMPLE_RATE)
        valid_mask = freqs >= 80.0
        low_mask = (freqs >= 80.0) & (freqs <= 800.0)
        freqs_valid = freqs[valid_mask]

        for idx in range(n_frames):
            if cancel_event is not None and (idx & 31) == 0 and cancel_event.is_set():
                raise OperationCancelled("Нарезка остановлена пользователем.")
            s = idx * WINDOW_SIZE
            chunk = audio[s : s + WINDOW_SIZE]
            vad_probs[idx] = self.vad.forward_chunk(chunk)
            rms[idx] = float(np.sqrt(np.mean(chunk * chunk)))

            spec = np.abs(np.fft.rfft(chunk * hann))
            spec_v = spec[valid_mask]
            power_v = spec_v * spec_v
            p_tot = float(np.sum(power_v)) + 1e-12

            pk_idx = int(np.argmax(spec_v))
            lo = max(0, pk_idx - 2)
            hi = min(len(spec_v), pk_idx + 3)
            pk_freq[idx] = float(freqs_valid[pk_idx])
            pk_ratio[idx] = float(np.sum(power_v[lo:hi]) / p_tot)

            low_energy = float(np.sum(spec[low_mask] ** 2))
            low_ratio[idx] = low_energy / p_tot

            mean_mag = float(np.mean(spec_v)) + 1e-12
            geo_mean = float(np.exp(np.mean(np.log(spec_v + 1e-12))))
            flatness[idx] = geo_mean / mean_mag

            # Spectral centroid: the center of mass of the spectrum. Speech
            # vowels concentrate near 400 Hz, while a cough spreads up into
            # 600-1500 Hz. Peak frequency does NOT separate them (a cough's
            # strongest single bin often sits at 90 Hz), so centroid it is.
            centroid[idx] = float(np.sum(freqs_valid * power_v) / p_tot)

            # Zero-crossing rate: the share of adjacent sample pairs that cross
            # zero. Broadband noise (a cough) changes direction far more often
            # than a voiced tone, and this does not depend on loudness at all.
            zcr[idx] = float(np.mean(np.diff(np.sign(chunk)) != 0))

            if progress_cb and (idx % 200 == 0 or idx == n_frames - 1):
                pct = (idx / max(1, n_frames)) * 40.0
                progress_cb(pct, f"Анализ звука и частот: {int(pct * 2.5)}%")

        # 2. True quiet-frame noise floor (never inflated on dense speech!)
        low_vad_rms = rms[vad_probs < 0.15]
        if len(low_vad_rms) >= 5:
            noise_floor = float(np.percentile(low_vad_rms, 50))
        else:
            noise_floor = float(np.percentile(rms, 3))
        dead_silence_rms = max(0.0018, min(0.0045, noise_floor * 2.2))

        speech_frames_rms = rms[vad_probs >= 0.50]
        speech_median = float(np.median(speech_frames_rms)) if len(speech_frames_rms) >= 10 else 0.035

        # Threshold for sustained quiet pauses/inhales (e.g. 0.006-0.009) ONLY if sustained >= ~190ms
        sustained_pause_rms = max(dead_silence_rms * 1.5, min(0.0095, speech_median * 0.22))

        # 3. Multi-frame spectral beep/squeak ("писки") detection
        raw_beep_hi = (pk_freq >= 950.0) & (pk_ratio >= 0.68) & (flatness < 0.20)
        raw_beep_extreme = (pk_freq >= 850.0) & (pk_ratio >= 0.85) & (flatness < 0.15)
        is_beep = self._keep_min_run_frames(raw_beep_hi, min_frames=2) | raw_beep_extreme

        # 4. Initial active mask: preserves quiet consonants while cutting true dead silence & beeps
        vad_gate = min(0.24, max(0.16, threshold * 0.52))
        strong_rms = max(0.015, dead_silence_rms * 5.0)
        active = (rms >= dead_silence_rms) & (~is_beep) & ((vad_probs >= vad_gate) | (rms >= strong_rms))

        # Cut sustained low-energy pause/breath spans (>= min_pause_frames) even if Silero LSTM stays high
        frame_ms = (WINDOW_SIZE / VAD_SAMPLE_RATE) * 1000.0
        min_sustained_pause_frames = max(5, int(round(max(160.0, min_silence_ms * 0.72) / frame_ms)))
        is_quiet_pause_frame = (rms < sustained_pause_rms) & (rms < speech_median * 0.30)
        active = self._clear_sustained_runs(active, is_quiet_pause_frame, min_frames=min_sustained_pause_frames)

        # Suppress sustained edge breath/hiss tails (>= 4 frames = 128 ms) without touching short word fricatives
        if filter_breaths:
            breath_ceil = max(0.0045, min(0.0065, dead_silence_rms * 1.8))
            is_breath = (rms < breath_ceil) & (flatness > 0.48) & (low_ratio < 0.30) & (vad_probs < 0.85)
            active = self._strip_breath_runs(active, is_breath, min_run_frames=4)

        # Bridge internal non-beep micro-dips (< max(96ms, min_silence_ms * 0.45)) so stop consonants never split words
        bridge_frames = max(2, int(round(min(130.0, max(64.0, min_silence_ms * 0.42)) / frame_ms)))
        active = self._bridge_short_nonbeep_gaps(active, is_beep, max_gap_frames=bridge_frames)

        # Drop isolated 1-2 frame (<= 64 ms) clicks/pops surrounded by >= 160 ms silence on both sides
        active = self._drop_isolated_clicks(active, max_click_frames=2, guard_silence_frames=5)

        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled("Нарезка остановлена пользователем.")

        # Cut coughs and sharp non-speech bursts. Done before Whisper because a
        # cough is loud and voice-shaped: VAD calls it speech, and Whisper often
        # turns it into a word, so it used to survive every later filter.
        cough_ranges: List[TimeRange] = []
        if cut_coughs:
            cough_ranges = self._detect_cough_bursts(
                audio, rms, flatness, centroid, low_ratio, VAD_SAMPLE_RATE,
                speech_level=cough_speech_level,
                zcr=zcr,
            )
            for cr in cough_ranges:
                f0 = max(0, cr.start // WINDOW_SIZE)
                f1 = min(len(active), (cr.end + WINDOW_SIZE - 1) // WINDOW_SIZE)
                active[f0:f1] = False

        islands = self._mask_to_ranges(active, audio_len)
        if not islands:
            return []

        # 5. Filter out unvoiced noise/breath/rustle/click islands before & alongside Whisper
        unvoiced_rejected: List[TimeRange] = []
        voiced_islands: List[TimeRange] = []
        for isl in islands:
            if isl.duration >= int(0.12 * VAD_SAMPLE_RATE):
                f0 = max(0, isl.start // WINDOW_SIZE)
                f1 = min(len(flatness), max(f0 + 1, (isl.end + WINDOW_SIZE - 1) // WINDOW_SIZE))
                mean_flat = float(np.mean(flatness[f0:f1]))
                if mean_flat >= 0.44 or isl.duration <= int(0.75 * VAD_SAMPLE_RATE):
                    hn_max, hn_p75 = _island_pitch_harmonicity(audio[isl.start : isl.end])
                    is_unvoiced_noise = (hn_max < 0.55) or (
                        isl.duration <= int(0.65 * VAD_SAMPLE_RATE) and mean_flat >= 0.46 and hn_p75 < 0.52
                    )
                    if is_unvoiced_noise:
                        unvoiced_rejected.append(isl)
                        continue
            voiced_islands.append(isl)

        islands = voiced_islands
        if not islands:
            return []

        # 6. Whisper word-level semantic verification (rejects non-speech beeps/coughs/noise)
        rejected_ranges: List[TimeRange] = list(unvoiced_rejected)
        single_word_islands: List[TimeRange] = []

        if use_whisper:
            kept_islands, rejected_by_whisper, word_counts = self._verify_islands_with_whisper(
                audio=audio,
                islands=islands,
                vad_probs=vad_probs,
                rms=rms,
                language=language,
                cut_hesitations=cut_hesitations,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
            rejected_ranges.extend(rejected_by_whisper)
            for isl, wc in zip(kept_islands, word_counts):
                if wc <= 1:
                    single_word_islands.append(isl)
        else:
            min_speech_samples = int(min_speech_ms * VAD_SAMPLE_RATE / 1000)
            kept_islands = [it for it in islands if it.duration >= min_speech_samples]
            rejected_ranges = [it for it in islands if it.duration < min_speech_samples]
            single_word_islands = list(kept_islands)

        if not kept_islands:
            return []

        # 6. Only run spectral monotone hesitation cutting on isolated <=1-word islands (never slice multi-word phrases!)
        if cut_hesitations and single_word_islands:
            single_set = {(x.start, x.end) for x in single_word_islands}
            refined_islands: List[TimeRange] = []
            for isl in kept_islands:
                if (isl.start, isl.end) in single_set and isl.duration >= int(0.65 * VAD_SAMPLE_RATE):
                    refined_islands.extend(
                        self._cut_hesitations(audio, [isl], min_hesitation_ms=650, max_flux=0.14)
                    )
                else:
                    refined_islands.append(isl)
            kept_islands = refined_islands

        if not kept_islands:
            return []

        # 7. Secondary breath filter only on short isolated survivors (< 300ms)
        if filter_breaths:
            before_breath = kept_islands
            kept_islands = self._filter_breaths(audio, kept_islands)
            kept_set = {(x.start, x.end) for x in kept_islands}
            rejected_ranges.extend(x for x in before_breath if (x.start, x.end) not in kept_set)

        if not kept_islands:
            return []

        # 8. Merge pauses strictly shorter than user's slider (only keep gap separate if a real unwanted sound was inside!)
        min_silence_samples = int(min_silence_ms * VAD_SAMPLE_RATE / 1000)
        beep_ranges = self._mask_to_ranges(is_beep, audio_len)
        significant_unwanted = [
            r for r in (rejected_ranges + beep_ranges + cough_ranges)
            if r.duration >= int(0.064 * VAD_SAMPLE_RATE)
        ]
        significant_unwanted.sort(key=lambda r: r.start)

        grouped = self._merge_short_natural_pauses(
            kept_islands,
            min_silence_samples=min_silence_samples,
            unwanted_ranges=significant_unwanted,
        )

        # 9. Apply gentle protective edge padding (preserves initial plosives & trailing letters)
        eff_pad_b = min(
            int(pad_before_ms * VAD_SAMPLE_RATE / 1000),
            int(min_silence_samples * 0.25),
        )
        eff_pad_a = min(
            int(pad_after_ms * VAD_SAMPLE_RATE / 1000),
            int(min_silence_samples * 0.30),
        )
        if min_silence_samples >= int(0.1 * VAD_SAMPLE_RATE):
            eff_pad_b = max(eff_pad_b, int(0.025 * VAD_SAMPLE_RATE))
            eff_pad_a = max(eff_pad_a, int(0.030 * VAD_SAMPLE_RATE))

        padded = self._apply_safe_padding(
            grouped,
            audio_len=audio_len,
            pad_before=eff_pad_b,
            pad_after=eff_pad_a,
            forbidden_ranges=significant_unwanted,
        )

        # Merge any micro-gaps (< 80 ms) so Resolve never creates jarring 1-2 frame jump cuts inside words
        min_cut_samples = min(int(0.080 * VAD_SAMPLE_RATE), max(int(0.035 * VAD_SAMPLE_RATE), int(min_silence_samples * 0.32)))
        return self._merge_intervals(padded, gap_tolerance=min_cut_samples)

    def _verify_islands_with_whisper(
        self,
        audio: np.ndarray,
        islands: List[TimeRange],
        vad_probs: np.ndarray,
        rms: np.ndarray,
        *,
        language: str = "ru",
        cut_hesitations: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[List[TimeRange], List[TimeRange], List[int]]:
        """
        Packs active acoustic islands into compact phrase batches and verifies each island
        against Whisper word timestamps. Returns (kept_islands, rejected_islands, word_counts).
        """
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled("Нарезка остановлена пользователем.")

        model = WhisperVerifier.load(
            self.whisper_size,
            progress_cb=lambda msg: progress_cb(42.0, msg) if progress_cb else None,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled("Нарезка остановлена пользователем.")

        sr = VAD_SAMPLE_RATE
        natural_gap_max = int(0.45 * sr)
        compact_sep_len = int(0.60 * sr)  # Clear 600ms separator prevents Whisper smearing words across gaps
        edge_pad = int(0.25 * sr)
        max_batch_samples = int(24.0 * sr)

        batches: List[List[TimeRange]] = []
        cur_batch: List[TimeRange] = [islands[0]]
        cur_compact_len = edge_pad + islands[0].duration

        for isl in islands[1:]:
            gap = isl.start - cur_batch[-1].end
            added_gap = gap if gap <= natural_gap_max else compact_sep_len
            if cur_compact_len + added_gap + isl.duration + edge_pad > max_batch_samples:
                batches.append(cur_batch)
                cur_batch = [isl]
                cur_compact_len = edge_pad + isl.duration
            else:
                cur_batch.append(isl)
                cur_compact_len += added_gap + isl.duration
        batches.append(cur_batch)

        kept: List[TimeRange] = []
        rejected: List[TimeRange] = []
        kept_word_counts: List[int] = []

        for b_idx, batch in enumerate(batches):
            if cancel_event is not None and cancel_event.is_set():
                raise OperationCancelled("Нарезка остановлена пользователем.")
            if progress_cb:
                pct = 45.0 + (b_idx / max(1, len(batches))) * 45.0
                progress_cb(pct, f"Проверка речи ИИ Whisper ({b_idx + 1}/{len(batches)})...")

            chunks: List[np.ndarray] = [np.zeros(edge_pad, dtype=np.float32)]
            cursor = edge_pad
            island_spans: List[Tuple[int, int, int]] = []

            for i_idx, isl in enumerate(batch):
                if i_idx > 0:
                    prev = batch[i_idx - 1]
                    gap = isl.start - prev.end
                    if gap <= natural_gap_max:
                        if gap > 0:
                            chunks.append(audio[prev.end : isl.start])
                            cursor += gap
                    else:
                        chunks.append(np.zeros(compact_sep_len, dtype=np.float32))
                        cursor += compact_sep_len

                seg = audio[isl.start : isl.end]
                chunks.append(seg)
                island_spans.append((cursor, cursor + len(seg), i_idx))
                cursor += len(seg)

            chunks.append(np.zeros(edge_pad, dtype=np.float32))
            compact_audio = np.concatenate(chunks).astype(np.float32, copy=False)

            segs, _ = model.transcribe(
                compact_audio,
                language=language,
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.70,
                log_prob_threshold=-1.2,
                beam_size=2,
            )

            valid_words: List[Tuple[int, int, float]] = []
            for seg in segs:
                if cancel_event is not None and cancel_event.is_set():
                    raise OperationCancelled("Нарезка остановлена пользователем.")
                seg_words = list(seg.words or [])
                if _is_hallucinated_segment(seg.text or "", seg.no_speech_prob, seg.avg_logprob, len(seg_words)):
                    continue
                for w in seg_words:
                    if not _is_valid_whisper_word(
                        w.word or "",
                        float(getattr(w, "probability", 1.0)),
                        float(seg.no_speech_prob),
                        float(seg.avg_logprob),
                        cut_hesitations,
                    ):
                        continue
                    ws = max(0, int(round(w.start * sr)))
                    we = min(len(compact_audio), int(round(w.end * sr)))
                    if we > ws:
                        valid_words.append((ws, we, float(getattr(w, "probability", 1.0))))

            word_hit_counts = [0] * len(batch)
            word_max_probs = [0.0] * len(batch)
            min_ov = int(0.032 * sr)

            for ws, we, wprob in valid_words:
                w_dur = we - ws
                overlapping: List[Tuple[int, float, int]] = []
                for cs, ce, i_idx in island_spans:
                    ov = min(we, ce) - max(ws, cs)
                    if ov >= min_ov or (w_dur < min_ov and ov > 0):
                        isl = batch[i_idx]
                        f0 = max(0, isl.start // WINDOW_SIZE)
                        f1 = min(len(rms), max(f0 + 1, (isl.end + WINDOW_SIZE - 1) // WINDOW_SIZE))
                        mean_rms_sq = float(np.mean(rms[f0:f1] ** 2))
                        overlapping.append((i_idx, ov * mean_rms_sq, ov))

                if not overlapping:
                    continue

                overlapping.sort(key=lambda item: item[1], reverse=True)
                main_idx = overlapping[0][0]
                word_hit_counts[main_idx] += 1
                if wprob > word_max_probs[main_idx]:
                    word_max_probs[main_idx] = wprob

                # Never let one word bleed onto another island across a >=0.45s gap!
                # Only allow multi-island credit when a long span (>0.65s) bridges a genuine natural micro-dip.
                if w_dur > int(0.65 * sr):
                    for i_idx, _, _ in overlapping[1:]:
                        lo_i, hi_i = min(main_idx, i_idx), max(main_idx, i_idx)
                        connected_naturally = all(
                            (batch[k + 1].start - batch[k].end) <= natural_gap_max
                            for k in range(lo_i, hi_i)
                        )
                        if not connected_naturally:
                            continue
                        isl = batch[i_idx]
                        f0 = max(0, isl.start // WINDOW_SIZE)
                        f1 = min(len(vad_probs), max(f0 + 1, (isl.end + WINDOW_SIZE - 1) // WINDOW_SIZE))
                        if isl.duration >= int(0.16 * sr) and float(np.max(vad_probs[f0:f1])) >= 0.70:
                            word_hit_counts[i_idx] += 1
                            if wprob > word_max_probs[i_idx]:
                                word_max_probs[i_idx] = wprob

            for i_idx, isl in enumerate(batch):
                # A single recognised word is not proof of speech: Whisper labels
                # coughs, laughs, claps and slammed doors as short words too.
                # An island survives only when it carries connected speech —
                # either at least two words, or one word that actually spans the
                # island instead of sitting on a sliver of it.
                words = word_hit_counts[i_idx]
                if words >= 2:
                    keep = True
                elif words == 1:
                    keep = isl.duration < int(0.62 * sr)
                else:
                    keep = False

                # Standalone re-check for short isolated 1-word / low-prob survivors
                # so batch speech cannot mask a hallucination or non-lexical groan ("А...", "Э!", noise).
                if keep and isl.duration <= int(0.55 * sr) and (words <= 1 or word_max_probs[i_idx] < 0.45):
                    if cancel_event is not None and cancel_event.is_set():
                        raise OperationCancelled("Нарезка остановлена пользователем.")
                    left_gap = (isl.start - batch[i_idx - 1].end) if i_idx > 0 else natural_gap_max + 1
                    right_gap = (batch[i_idx + 1].start - isl.end) if i_idx + 1 < len(batch) else natural_gap_max + 1
                    if min(left_gap, right_gap) >= int(0.30 * sr) or word_max_probs[i_idx] < 0.35:
                        iso_pad = np.zeros(int(0.20 * sr), dtype=np.float32)
                        iso_audio = np.concatenate([iso_pad, audio[isl.start : isl.end], iso_pad]).astype(np.float32, copy=False)
                        iso_segs, _ = model.transcribe(
                            iso_audio,
                            language=language,
                            word_timestamps=True,
                            vad_filter=False,
                            condition_on_previous_text=False,
                            no_speech_threshold=0.70,
                            log_prob_threshold=-1.2,
                            beam_size=2,
                        )
                        iso_words: List[Tuple[str, float, float, float]] = []
                        iso_bad_halluc = False
                        for isg in iso_segs:
                            isg_words = list(isg.words or [])
                            if _is_hallucinated_segment(isg.text or "", isg.no_speech_prob, isg.avg_logprob, len(isg_words)):
                                iso_bad_halluc = True
                                continue
                            for iw in isg_words:
                                iw_prob = float(getattr(iw, "probability", 1.0))
                                if _is_valid_whisper_word(iw.word or "", iw_prob, float(isg.no_speech_prob), float(isg.avg_logprob), cut_hesitations):
                                    clean_iw = _NON_WORD_CHAR_RE.sub("", iw.word or "").lower()
                                    if clean_iw:
                                        iso_words.append((clean_iw, iw_prob, float(isg.no_speech_prob), float(isg.avg_logprob)))
                        if iso_bad_halluc or not iso_words:
                            keep = False
                        elif len(iso_words) == 1:
                            tok, iprob, ins, _ilp = iso_words[0]
                            if ins >= 0.60 and iprob < 0.50:
                                keep = False
                            elif cut_hesitations and tok in _STANDALONE_FILLER_TOKENS and (ins >= 0.42 or iprob < 0.50):
                                keep = False

                if keep:
                    kept.append(isl)
                    kept_word_counts.append(words)
                else:
                    rejected.append(isl)

        return kept, rejected, kept_word_counts

    @staticmethod
    def _keep_min_run_frames(mask: np.ndarray, min_frames: int = 2) -> np.ndarray:
        """Retains True runs only when they span at least `min_frames` consecutive frames."""
        out = np.zeros_like(mask, dtype=bool)
        n = len(mask)
        i = 0
        while i < n:
            if mask[i]:
                s = i
                while i < n and mask[i]:
                    i += 1
                if (i - s) >= min_frames:
                    out[s:i] = True
            else:
                i += 1
        return out

    @staticmethod
    def _clear_sustained_runs(active: np.ndarray, cond: np.ndarray, min_frames: int) -> np.ndarray:
        """Clears `active` on sustained contiguous runs of `cond` >= `min_frames`."""
        out = active.copy()
        n = len(out)
        i = 0
        while i < n:
            if cond[i]:
                s = i
                while i < n and cond[i]:
                    i += 1
                if (i - s) >= min_frames:
                    out[s:i] = False
            else:
                i += 1
        return out

    @staticmethod
    def _bridge_short_nonbeep_gaps(
        active: np.ndarray,
        is_beep: np.ndarray,
        max_gap_frames: int,
    ) -> np.ndarray:
        """Bridges brief internal dips inside speech unless a beep occurred inside the dip."""
        out = active.copy()
        n = len(out)
        i = 0
        while i < n:
            if not out[i]:
                s = i
                while i < n and not out[i]:
                    i += 1
                if s > 0 and i < n and (i - s) <= max_gap_frames:
                    if not np.any(is_beep[s:i]):
                        out[s:i] = True
            else:
                i += 1
        return out

    @staticmethod
    def _strip_breath_runs(active: np.ndarray, is_breath: np.ndarray, min_run_frames: int = 4) -> np.ndarray:
        """Removes breath/hiss frame runs (>= min_run_frames) at phrase edges or spanning >= min_run_frames+1."""
        out = active.copy()
        n = len(out)
        i = 0
        while i < n:
            if out[i] and is_breath[i]:
                start = i
                while i < n and out[i] and is_breath[i]:
                    i += 1
                run_len = i - start
                at_edge = (start == 0) or (not out[start - 1]) or (i == n) or (not out[i])
                if (at_edge and run_len >= min_run_frames) or (run_len >= min_run_frames + 1):
                    out[start:i] = False
            else:
                i += 1
        return out

    @staticmethod
    def _drop_isolated_clicks(
        active: np.ndarray,
        max_click_frames: int = 2,
        guard_silence_frames: int = 5,
    ) -> np.ndarray:
        """Drops brief isolated click/pop bursts surrounded by clear silence."""
        out = active.copy()
        n = len(out)
        i = 0
        while i < n:
            if out[i]:
                start = i
                while i < n and out[i]:
                    i += 1
                run_len = i - start
                if run_len <= max_click_frames:
                    left_ok = not np.any(out[max(0, start - guard_silence_frames) : start])
                    right_ok = not np.any(out[i : min(n, i + guard_silence_frames)])
                    if left_ok and right_ok:
                        out[start:i] = False
            else:
                i += 1
        return out

    @staticmethod
    def _detect_cough_bursts(
        audio: np.ndarray,
        rms: np.ndarray,
        flatness: np.ndarray,
        centroid: np.ndarray,
        low_ratio: np.ndarray,
        sr: int,
        speech_level: Optional[float] = None,
        zcr: Optional[np.ndarray] = None,
    ) -> List[TimeRange]:
        """Finds coughs and sharp non-speech bursts (sample ranges).

        Silero VAD answers "is something happening here", not "is this a voice",
        so a cough passes as speech. These cues separate the two: a cough is far
        louder than the speaker's own median level, its spectrum is noise-flat
        rather than harmonic, and its energy sits higher than the vowel region.
        Every threshold is relative to this clip's own speech level, so the
        filter travels across microphones and recording levels.
        """
        n = min(len(rms), len(flatness), len(centroid), len(low_ratio))
        if n < 4:
            return []
        rms = rms[:n]
        flatness = flatness[:n]
        centroid = centroid[:n]
        low_ratio = low_ratio[:n]

        # Speaker level: median of the louder half of frames, so a couple of
        # coughs cannot drag the reference level up.
        #
        # `speech_level` may be supplied from the surrounding material. That
        # matters because the app works clip by clip: once the timeline has been
        # cut, a clip can BE a cough, and then its own median is the cough — the
        # ratio collapses to 1.0 and nothing is detected. A level measured on a
        # longer stretch keeps the comparison honest.
        if speech_level is None or speech_level <= 0:
            loud = rms[rms > np.percentile(rms, 60)]
            speech_level = float(np.median(loud)) if len(loud) else float(np.median(rms))
        speech_level = max(speech_level, 0.01)

        # Loudness alone cannot separate a cough from a shout: shouting is the
        # same voice pushed louder, so every "x times louder than speech" test
        # fires on it too (verified: amplifying real speech 2x already tripped
        # the old detector). The one cue that does NOT move with volume is how
        # often the waveform crosses zero: a cough is broadband noise and
        # crosses 2-3x more often than any voiced sound. Measured on real
        # material: speech 0.074 at any gain, cough 0.17-0.28.
        if zcr is not None:
            z = zcr[:n]
            noisy = z > COUGH_MIN_ZCR
        else:
            noisy = True

        # Attack: how far the level jumps relative to the 150 ms just before.
        # This is the test that separates an event from sustained loud speech.
        frame_ms = WINDOW_SIZE / sr * 1000.0
        pre_frames = max(2, int(round(COUGH_ATTACK_WINDOW_MS / frame_ms)))
        attack = np.ones(n, dtype=np.float32)
        for i in range(pre_frames, n):
            before = float(np.median(rms[i - pre_frames : i]))
            attack[i] = rms[i] / max(before, 1e-6)

        cand = (
            (rms > speech_level * COUGH_LOUD_RATIO)
            & (flatness > COUGH_MIN_FLATNESS)
            & (centroid > COUGH_MIN_CENTROID)
            & (low_ratio < COUGH_MAX_LOW_RATIO)
            & noisy
            & (attack >= COUGH_MIN_ATTACK)
        )

        # A cough decays: its tail is still several times louder than speech but
        # has already dropped in pitch, so the spectral tests stop matching.
        # Anything loud *and still noise-flat* next to an already-detected burst
        # belongs to it. The flatness part is essential: without it, a shout
        # (where nearly every frame is loud) lets the grown region crawl along
        # the whole phrase and glue scattered sibilants into one long defect.
        very_loud = (rms > speech_level * COUGH_TAIL_LOUD_RATIO) & (flatness > COUGH_TAIL_MIN_FLATNESS)
        if np.any(cand):
            grow = int(round(COUGH_TAIL_GROW_MS / (WINDOW_SIZE / sr * 1000.0)))
            grown = cand.copy()
            hits = np.flatnonzero(cand)
            for h in hits:
                lo = max(0, h - grow)
                hi = min(len(cand), h + grow + 1)
                grown[lo:hi] |= very_loud[lo:hi]
            # Repeat once so the growing front can walk into the tail.
            for h in np.flatnonzero(grown):
                lo = max(0, h - grow)
                hi = min(len(grown), h + grow + 1)
                grown[lo:hi] |= very_loud[lo:hi]
            cand = grown

        idx = np.flatnonzero(cand)
        if len(idx) == 0:
            return []

        # Join neighbouring hits: a real cough comes as 1-3 bursts a few
        # hundred milliseconds apart, and they should be cut as one piece.
        frame_ms = WINDOW_SIZE / sr * 1000.0
        merge_gap = max(1, int(round(COUGH_MERGE_GAP_MS / frame_ms)))
        min_frames = max(1, int(round(COUGH_MIN_MS / frame_ms)))
        max_frames = max(min_frames, int(round(COUGH_MAX_MS / frame_ms)))

        groups: List[List[int]] = [[int(idx[0])]]
        for j in idx[1:]:
            j = int(j)
            if j - groups[-1][-1] <= merge_gap:
                groups[-1].append(j)
            else:
                groups.append([j])

        ranges: List[TimeRange] = []
        for g in groups:
            span = g[-1] - g[0] + 1
            # Too long means sustained loud speech (shout, singing) — leave it.
            if span < min_frames or span > max_frames:
                continue
            start_s = g[0] * WINDOW_SIZE
            end_s = min(len(audio), (g[-1] + 1) * WINDOW_SIZE)
            if end_s > start_s:
                ranges.append(TimeRange(start_s, end_s))
        return ranges

    @staticmethod
    def _mask_to_ranges(mask: np.ndarray, audio_len: int) -> List[TimeRange]:
        ranges: List[TimeRange] = []
        n = len(mask)
        i = 0
        while i < n:
            if mask[i]:
                start_f = i
                while i < n and mask[i]:
                    i += 1
                end_s = min(audio_len, i * WINDOW_SIZE)
                start_s = start_f * WINDOW_SIZE
                if end_s > start_s:
                    ranges.append(TimeRange(start_s, end_s))
            else:
                i += 1
        return ranges

    @staticmethod
    def _merge_short_natural_pauses(
        intervals: List[TimeRange],
        min_silence_samples: int,
        unwanted_ranges: List[TimeRange],
    ) -> List[TimeRange]:
        """
        Merges consecutive speech intervals when the gap is strictly shorter than
        `min_silence_samples` AND contains no unwanted sounds (beeps/clicks/noise).
        """
        if not intervals:
            return []
        merged = [TimeRange(intervals[0].start, intervals[0].end)]
        for cur in intervals[1:]:
            prev = merged[-1]
            gap = cur.start - prev.end
            if gap < min_silence_samples:
                has_unwanted = any(
                    u.end > prev.end and u.start < cur.start
                    for u in unwanted_ranges
                )
                if not has_unwanted:
                    prev.end = max(prev.end, cur.end)
                    continue
            merged.append(TimeRange(cur.start, cur.end))
        return merged

    @staticmethod
    def _apply_safe_padding(
        intervals: List[TimeRange],
        audio_len: int,
        pad_before: int,
        pad_after: int,
        forbidden_ranges: List[TimeRange],
    ) -> List[TimeRange]:
        """Pads speech edges without extending into detected beeps or rejected noise."""
        padded: List[TimeRange] = []
        for it in intervals:
            # Speech must never grow over an unwanted range: a cough glued to a
            # word would otherwise come back through edge padding, which is
            # exactly how coughs survived after being detected.
            s = max(0, it.start - pad_before)
            e = min(audio_len, it.end + pad_after)
            for f in forbidden_ranges:
                if f.end <= it.start and f.end > s:
                    s = max(s, f.end)
                if f.start >= it.end and f.start < e:
                    e = min(e, f.start)
                # Overlapping unwanted range: clip the speech edge out of it.
                if f.start < e and f.end > s:
                    if f.start <= it.start:
                        s = max(s, f.end)
                    if f.end >= it.end:
                        e = min(e, f.start)
            if e > s:
                padded.append(TimeRange(s, e))
        return padded

    @staticmethod
    def _cut_hesitations(
        audio: np.ndarray,
        intervals: List[TimeRange],
        min_hesitation_ms: int = 650,
        max_flux: float = 0.14,
    ) -> List[TimeRange]:
        """
        Detects and cuts out monotone filler drones ('aaaa', 'eeee', 'mmmm' >= min_hesitation_ms).
        """
        sr = VAD_SAMPLE_RATE
        hop = 512
        min_frames = max(4, int((min_hesitation_ms / 1000.0) * sr / hop))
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

            win = np.hanning(hop)
            ffts = [np.abs(np.fft.rfft(f * win)) for f in frames]
            ffts = [f / (np.linalg.norm(f) + 1e-9) for f in ffts]
            fluxes = np.array([np.sum((ffts[k] - ffts[k - 1]) ** 2) for k in range(1, len(ffts))])
            rms_vals = np.array([np.sqrt(np.mean(f ** 2)) for f in frames[1:]])

            is_filler_frame = (fluxes < max_flux) & (rms_vals > 0.015)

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

            cursor = 0
            while cursor < len(seg):
                if not is_filler_sample[cursor]:
                    s_idx = cursor
                    while cursor < len(seg) and not is_filler_sample[cursor]:
                        cursor += 1
                    e_idx = cursor
                    if (e_idx - s_idx) >= int(0.08 * sr):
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
        threshold: float = 0.40,
        min_silence_ms: int = 250,
        pad_before_ms: int = 70,
        pad_after_ms: int = 85,
        filter_breaths: bool = True,
        cut_hesitations: bool = True,
        cut_coughs: bool = True,
        cough_speech_level: Optional[float] = None,
        use_whisper: bool = True,
        language: str = "ru",
        speed_scale: float = 1.0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[TimeRange]:
        """
        Returns list of SILENCE and unwanted-noise intervals in timeline frame coordinates.
        If `speed_scale != 1.0`, `audio` is assumed to be at 1.0x natural source speed and
        thresholds/frame mappings scale cleanly to the retimed timeline clip.
        """
        eff_scale = speed_scale if speed_scale > 0 else 1.0
        speech_intervals = self.analyze_audio(
            audio,
            threshold=threshold,
            min_speech_ms=max(40, int(round(80 * eff_scale))),
            min_silence_ms=max(60, int(round(min_silence_ms * eff_scale))),
            pad_before_ms=max(10, int(round(pad_before_ms * eff_scale))),
            pad_after_ms=max(10, int(round(pad_after_ms * eff_scale))),
            filter_breaths=filter_breaths,
            cut_hesitations=cut_hesitations,
            cut_coughs=cut_coughs,
            cough_speech_level=cough_speech_level,
            use_whisper=use_whisper,
            language=language,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

        audio_len = len(audio)
        clip_end_frame = clip_tl_start + clip_duration

        if not speech_intervals:
            return [TimeRange(clip_tl_start, clip_end_frame)]

        silence_samples: List[TimeRange] = []
        if speech_intervals[0].start > 0:
            silence_samples.append(TimeRange(0, speech_intervals[0].start))

        for i in range(len(speech_intervals) - 1):
            gap_start = speech_intervals[i].end
            gap_end = speech_intervals[i + 1].start
            if gap_end > gap_start:
                silence_samples.append(TimeRange(gap_start, gap_end))

        if speech_intervals[-1].end < audio_len:
            silence_samples.append(TimeRange(speech_intervals[-1].end, audio_len))

        silence_frames: List[TimeRange] = []
        eff_sample_rate = VAD_SAMPLE_RATE * eff_scale
        tail_snap_samples = max(32, int(0.05 * eff_sample_rate))
        for s in silence_samples:
            f_start = clip_tl_start if s.start == 0 else (
                clip_tl_start + int(round((s.start / eff_sample_rate) * fps))
            )
            f_end = clip_end_frame if s.end >= audio_len - tail_snap_samples else (
                clip_tl_start + int(round((s.end / eff_sample_rate) * fps))
            )
            f_start = max(clip_tl_start, min(clip_end_frame, f_start))
            f_end = max(clip_tl_start, min(clip_end_frame, f_end))
            if f_end > f_start:
                silence_frames.append(TimeRange(f_start, f_end))

        # Eliminate stray 1-2 frame (< ~70ms) micro-slivers at boundaries or between silences
        if silence_frames:
            min_sub_frames = 3
            if (silence_frames[0].start - clip_tl_start) < min_sub_frames:
                silence_frames[0].start = clip_tl_start
            if (clip_end_frame - silence_frames[-1].end) < min_sub_frames:
                silence_frames[-1].end = clip_end_frame
            merged_frames: List[TimeRange] = [silence_frames[0]]
            for sf in silence_frames[1:]:
                if sf.start - merged_frames[-1].end < min_sub_frames:
                    merged_frames[-1].end = max(merged_frames[-1].end, sf.end)
                else:
                    merged_frames.append(sf)
            silence_frames = merged_frames

        return silence_frames

    @staticmethod
    def _filter_breaths(audio: np.ndarray, intervals: List[TimeRange]) -> List[TimeRange]:
        """Detects short isolated sharp inhalations/breaths (< 300ms) while keeping real speech."""
        kept: List[TimeRange] = []
        for it in intervals:
            dur_ms = (it.end - it.start) / VAD_SAMPLE_RATE * 1000.0
            if dur_ms < 300.0:
                seg = audio[it.start : it.end]
                if len(seg) < 64:
                    continue

                rms_val = float(np.sqrt(np.mean(seg ** 2)))
                signs = np.sign(seg)
                zcr = float(np.sum(np.abs(np.diff(signs))) / (2.0 * len(seg)))

                fft_vals = np.abs(np.fft.rfft(seg))
                freqs = np.linspace(0, VAD_SAMPLE_RATE / 2.0, len(fft_vals))
                total_energy = float(np.sum(fft_vals)) + 1e-12
                centroid = float(np.sum(freqs * fft_vals) / total_energy)
                hf_ratio = float(np.sum(fft_vals[freqs >= 2200.0])) / total_energy

                is_breath = (
                    centroid > 2200.0
                    and rms_val < 0.035
                    and zcr > 0.11
                    and hf_ratio > 0.50
                )
                if is_breath:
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
