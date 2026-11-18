"""
audio_loader.py - Extracts and resamples audio from media files.
Primary engine: PyAV (direct libav binding, memory-only, handles any container).
Fallback engine: ffmpeg subprocess.
Always returns 1D numpy array (float32, 16000 Hz, mono).
"""

from __future__ import annotations

import os
import subprocess
import struct
import tempfile
import wave
from typing import Optional
import numpy as np

TARGET_SAMPLE_RATE = 16000


def load_audio(
    file_path: str,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """
    Decodes audio from `file_path` starting at `start_sec` for `duration_sec` seconds.
    Returns a 1-D numpy.ndarray of float32 sampled at `target_sr` Hz (mono).
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Файл медиа не найден: {file_path}")

    # Method 1: PyAV (blazing fast, in-memory)
    try:
        return _load_audio_pyav(file_path, start_sec, duration_sec, target_sr)
    except Exception as av_err:
        # Fallback to ffmpeg subprocess
        try:
            return _load_audio_ffmpeg(file_path, start_sec, duration_sec, target_sr)
        except Exception as ff_err:
            raise RuntimeError(
                f"Не удалось прочитать аудио из {file_path}.\n"
                f"PyAV ошибка: {av_err}\n"
                f"ffmpeg ошибка: {ff_err}"
            )


def _load_audio_pyav(
    file_path: str,
    start_sec: float,
    duration_sec: Optional[float],
    target_sr: int,
) -> np.ndarray:
    import av

    container = av.open(file_path)
    if not container.streams.audio:
        raise ValueError("В медиафайле нет аудиодорожки.")

    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)

    # Fast seek if starting beyond 1 second
    if start_sec > 1.0:
        # Seek near keyframe before start_sec
        seek_pts = int(start_sec / stream.time_base)
        container.seek(seek_pts, stream=stream, backward=True)

    max_samples = int(duration_sec * target_sr) if duration_sec is not None else None
    collected_chunks = []
    total_samples = 0
    discard_samples = int(start_sec * target_sr)

    current_sample_cursor = 0

    for frame in container.decode(stream):
        for r_frame in resampler.resample(frame):
            chunk = r_frame.to_ndarray()[0]  # mono channel
            chunk_len = len(chunk)
            
            # Check if we need to discard samples before start_sec (due to seek granularity)
            if start_sec > 0:
                frame_time = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
                if frame_time + (chunk_len / target_sr) < start_sec:
                    continue
                if frame_time < start_sec:
                    skip = int((start_sec - frame_time) * target_sr)
                    if skip < chunk_len:
                        chunk = chunk[skip:]
                    else:
                        continue

            collected_chunks.append(chunk)
            total_samples += len(chunk)

            if max_samples is not None and total_samples >= max_samples:
                break
        if max_samples is not None and total_samples >= max_samples:
            break

    container.close()

    if not collected_chunks:
        return np.zeros(0, dtype=np.float32)

    audio = np.concatenate(collected_chunks)
    if max_samples is not None and len(audio) > max_samples:
        audio = audio[:max_samples]

    return audio.astype(np.float32)


def _load_audio_ffmpeg(
    file_path: str,
    start_sec: float,
    duration_sec: Optional[float],
    target_sr: int,
) -> np.ndarray:
    ffmpeg_exe = "ffmpeg"
    tmp_wav = tempfile.mktemp(suffix=".wav")
    try:
        cmd = [ffmpeg_exe, "-y"]
        if start_sec > 0:
            cmd += ["-ss", str(start_sec)]
        cmd += ["-i", file_path]
        if duration_sec is not None:
            cmd += ["-t", str(duration_sec)]
        cmd += ["-vn", "-acodec", "pcm_s16le", "-ar", str(target_sr), "-ac", "1", tmp_wav]

        subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        with wave.open(tmp_wav, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        samples = struct.unpack(f"<{len(raw)//2}h", raw)
        return (np.array(samples, dtype=np.float32) / 32768.0)
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass
