"""
audio_loader.py - Extracts and resamples audio from media files.
Primary engine: PyAV (direct libav binding, memory-only, handles any container).
Fallback engine: ffmpeg subprocess.
Always returns 1D numpy array (float32, 16000 Hz, mono).
"""

from __future__ import annotations

import os
import shutil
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

    start_sec = max(0.0, float(start_sec))
    if duration_sec is not None and duration_sec <= 0:
        return np.zeros(0, dtype=np.float32)

    # Method 1: PyAV (fast, in-memory)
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
            ) from ff_err


def _load_audio_pyav(
    file_path: str,
    start_sec: float,
    duration_sec: Optional[float],
    target_sr: int,
) -> np.ndarray:
    import av

    with av.open(file_path) as container:
        if not container.streams.audio:
            raise ValueError("В медиафайле нет аудиодорожки.")

        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)

        time_base = float(stream.time_base) if stream.time_base is not None else (
            1.0 / float(stream.sample_rate or target_sr)
        )
        stream_start_sec = (
            float(stream.start_time) * time_base
            if stream.start_time is not None
            else 0.0
        )

        # Seek slightly before start_sec to ensure decoder/resampler primes cleanly
        if start_sec > 1.0:
            seek_sec = max(0.0, start_sec - 0.5)
            seek_pts = int((stream_start_sec + seek_sec) / time_base)
            container.seek(seek_pts, stream=stream, backward=True)

        max_samples = (
            int(round(duration_sec * target_sr)) if duration_sec is not None else None
        )
        collected_chunks: list[np.ndarray] = []
        total_samples = 0
        running_time_sec: Optional[float] = None

        def _consume_resampled(r_frames, fallback_frame_time: Optional[float]) -> bool:
            nonlocal total_samples, running_time_sec
            for r_frame in r_frames:
                chunk = r_frame.to_ndarray()[0]
                chunk_len = len(chunk)
                if chunk_len == 0:
                    continue

                if r_frame.pts is not None:
                    r_tb = float(r_frame.time_base) if r_frame.time_base is not None else (1.0 / float(target_sr))
                    frame_start_sec = (float(r_frame.pts) * r_tb) - stream_start_sec
                elif fallback_frame_time is not None:
                    frame_start_sec = fallback_frame_time
                elif running_time_sec is not None:
                    frame_start_sec = running_time_sec
                else:
                    frame_start_sec = 0.0

                frame_end_sec = frame_start_sec + (chunk_len / float(target_sr))
                running_time_sec = frame_end_sec

                if start_sec > 0.0:
                    if frame_end_sec <= start_sec:
                        continue
                    if frame_start_sec < start_sec:
                        skip = int(round((start_sec - frame_start_sec) * target_sr))
                        if skip >= chunk_len:
                            continue
                        if skip > 0:
                            chunk = chunk[skip:]

                collected_chunks.append(chunk.astype(np.float32, copy=False))
                total_samples += len(chunk)
                if max_samples is not None and total_samples >= max_samples:
                    return True
            return False

        reached_limit = False
        for frame in container.decode(stream):
            frame_time_sec: Optional[float] = None
            if frame.pts is not None:
                frame_time_sec = (float(frame.pts) * time_base) - stream_start_sec
            elif running_time_sec is not None:
                frame_time_sec = running_time_sec

            if _consume_resampled(resampler.resample(frame), frame_time_sec):
                reached_limit = True
                break

        # Flush buffered samples from resampler at EOF
        if not reached_limit:
            _consume_resampled(resampler.resample(None), running_time_sec)

    if not collected_chunks:
        return np.zeros(0, dtype=np.float32)

    audio = np.concatenate(collected_chunks)
    if max_samples is not None and len(audio) > max_samples:
        audio = audio[:max_samples]

    return audio.astype(np.float32, copy=False)


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _load_audio_ffmpeg(
    file_path: str,
    start_sec: float,
    duration_sec: Optional[float],
    target_sr: int,
) -> np.ndarray:
    ffmpeg_exe = _find_ffmpeg()
    fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = [ffmpeg_exe, "-y"]
        if start_sec > 0.0:
            # Fast coarse seek followed by accurate output seek for exact framing
            coarse = max(0.0, start_sec - 2.0)
            fine = start_sec - coarse
            if coarse > 0.0:
                cmd += ["-ss", f"{coarse:.6f}"]
            cmd += ["-i", file_path]
            if fine > 0.0:
                cmd += ["-ss", f"{fine:.6f}"]
        else:
            cmd += ["-i", file_path]

        if duration_sec is not None:
            cmd += ["-t", f"{duration_sec:.6f}"]
        cmd += ["-vn", "-acodec", "pcm_s16le", "-ar", str(target_sr), "-ac", "1", tmp_wav]

        subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        with wave.open(tmp_wav, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        if not raw:
            return np.zeros(0, dtype=np.float32)
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return samples
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass
