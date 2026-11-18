import os
import sys

PROJECT_DIR = r"C:\Users\admin\.gemini\antigravity\scratch\davinci-silence-remover"
sys.path.insert(0, PROJECT_DIR)

from src.resolve_api import ClipMeta
from src.vad_engine import TimeRange
from src.editor import slice_clip_by_silence, compute_cumulative_silence

# Clip 1: [86400 .. 87000] (not selected, before silence)
c1 = ClipMeta(None, None, "c1.mp4", "video", 1, 86400, 87000, 600, 0, 600, 0, 24.0)

# Clip 2: [87000 .. 88000] (SELECTED, has silence from 87300 to 87500)
c2 = ClipMeta(None, None, "c2.mp4", "video", 1, 87000, 88000, 1000, 0, 1000, 0, 24.0)

# Clip 3: [88000 .. 89000] (not selected, after silence)
c3 = ClipMeta(None, None, "c3.mp4", "video", 1, 88000, 89000, 1000, 0, 1000, 0, 24.0)

# Silence detected ONLY in Clip 2:
silences = [TimeRange(87300, 87500)] # 200 frames of silence

# Slicing Clip 1
spans1 = slice_clip_by_silence(c1, silences)
shift1 = compute_cumulative_silence(silences, c1.start_frame)
rec1 = c1.start_frame - shift1
print(f"Clip 1: original [{c1.start_frame}..{c1.end_frame}] -> spans {spans1}, new record {rec1} (shift={shift1})")

# Slicing Clip 2
spans2 = slice_clip_by_silence(c2, silences)
for s, e in spans2:
    shift2 = compute_cumulative_silence(silences, s)
    rec2 = s - shift2
    print(f"Clip 2 subchunk [{s}..{e}] -> new record {rec2} (shift={shift2})")

# Slicing Clip 3
spans3 = slice_clip_by_silence(c3, silences)
shift3 = compute_cumulative_silence(silences, c3.start_frame)
rec3 = c3.start_frame - shift3
print(f"Clip 3: original [{c3.start_frame}..{c3.end_frame}] -> spans {spans3}, new record {rec3} (shift={shift3})")
