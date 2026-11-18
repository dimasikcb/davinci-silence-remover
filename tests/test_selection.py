import os
import sys

PROJECT_DIR = r"C:\Users\admin\.gemini\antigravity\scratch\davinci-silence-remover"
sys.path.insert(0, PROJECT_DIR)

from src.resolve_api import ResolveTimeline
from src.vad_engine import VADEngine
from src.audio_loader import load_audio

rtl = ResolveTimeline()
print("Timeline:", rtl.name, "FPS:", rtl.fps)

# Check selected clips
selected_items = rtl.timeline.GetSelectedClips() or []
print(f"Total selected items: {len(selected_items)}")
for it in selected_items:
    t = it.GetType() if hasattr(it, "GetType") else "unknown"
    print(f"   Item: '{it.GetName()}' [{it.GetStart()}..{it.GetEnd()}] type={t}")

# Check all clips
all_clips = rtl.get_all_clips()
print("\nAll track clips:")
for (t_type, t_idx), clist in all_clips.items():
    print(f"Track {t_type} {t_idx}: {len(clist)} clips")
    for c in clist:
        # Check if this clip matches any selected item
        is_sel = any(
            (c.item.GetName() == sel.GetName() and c.item.GetStart() == sel.GetStart() and c.item.GetEnd() == sel.GetEnd())
            for sel in selected_items
        )
        print(f"   [{c.start_frame}..{c.end_frame}] {c.file_path} -> SELECTED: {is_sel}")
