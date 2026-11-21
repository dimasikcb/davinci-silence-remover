import sys
import os
PROJECT_DIR = r"C:\Users\admin\.gemini\antigravity\scratch\davinci-silence-remover"
sys.path.insert(0, PROJECT_DIR)

from src.resolve_api import ResolveTimeline
from src.main import run_silence_removal_pipeline, run_undo_pipeline
from src.editor import TimelineEditor

rtl = ResolveTimeline()
print("Running pipeline test on timeline:", rtl.name)
v_items = rtl.timeline.GetItemListInTrack("video", 1) or []
print(f"Items before pipeline: {len(v_items)}")

settings = {
    "min_silence_ms": 250,
    "threshold": 0.45,
    "pad_before_ms": 70,
    "pad_after_ms": 90,
    "cut_hesitations": True,
    "filter_breaths": True,
}

res = run_silence_removal_pipeline(settings, progress_cb=lambda pct, msg: print(f"[{pct:.0f}%] {msg}"))
print("Pipeline result:", res)

v_items_after = rtl.timeline.GetItemListInTrack("video", 1) or []
print(f"Items after pipeline: {len(v_items_after)}")
for idx, it in enumerate(v_items_after):
    print(f"  Item {idx}: {it.GetName()} [{it.GetStart()}..{it.GetEnd()}] dur={it.GetDuration()}")

print("\n--- Testing 1-Step Undo ---")
undo_res = run_undo_pipeline(progress_cb=lambda pct, msg: print(f"[{pct:.0f}%] {msg}"))
print("Undo result:", undo_res)

v_items_undone = rtl.timeline.GetItemListInTrack("video", 1) or []
print(f"Items after undo: {len(v_items_undone)}")
for idx, it in enumerate(v_items_undone):
    print(f"  Item {idx}: {it.GetName()} [{it.GetStart()}..{it.GetEnd()}] dur={it.GetDuration()}")
