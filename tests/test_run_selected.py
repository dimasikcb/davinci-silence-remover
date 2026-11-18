import sys
PROJECT_DIR = r"C:\Users\admin\.gemini\antigravity\scratch\davinci-silence-remover"
sys.path.insert(0, PROJECT_DIR)

from src.resolve_api import ResolveTimeline

rtl = ResolveTimeline()
print("Timeline:", rtl.name)
selected = rtl.timeline.GetSelectedClips()
print("Currently selected clips in DaVinci:")
for it in selected:
    print(f"  {it.GetName()} [{it.GetStart()}..{it.GetEnd()}]")
