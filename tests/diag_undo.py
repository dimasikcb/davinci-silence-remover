"""Диагностика отмены: совпадает ли живой таймлайн с верхом истории."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests._tkstub import install as _install_tkstub
_install_tkstub()

from src.editor import TimelineEditor, _timeline_fingerprint
from src.resolve_api import ResolveTimeline


def main() -> int:
    TimelineEditor.load_history()
    print(f"undo в истории: {TimelineEditor.undo_count()}")
    print(f"redo в истории: {TimelineEditor.redo_count()}")
    if not TimelineEditor.can_undo():
        print("история пуста")
        return 1

    rtl = ResolveTimeline()
    tl_id = ""
    try:
        tl_id = str(rtl.timeline.GetUniqueId() or "")
    except Exception as e:  # noqa: BLE001
        print("не удалось получить id таймлайна:", e)
    print(f"текущий таймлайн id: {tl_id}")

    top = TimelineEditor._undo_stack[-1]
    print(f"id в истории:        {top.timeline_id}")
    print(f"совпадает id:        {bool(top.timeline_id == tl_id)}")

    matches = TimelineEditor.timeline_matches_undo_top(rtl)
    print(f"таймлайн совпадает с верхом undo: {matches}")

    live_fp = _timeline_fingerprint(rtl.get_all_clips())
    print(f"кадров в live:      {len(live_fp)}")
    print(f"кадров в full_after: {len(top.full_after or [])}")
    if top.full_after:
        ls, hs = set(live_fp), set(top.full_after)
        print(f"только в live: {len(ls - hs)}  только в истории: {len(hs - ls)}")
        for x in list(ls - hs)[:5]:
            print("   live :", x)
        for x in list(hs - ls)[:5]:
            print("   hist :", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
