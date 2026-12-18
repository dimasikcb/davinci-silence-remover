"""Почему prune всё ещё отбрасывает запись возврата — пошагово."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests._tkstub import install as _install_tkstub
_install_tkstub()

from src.editor import TimelineEditor
from src.resolve_api import ResolveTimeline


def main() -> int:
    TimelineEditor.load_history()
    rtl = ResolveTimeline()
    ed = TimelineEditor(rtl)
    print(ed.undo_silence_removal().get("status"))
    print(f"после отмены: undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")
    if not TimelineEditor.can_redo():
        return 1

    e = TimelineEditor._redo_stack[-1]
    cur_tl_id = str(rtl.timeline.GetUniqueId() or "")
    print(f"\ntimeline_id записи: {e.timeline_id}")
    print(f"timeline_id live:   {cur_tl_id}")
    print(f"совпадает: {e.timeline_id == cur_tl_id}")

    live = rtl.get_all_clips()
    print(f"\nlive клипов: {sum(len(v) for v in live.values())}")
    live_pairs = {(int(c.start_frame), int(c.duration)) for cl in live.values() for c in cl}
    live_uids = {c.unique_id for cl in live.values() for c in cl if c.unique_id}
    print(f"live uids: {len(live_uids)}")

    for side_name, side in (("before_clips", e.before_clips), ("after_clips", e.after_clips)):
        n = sum(len(v) for v in side.values())
        uids = {sc.unique_id for cl in side.values() for sc in cl if sc.unique_id}
        pairs = {(int(sc.start_frame), int(sc.duration)) for cl in side.values() for sc in cl}
        print(f"\n{side_name}: клипов={n} uids={len(uids)}")
        print(f" пересечение uids: {len(uids & live_uids)}")
        print(f" пересечение (start,dur): {len(pairs & live_pairs)}")
        print(f" пример live пар: {list(live_pairs)[:3]}")
        print(f" пример side пар: {list(pairs)[:3]}")

    print(f"\nprune -> {TimelineEditor.prune_stale_history(rtl)}")
    print(f"после prune: undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
