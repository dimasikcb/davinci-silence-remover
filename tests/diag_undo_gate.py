"""Почему Ctrl+Z может не срабатывать: проверка флагов доступа к отмене."""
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
    print(f"undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")

    rtl = ResolveTimeline()
    print(f"can_undo_resolve          = {TimelineEditor.timeline_matches_undo_top(rtl)}")
    print(f"can_redo_resolve          = {TimelineEditor.timeline_matches_redo_top(rtl)}")
    print(f"clean_undo_boundary       = {TimelineEditor.timeline_at_clean_undo_boundary(rtl)}")
    print(f"prune_stale_history -> {TimelineEditor.prune_stale_history(rtl)}")
    print(f"после prune: undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
