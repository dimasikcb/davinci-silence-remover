"""Почему запись истории исчезает: prune_stale_history после отмены.

После отмены на таймлайне 4 длинных клипа, а after_clips содержит 240
коротких, которых больше нет. prune считает запись мёртвой и стирает её,
хотя именно она нужна для возврата нарезки.
"""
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
    print(f"старт: undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")
    if not TimelineEditor.can_undo():
        print("истории нет")
        return 1

    rtl = ResolveTimeline()
    ed = TimelineEditor(rtl)

    print("\n--- отмена ---")
    print(ed.undo_silence_removal().get("status"))
    print(f"после отмены: undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")

    print("\n--- prune (то, что делает приложение при каждом показе окна) ---")
    changed = TimelineEditor.prune_stale_history(rtl)
    print(f"prune изменил историю: {changed}")
    print(f"после prune: undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")

    if TimelineEditor.redo_count() == 0:
        print("\n!!! ВОТ БАГ: возврат нарезки потерян, отменить нарезку больше нечем")

    if TimelineEditor.can_redo():
        print("\n--- возврат ---")
        print(ed.redo_silence_removal().get("status"))
        print(f"после возврата: undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
