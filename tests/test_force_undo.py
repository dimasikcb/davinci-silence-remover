"""Проверка принудительной отмены: таймлайн разошёлся со снимком.

Ctrl+Z в этом состоянии не перехватывается (и это правильно — нельзя слепо
ломать чужое состояние). Alt+Z обязан отменить нарезку всё равно.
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
    if not TimelineEditor.can_undo():
        print("история пуста — нечего проверять")
        return 1

    rtl = ResolveTimeline()
    n_before = sum(len(v) for v in rtl.get_all_clips().values())
    print(f"клипов сейчас: {n_before}")
    print(f"совпадает со снимком: {TimelineEditor.timeline_matches_undo_top(rtl)}")

    # Имитируем «пользователь тронул таймлайн»: сдвигаем одну дорожку на кадр.
    # Ctrl+Z после этого перехватываться не должен, а Alt+Z обязан работать.
    moved = None
    try:
        cur = rtl.get_all_clips()
        for (tt, ti), clist in cur.items():
            if clist:
                first = sorted(clist, key=lambda c: c.start_frame)[0]
                if first.item is not None:
                    first.item.SetProperty("Position", str(first.start_frame + 1))
                    moved = (tt, ti)
                break
    except Exception as e:  # noqa: BLE001
        print("не удалось сдвинуть клип:", e)

    if moved:
        rtl2 = ResolveTimeline()
        print(f"\nпосле сдвига клипа {moved}:")
        print(f"  совпадает со снимком: {TimelineEditor.timeline_matches_undo_top(rtl2)}"
              f"  (Ctrl+Z должен быть заблокирован)")
        print(f"  can_undo в истории:   {TimelineEditor.can_undo()}  (Alt+Z должен работать)")

        ed = TimelineEditor(rtl2)
        res = ed.undo_silence_removal()
        print(f"\nпринудительная отмена: {res.get('status')} — {res.get('message')}")
        n_after = sum(len(v) for v in rtl2.get_all_clips().values())
        print(f"клипов после отмены: {n_after}")

        # Вернуть нарезку, чтобы не оставить проект изменённым.
        res2 = ed.redo_silence_removal()
        n_restored = sum(len(v) for v in rtl2.get_all_clips().values())
        print(f"возврат: {res2.get('status')}, клипов: {n_restored}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
