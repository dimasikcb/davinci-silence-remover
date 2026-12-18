"""История не должна теряться: пустая память не стирает файл, отмена читает диск."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests._tkstub import install as _install_tkstub
_install_tkstub()

from src.editor import TimelineEditor


def main() -> int:
    src = Path("history.backup.json")
    if not src.is_file():
        print("нет history.backup.json — нечего проверять")
        return 1

    tmpdir = tempfile.mkdtemp()
    probe = os.path.join(tmpdir, "history.json")
    shutil.copy(src, probe)

    ok = True

    # 1. Пустая память не должна затирать непустой файл.
    TimelineEditor._undo_stack = []
    TimelineEditor._redo_stack = []
    before_size = os.path.getsize(probe)
    TimelineEditor.save_history(probe)
    after_size = os.path.getsize(probe)
    intact = before_size == after_size
    print(f"1) сохранение пустой памяти: файл {before_size} -> {after_size} "
          f"{'НЕ ТРОНУТ' if intact else 'ЗАТЁРТ'}")
    ok &= intact

    # 2. reload_if_empty подхватывает историю с диска.
    recovered = TimelineEditor.reload_if_empty(probe)
    print(f"2) reload_if_empty: {'подхватил' if recovered else 'не подхватил'} "
          f"(undo={TimelineEditor.undo_count()} redo={TimelineEditor.redo_count()})")
    ok &= recovered

    # 3. После отмены запись должна оставаться в файле (в redo), а не исчезать.
    d = json.load(open(probe, encoding="utf-8"))
    d["redo"] = d["undo"]
    d["undo"] = []
    json.dump(d, open(probe, "w", encoding="utf-8"), ensure_ascii=False)
    TimelineEditor._undo_stack = []
    TimelineEditor._redo_stack = []
    kept = TimelineEditor.reload_if_empty(probe)
    print(f"3) история только в redo: {'читается' if kept else 'ПОТЕРЯНА'} "
          f"(redo={TimelineEditor.redo_count()})")
    ok &= kept

    # 4. Явно пустой файл всё-таки можно очистить.
    TimelineEditor._undo_stack = []
    TimelineEditor._redo_stack = []
    with open(probe, "w", encoding="utf-8") as f:
        json.dump({"undo": [], "redo": []}, f)
    TimelineEditor.save_history(probe)
    empty_ok = json.load(open(probe, encoding="utf-8")) == {"undo": [], "redo": []}
    print(f"4) запись поверх уже пустого файла: {'норма' if empty_ok else 'СБОЙ'}")
    ok &= empty_ok

    shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"\nИТОГ: {'история защищена' if ok else 'ЕСТЬ ПРОБЛЕМЫ'}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
