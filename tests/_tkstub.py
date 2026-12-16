"""Заглушка tkinter для headless-проверок.

Аудит вызывает src.main, который тянет UI. На этой машине у python нет
tkinter, поэтому подставляем пустые модули — UI в проверке не нужен.
"""
import sys
import types


def install():
    if "tkinter" in sys.modules:
        return False
    tk = types.ModuleType("tkinter")
    ttk = types.ModuleType("tkinter.ttk")
    for name in ("Tk", "Toplevel", "Frame", "Label", "Button", "Canvas",
                 "StringVar", "BooleanVar", "DoubleVar", "IntVar", "Text",
                 "Entry", "Checkbutton", "Scale", "LabelFrame", "PhotoImage",
                 "Scrollbar", "Menu", "TclError"):
        setattr(tk, name, type(name, (), {"__init__": lambda self, *a, **k: None}))
    tk.ttk = ttk
    tk.messagebox = types.ModuleType("tkinter.messagebox")
    tk.filedialog = types.ModuleType("tkinter.filedialog")
    sys.modules["tkinter"] = tk
    sys.modules["tkinter.ttk"] = ttk
    sys.modules["tkinter.messagebox"] = tk.messagebox
    sys.modules["tkinter.filedialog"] = tk.filedialog
    return True
