import win32gui
import win32process

def callback(hwnd, extra):
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    if pid == 18684:
        title = win32gui.GetWindowText(hwnd)
        visible = win32gui.IsWindowVisible(hwnd)
        rect = win32gui.GetWindowRect(hwnd)
        print(f"HWND={hwnd}, Visible={visible}, Title='{title}', Rect={rect}")

win32gui.EnumWindows(callback, None)
