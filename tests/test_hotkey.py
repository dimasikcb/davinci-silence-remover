import ctypes
from ctypes import wintypes

# MOD_ALT = 0x0001
# VK_S = 0x53
user32 = ctypes.windll.user32
HOTKEY_ID = 1001

res = user32.RegisterHotKey(None, HOTKEY_ID, 0x0001, 0x53)
print("RegisterHotKey Alt+S result:", res)
if res:
    user32.UnregisterHotKey(None, HOTKEY_ID)
    print("Unregistered cleanly.")
