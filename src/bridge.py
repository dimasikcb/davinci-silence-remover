#!/usr/bin/env python
"""
bridge.py - DaVinci Resolve Native Script Bridge.
Wakes up the running Silence Remover UI via IPC,
or starts a single instance if not running yet.
"""

import os
import socket
import subprocess
import sys

IPC_PORT = 49281

# 1. Try to wake up running instance
try:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    sock.connect(("127.0.0.1", IPC_PORT))
    sock.sendall(b"SHOW\n")
    sock.close()
    sys.exit(0)
except Exception:
    pass

# 2. If not running, launch a fresh instance
PYTHON_EXE = r"C:\Users\admin\AppData\Local\Programs\Python\Python313\pythonw.exe"
if not os.path.isfile(PYTHON_EXE):
    PYTHON_EXE = r"C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe"

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_PY = os.path.join(PROJECT_DIR, "src", "main.py")

DETACHED_PROCESS = 0x00000008
subprocess.Popen(
    [PYTHON_EXE, MAIN_PY],
    cwd=PROJECT_DIR,
    creationflags=DETACHED_PROCESS,
    close_fds=True,
)
