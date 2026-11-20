import subprocess
import os

rp = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\ResolvePython\ResolvePython.exe"
code = "import subprocess, sys; print('ResolvePython sys.version:', sys.version); print('subprocess OK')"
out = subprocess.check_output([rp, "-c", code], text=True)
print(out)
