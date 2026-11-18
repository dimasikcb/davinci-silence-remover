import os
import sys
import subprocess

print("Python executable:", sys.executable)
output = subprocess.getoutput('tasklist /FI "IMAGENAME eq Resolve.exe"')
print(output)
