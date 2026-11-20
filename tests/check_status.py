import subprocess

out = subprocess.getoutput('tasklist | findstr /i "python Resolve"')
print(out)
