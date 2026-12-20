"""Run a command, redirect its stdout to a file, print `user sys maxrss_kb`.

The host has no /usr/bin/time, so the CPU and RSS numbers come from
getrusage(RUSAGE_CHILDREN) around the child instead.
"""
import resource
import subprocess
import sys

out_path = sys.argv[1]
with open(out_path, "wb") as f:
    p = subprocess.run(sys.argv[2:], stdout=f, stderr=subprocess.DEVNULL)
r = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"{r.ru_utime:.3f} {r.ru_stime:.3f} {r.ru_maxrss}")
sys.exit(p.returncode)
