#!/usr/bin/env python3
"""Run qa_bench as a child and report wall plus whole-tree CPU.

The pool's workers and their tool-server grandchildren are reaped by
qa_bench, so RUSAGE_CHILDREN at this level is the total CPU of the run -
the load-independent measure that a paired arm comparison needs.

Usage: bench_cpu.py --out runs/base-cpu-1.json -- <qa_bench args...>
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        cmd = [os.path.join(REPO, "tool_system", "qa_bench.py")]
    if cmd[0].endswith(".py"):
        cmd = [sys.executable] + cmd
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=REPO)
    wall = time.time() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    out = {"label": args.label, "rc": rc, "wall_s": round(wall, 2),
           "cpu_s": round(ru.ru_utime + ru.ru_stime, 2),
           "user_s": round(ru.ru_utime, 2), "sys_s": round(ru.ru_stime, 2),
           "maxrss_mb": round(ru.ru_maxrss / 1024.0, 1)}
    print(json.dumps(out))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
