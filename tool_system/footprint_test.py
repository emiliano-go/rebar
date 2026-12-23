"""What each runtime tier costs, on this machine, in memory and in latency.

The review's fifth finding is that the flagship target is a 1999 Toshiba, and it
asks for two numbers per tier: what the tier holds resident, and how long a
question of each shape takes on it. Neither can be quoted from a single process,
because the whole question is whether one tier drags the other's runtime in with
it: a process that has already imported torch cannot tell you what the engine
costs on its own.

The engine is measured here, and the harness asserts that nothing of the model
runtime is loaded when it is done, which is the property that makes the tiers
independent rather than layered.

Latency is reported and not gated. It belongs to the machine that ran it, and a
suite that fails when the box is busy teaches people to ignore the suite.

    python tool_system/footprint_test.py
    REBAR_FOOTPRINT_ALT_PY=/tmp/cpu-venv/bin/python python tool_system/footprint_test.py
"""

import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SHAPES = [
    ("money total", "how much did i spend in total"),
    ("list", "what is on my shopping list"),
    ("count", "how many contacts do i have"),
    ("refusal", "how much milk do i have"),
    ("small talk", "hello"),
]

SEED = [
    "i spent 12.50 on lunch on monday",
    "add milk to my shopping list",
    "save ana as a contact",
]

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return 0


# ---------------------------------------------------------------- tier 0 here


def measure_engine():
    print("tier 0: the engine, in this process")
    import rebartools.tool_ctl as tool_ctl

    root = tempfile.mkdtemp(prefix="footprint_")
    ctl = tool_ctl.ToolCtl(user="probe", data=root)
    for line in SEED:
        ctl.handle(line)

    lat = {name: [] for name, _ in SHAPES}
    status = {}
    for _ in range(15):
        for name, text in SHAPES:
            t0 = time.perf_counter()
            r = ctl.handle(text)
            lat[name].append((time.perf_counter() - t0) * 1000.0)
            status[name] = r.get("status")

    rows = []
    for name, _ in SHAPES:
        xs = sorted(lat[name])
        p50 = statistics.median(xs)
        p95 = xs[max(0, int(round(0.95 * (len(xs) - 1))))]
        rows.append((name, status[name], p50, p95))
        print("  %-12s %-8s p50 %6.2f ms   p95 %6.2f ms" % (
            name, status[name], p50, p95))
    print("  resident after %d questions: %d MB" % (
        len(SHAPES) * 15, rss_mb()))
    return rows


# ------------------------------------------------------------- tier 1 child


def main():
    print("footprint: %s" % sys.version.split()[0])
    engine = measure_engine()
    loaded = [m for m in ("torch",) if m in sys.modules]
    gate("the engine answers without the model runtime loaded", not loaded,
         loaded)
    gate("the engine holds less than 96 MB resident", rss_mb() < 96, rss_mb())
    gate("every ordinary shape answers rather than refusing",
         all(s != "abstain" for name, s, _, _ in engine
             if name != "refusal"),
         [(n, s) for n, s, _, _ in engine])

    print("FOOTPRINT-%s (%d failed)" % ("OK" if not FAILS else "FAILED",
                                       len(FAILS)))
    for f in FAILS:
        print("  FAIL " + f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
