"""What each runtime tier costs, on this machine, in memory and in latency.

The review's fifth finding is that the flagship target is a 1999 Toshiba, and it
asks for two numbers per tier: what the tier holds resident, and how long a
question of each shape takes on it. Neither can be quoted from a single process,
because the whole question is whether one tier drags the other's runtime in with
it: a process that has already imported torch cannot tell you what the engine
costs on its own.

So each tier is measured in its own process. The engine is measured here, and
the harness asserts that nothing of the model runtime is loaded when it is done,
which is the property that makes the tiers independent rather than layered. The
decoder is measured in a child process that reports its own numbers, and the
checkpoint's size is measured from the file so the difference between "the
runtime" and "the model" is visible rather than assumed.

Set REBAR_FOOTPRINT_ALT_PY to a second interpreter and the same child probe runs
under it too, which is how a lighter build is compared: the point is not that it
is smaller, it is that it is smaller and answers the same questions the same way.
That equality is gated.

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


CHILD = r"""
import json, os, sys, time
sys.path.insert(0, %(here)r)
out = {"python": sys.executable}
try:
    import torch
except Exception as e:
    print(json.dumps({"skipped": "no torch in this interpreter: %%s" %% e}))
    raise SystemExit(0)
out["torch"] = torch.__version__
out["cuda"] = torch.version.cuda or ""

def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return 0

libs = {}
import re
cur = None
for line in open("/proc/self/smaps"):
    if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
        parts = line.split()
        cur = parts[5] if len(parts) > 5 else None
        continue
    if line.startswith("Rss:") and cur and ".so" in cur:
        libs[cur] = libs.get(cur, 0) + int(line.split()[1])
out["torch_rss"] = rss()
out["top_libs"] = [[round(v / 1024.0, 1), k] for k, v in
                   sorted(libs.items(), key=lambda kv: -kv[1])[:6]]

os.environ["REBAR_DECODER"] = "1"
import intent_decoder
ok = intent_decoder.warm()
out["warm"] = ok
out["rss"] = rss()
ck = intent_decoder._ckpt() if hasattr(intent_decoder, "_ckpt") else None
out["weights_mb"] = (round(os.path.getsize(ck) / (1024.0 * 1024), 1)
                     if ck and os.path.exists(ck) else None)
ms = []
proposals = []
if ok:
    for s in ("mark mlik as bought", "what is on my shoping list",
              "how much did i speend in total"):
        t0 = time.perf_counter()
        try:
            proposals.append(intent_decoder.decode(s))
        except Exception as e:
            proposals.append("error: %%s" %% e)
        ms.append(round((time.perf_counter() - t0) * 1000.0, 1))
out["decode_ms"] = ms
out["proposals"] = proposals
print(json.dumps(out))
"""


def measure_decoder(python):
    """One child process, its own numbers, and no contamination of ours."""
    r = subprocess.run([python, "-c", CHILD % {"here": HERE}],
                       capture_output=True, text=True, timeout=900)
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return {"skipped": "child printed nothing usable: %s"
                       % (r.stderr or r.stdout)[-200:]}


def report_decoder(tag, got):
    if got.get("skipped"):
        print("  %-8s SKIPPED - %s" % (tag, got["skipped"]))
        return None
    print("  %-8s torch %s cuda=%s  torch alone %d MB  with weights %d MB"
          % (tag, got.get("torch"), got.get("cuda") or "no",
             got.get("torch_rss", 0), got.get("rss", 0)))
    print("           weights %s MB  first decodes %s ms" % (
        got.get("weights_mb"), got.get("decode_ms")))
    for mb, lib in (got.get("top_libs") or [])[:4]:
        print("           %6.1f MB  %s" % (mb, os.path.basename(lib)))
    return got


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

    print("tier 1: the repair model, in a child process")
    main_got = report_decoder("this", measure_decoder(sys.executable))
    # A tier this interpreter cannot host is not a failure of the tier: the
    # engine half above is the half that has to run everywhere, and this is the
    # same rule the loop measurement follows. The gate is that a child which
    # does have the runtime reports honestly, not that every interpreter has it.
    has_torch = importlib.util.find_spec("torch") is not None
    if has_torch:
        gate("the decoder reports a footprint in this interpreter",
             bool(main_got and main_got.get("rss")),
             main_got.get("skipped") if main_got else None)
    else:
        print("  no torch in %s, so tier 1 is reported as skipped"
              % sys.executable)
    if main_got and main_got.get("rss"):
        gate("the model runtime costs more than the model itself",
             main_got["rss"] - rss_mb() > (main_got.get("weights_mb") or 0),
             (main_got["rss"], main_got.get("weights_mb")))

    alt = os.environ.get("REBAR_FOOTPRINT_ALT_PY")
    if alt and os.path.exists(alt):
        print("tier 1 under %s" % alt)
        got = report_decoder("alt", measure_decoder(alt))
        if got and got.get("rss") and main_got and main_got.get("rss"):
            print("  the lighter interpreter holds %d MB against %d MB (%.1fx)"
                  % (got["rss"], main_got["rss"],
                     float(main_got["rss"]) / max(1, got["rss"])))
            # A smaller runtime is only interesting if it is the same decoder:
            # the same three sentences, repaired into the same proposals. A
            # build that is cheaper because it answers differently is not a
            # lighter tier, it is a different one.
            gate("the lighter runtime repairs the same sentences",
                 bool(got.get("proposals"))
                 and got.get("proposals") == main_got.get("proposals"),
                 (got.get("proposals"), main_got.get("proposals")))
    else:
        print("tier 1 comparison: set REBAR_FOOTPRINT_ALT_PY to a second "
              "interpreter to compare builds")

    print("FOOTPRINT-%s (%d failed)" % ("OK" if not FAILS else "FAILED",
                                       len(FAILS)))
    for f in FAILS:
        print("  FAIL " + f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
