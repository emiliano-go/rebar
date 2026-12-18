#!/usr/bin/env python3
"""What the benchmark costs, per family, is measured rather than asserted.

The bench used to report one hardcoded zero: "0 model calls, 0 model tokens, by
construction". A family that never asks the model should report a zero it earned,
and the family that does ask should show it, or the figure says nothing about
where the time went.

These gates run `bench.py --json --repeat 3`, the command a person runs, and
check the report rather than the code. The report must carry the metered fields
per family, the total must agree with the families that make it up, a family
claiming no model asks must agree with the decoder's own counters, tokens must be
reported as not counted rather than as zero, every family's cases must add up to
the paths that shaped them, and the warm figure must be a distribution with as
many samples as passes were asked for.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MCP = os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp"))
PASSES = 3

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:220]))
    if not cond:
        fails += 1


env = dict(os.environ)
env.pop("REBAR_DECODER", None)
env["PYTHONPATH"] = MCP
proc = subprocess.run([sys.executable, os.path.join(HERE, "bench.py"),
                       "--json", "--repeat", str(PASSES)],
                      capture_output=True, text=True, env=env, timeout=300)
out = proc.stdout or ""
summary = {}
for line in out.splitlines():
    if line.startswith("BENCH-JSON "):
        summary = json.loads(line[len("BENCH-JSON "):])
        break

gate("the bench ran and reported", bool(summary),
     (proc.stderr or "")[-200:])
if not summary:
    # nothing below can be read from a report that was never printed, and a
    # traceback here would hide which gate found that out
    print("BENCH-COST-FAILED")
    print("FAILS:", fails)
    sys.exit(1)
fams = summary.get("families") or []
gate("every family passed", summary.get("ok") is True,
     [f.get("failures") for f in fams])
gate("all five families are in the report", len(fams) == 5,
     [f.get("name") for f in fams])
gate("each family carries the cost it spent",
     bool(fams) and all("ms_per_case" in f and "model" in f
                        and "adopted" in f and "model_free" in f
                        and "by_path" in f for f in fams),
     [f.get("name") for f in fams])
gate("a family's time per case is its time over its cases",
     all(abs(f["ms_per_case"] - f["wall_ms"] / max(1, f["cases"])) < 0.02
         for f in fams),
     [(f["name"], f["ms_per_case"]) for f in fams])
gate("a family claiming no model asks agrees with the counters",
     all(bool(f["model_free"]) == (f["model"]["asked"] == 0) for f in fams),
     [(f["name"], f["model"]) for f in fams])
gate("with the decoder off nothing asked the model",
     all(f["model"]["asked"] == 0 for f in fams),
     [(f["name"], f["model"]["asked"]) for f in fams])
gate("every case is accounted for by the path that shaped it",
     all(sum(f["by_path"].values()) == f["cases"] for f in fams),
     [(f["name"], f["by_path"], f["cases"]) for f in fams])
gate("the adopted count is the non-engine answers",
     all(f["adopted"] == sum(n for p, n in f["by_path"].items() if p != "engine")
         for f in fams))
gate("the total is the sum of the families",
     summary["totals"]["model_asked"] == sum(f["model"]["asked"] for f in fams))
gate("the model-free share counts families, not answers",
     0.0 <= summary["totals"]["model_free_share"] <= 1.0,
     summary["totals"]["model_free_share"])
gate("tokens are not counted rather than counted as zero",
     summary["cost"]["modelTokens"] is None
     and "not counted" in summary["cost"]["basis"],
     summary["cost"]["basis"][:90])

gate("the report carries the memory the run needed",
     (summary["tier"].get("rss_mb") or 0) > 0,
     summary["tier"].get("rss_mb"))

warm = summary.get("warm") or {}
gate("the warm figure is a distribution", len(warm.get("samples") or []) == PASSES,
     warm.get("samples"))
gate("every warm sample is time actually spent",
     bool(warm.get("samples")) and all(s > 0 for s in warm["samples"]))
gate("the median is not above the 95th",
     (warm.get("p50") or 0) <= (warm.get("p95") or 0),
     (warm.get("p50"), warm.get("p95")))

# A run that loaded the decoder must say so, and must name Rust: the tool
# pipeline imports organ.decoder (not the intent_decoder alias), so a
# snapshot that reads one name reported "not imported" for a process whose
# decoder counters had moved. Reporting must not import torch either.
probe_code = (
    "import sys\n"
    "sys.path.insert(0, %r)\n"
    "import organ.decoder\n"
    "import bench\n"
    "t = bench.tier_now()\n"
    "print('imported', t['decoderImported'])\n"
    "print('backend', t['backend'])\n"
    "print('torch', t['torchImported'])\n" % HERE
)
probe_env = dict(env)
probe_env["REBAR_DECODER"] = "1"
probe = subprocess.run([sys.executable, "-c", probe_code], env=probe_env,
                       capture_output=True, text=True, timeout=120)
got = dict(line.split(" ", 1) for line in probe.stdout.splitlines())
gate("a bench that loaded the decoder reports it",
     got.get("imported") == "True", got)
gate("the reported backend is Rust", got.get("backend") == "rust", got)
gate("reporting the tier does not import torch",
     got.get("torch") == "False", got)

print("BENCH-COST-%s" % ("OK" if fails == 0 else "FAILED"))
print("FAILS:", fails)
sys.exit(1 if fails else 0)
