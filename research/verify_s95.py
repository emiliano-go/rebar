"""Verify §95: one megabyte through all four ladder levels.

Re-runs the arm (about fifteen seconds) and checks every number the section
quotes, then checks the section against those numbers. The point of the row of
zeros in §91 is that three levels could not fire below 65,536 bytes; the first
assertion that matters here is that all four are nonzero.
"""
import json
import os
import re
import subprocess
import sys

REBAR = "/home/eclipse/Documents/GitHub/rebar"
REPORT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
PY = "/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python"

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


env = dict(os.environ, REBAR_DEV="cuda")
out = subprocess.run(
    [PY, "-u", "xmillion3.py", "--levels", "4",
     "--lens", "65536", "262144", "1048576"],
    cwd=REBAR, env=env, capture_output=True, text=True, timeout=600,
)
check(out.returncode == 0, "xmillion3.py exited %d" % out.returncode)
rows = []
for line in out.stdout.splitlines():
    line = line.strip()
    if line.startswith("{") and '"len"' in line:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
check(len(rows) == 3, "expected three length rows, got %d" % len(rows))

if len(rows) == 3:
    r65, r262, r1m = rows
    check(r65["n"] == 65536 and r262["n"] == 262144 and r1m["n"] == 1048576,
          "lengths are wrong: %s" % [r["n"] for r in rows])

    # speed: one megabyte in about nine seconds, all three lengths flat in memory
    check(8.0 <= r1m["prefill_s"] <= 10.5, "1M prefill is %.2f s, not ~9" % r1m["prefill_s"])
    check(105000 <= r1m["tok_per_s"] <= 130000,
          "1M throughput is %d tok/s, not ~116k" % r1m["tok_per_s"])
    check(100000 <= r262["tok_per_s"] <= 130000, "262k throughput out of range")
    check(abs(r65["tok_per_s"] - 80685) <= 4000,
          "65k throughput is %d, expected ~80685" % r65["tok_per_s"])
    peaks = {round(r["peak_MB"], 1) for r in rows}
    check(peaks == {135.6}, "peak memory is not flat: %s" % peaks)

    # every level is live at the first length: the §91 gap
    for r in rows:
        check(len(r["mem"]) == 4, "expected four levels, got %d" % len(r["mem"]))
        check(all(v > 0.0 for v in r["mem"]),
              "a level is still zero at n=%d: %s" % (r["n"], r["mem"]))
    check(abs(r65["mem"][3] - 0.0195) <= 1e-3,
          "level 3 at 65k is %.4f, expected 0.0195" % r65["mem"][3])

    # accumulation with distance
    check(abs(r65["mem"][0] - 0.0272) <= 1e-3, "level 0 at 65k is %.4f" % r65["mem"][0])
    check(abs(r1m["mem"][0] - 0.0645) <= 1e-3, "level 0 at 1M is %.4f" % r1m["mem"][0])
    check(abs(r1m["mem"][1] - 0.0374) <= 1e-3, "level 1 at 1M is %.4f" % r1m["mem"][1])
    g0 = r1m["mem"][0] / r65["mem"][0]
    g1 = r1m["mem"][1] / r65["mem"][1]
    g3 = r1m["mem"][3] / r65["mem"][3]
    check(abs(g0 - 2.37) <= 0.06, "level 0 grows %.2fx, section says 2.37x" % g0)
    check(abs(g1 - 1.79) <= 0.06, "level 1 grows %.2fx, section says 1.79x" % g1)
    check(abs(g3 - 1.10) <= 0.03, "level 3 grows %.2fx, section says 1.10x" % g3)

    # the probe is a harness check on untrained weights, and says so
    check(all(r["hit"] == 0 for r in rows), "untrained probe claims a hit")
    check(all(r["want"] in range(97, 123) for r in rows),
          "probe target is not a letter: %s" % [r["want"] for r in rows])

# the section
text = open(REPORT).read()
start = text.index("### 95.")
nxt = text.find("### ", start + len("### 95."))
end = nxt if 0 < nxt < text.index("- **G74**") else text.index("- **G74**")
sec = text[start:end]
check(sec.count("### ") == 1, "section 95 absorbs another heading")
for q in ("116,291", "9.02 s", "135.6", "0.0272", "0.0645", "0.0374", "0.0195",
          "2.37", "1.79", "1.10", "80,685", "117,619", "1,024 tiles", "sixteen times",
          "exactly 0.0000", "0.945", "0.047", "2.9%", "13.5%", "untrained head"):
    check(q in sec, "section 95 does not state %r" % q)
check("hit" not in sec or "harness check" in sec,
      "section 95 reports a needle hit without calling it a harness check")
check("G75" not in sec, "section 95 mentions a gap it does not create")

if fails:
    print("FAIL")
    for f in fails[:20]:
        print("  " + f)
    sys.exit(1)
print("OK %d checks: one megabyte, all four levels live, speed flat" % n)
