"""Composed-task probe: does thinking help where one step is not enough?

Cases: rigidity_bench distractor + negation families, plus typo'd /
wrapped variants of the two-request compound (messy composition).
Scored through the full ToolCtl pipeline (rigidity score_case contract)
under three serving configs, one subprocess each:
  rules   REBAR_DECODER=0
  frozen  v3d arm, plain
  retroK4 retrofit arm at its recorded damped_layer K=4

Usage: python think_composed.py
Env: THINK_CKPT (frozen arm), RETRO_CKPT (default /tmp/think_retrofit.pt)
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FROZEN = os.environ.get("THINK_CKPT") or os.path.join(
    ROOT, "..", "rebar", "models", "rebar-intent-v3d.pt")
RETRO = os.environ.get("RETRO_CKPT", "/tmp/think_retrofit.pt")

RUNNER = r"""
import json, os, sys, time
sys.path.insert(0, os.path.join(%r, "tool_system"))
import torch  # before decoder puts model/ on sys.path (compression shadow)
import rigidity_bench as RB

cases = [c for c in RB.build_cases()
         if c["family"] in ("distractor", "negation")]
base = next(c for c in cases if c["subkind"] == "two_requests")
for txt in (
    "add mlik to my shopping list and scheduule a meting with Ana on Friday at 2pm",
    "please add milk to my shopping list and schedule a meeting with Ana on Friday at 2pm",
    "add milk to my shopping list and also scheduule a meeting with Ana on Firday at 2pm please",
    "hey can you add mlik to my shopping list and put a meeting with Ana on Friday at 2pm",
    "add mlik and scheduule a meting with Ana on Friday at 2pm",
):
    c = dict(base); c["text"] = txt; c["subkind"] = "two_requests_messy"
    cases.append(c)
for txt in (
    "do not add mlik to my shopping list",
    "add eggs to my shopping list not mlik",
    "never remove bred from my shopping lsit",
):
    src = next(c for c in cases if c["family"] == "negation")
    c = dict(src); c["text"] = txt; c["subkind"] = "negation_messy"
    cases.append(c)

t0 = time.time()
rows = [RB.score_case(c) for c in cases]
print("RESULT " + json.dumps({
    "n": len(rows), "ok": sum(r["ok"] for r in rows),
    "misses": [{"sub": r["subkind"], "text": r["text"][:60],
                "cls": r["cls"], "status": r["status"],
                "tool": r["tool"]} for r in rows if not r["ok"]],
    "secs": round(time.time() - t0, 1)}))
""" % ROOT


def run(label, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    env.setdefault("REBAR_DECODER_BACKEND", "torch")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", RUNNER], env=env,
                       capture_output=True, text=True, cwd=ROOT)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    if not line:
        print("%-8s FAILED\n%s" % (label, p.stderr[-1200:]), flush=True)
        return None
    r = json.loads(line[0][7:])
    print("%-8s ok %2d/%d in %.0fs" % (label, r["ok"], r["n"], time.time() - t0),
          flush=True)
    for m in r["misses"]:
        print("   miss %-18s %-9s %s" % (m["sub"], m["cls"], m["text"]), flush=True)
    return r


def main():
    out = {}
    out["rules"] = run("rules", {"REBAR_DECODER": "0"})
    out["frozen"] = run("frozen", {"REBAR_DECODER": "1",
                                   "REBAR_INTENT_CKPT": FROZEN,
                                   "REBAR_THINK": ""})
    out["retroK4"] = run("retroK4", {"REBAR_DECODER": "1",
                                     "REBAR_INTENT_CKPT": RETRO})
    path = os.path.join(HERE, "..", "think_composed.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
