"""Composed/dependent/negation eval for the reasoning arm, through ToolCtl.

Fresh-seed cases (never in training data generation's rng stream):
compounds (expected tools per half), dependents (the bound item ends
bought), negations (excluded item not created), singles (regression).
One subprocess per serving config via env; verify by records on disk.

Usage: python reason_eval.py [config ...]
  configs: rules | frozen | reason      (reason needs RETRO=/tmp/reason_arm.pt)
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

RUNNER = r"""
import json, os, sys, random, re, shutil
sys.path.insert(0, os.path.join("__ROOT__", "training"))
sys.path.insert(0, os.path.join("__ROOT__", "tool_system"))
sys.path.insert(0, os.path.join("__ROOT__", "research", "scripts"))
import torch
import intent_data as ID
from rebartools.tool_ctl import ToolCtl
from reason_data import sample_kw

SEED = ID.SEED
rng = random.Random(4242)
bases = dict(ID.CANONICALS)
canons = [c for c, _ in ID.CANONICALS]
cases = []

def tool_of(canon, kw):
    m = re.match(r"tool (\w+)", ID.trace_prefix(canon, kw))
    return m.group(1) if m else None

def fresh():
    root = "/tmp/rebar_reason_eval"
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in SEED.items():
        json.dump(recs, open(os.path.join(user, fn), "w"))
    # newer registry tools whose archives must exist to validate:
    # seed whatever the registry complains about, retrying (the tool
    # list grows in master faster than this script's hardcoded names)
    for _attempt in range(20):
        try:
            return root, ToolCtl(user="default", data=root)
        except ValueError as e:
            missing = re.findall(r"archive file '([^']+)'", str(e))
            if not missing:
                raise
            for fn in missing:
                p = os.path.join(user, fn)
                if not os.path.exists(p):
                    json.dump([], open(p, "w"))
    raise RuntimeError("registry still invalid after seeding archives")

def tools_of(r):
    tools = set()
    if r.get("tool"): tools.add(r["tool"])
    for p in r.get("parts") or []:
        if (p or {}).get("tool"): tools.add(p["tool"])
    return tools

def drain(ctl, r):
    if r.get("status") == "pending_confirm":
        r = ctl.handle("confirm")
    return r

for i in range(60):
    ca, cb = rng.choice(canons), rng.choice(canons)
    if ca == cb: continue
    kwa, kwb = sample_kw(rng, ca), sample_kw(rng, cb)
    text = "{} and {}".format(ID.messy(rng.choice(bases[ca]).format(**kwa), rng),
                              ID.messy(rng.choice(bases[cb]).format(**kwb), rng))
    if len(text.encode()) > 120: continue
    cases.append({"kind": "compound", "text": text,
                  "tools": sorted({tool_of(ca, kwa), tool_of(cb, kwb)})})
for a in ["milk", "bread", "eggs", "soap", "juice", "apples"] * 3:
    text = rng.choice([
        "add {} to my shopping list and mark it as bought".format(a),
        "put {} on my shopping list and then flag it as purchased".format(a),
    ])
    cases.append({"kind": "dependent", "text": ID.messy(text, rng), "item": a})
for i in range(20):
    a = rng.choice(["toothpaste", "napkins", "cheese", "tuna", "rice", "pasta"])
    b = rng.choice(["milk", "bread", "eggs", "soap", "juice", "apples"])
    cases.append({"kind": "negation",
                  "text": "add {} to my shopping list not {}".format(a, b),
                  "item": a, "exclude": b})
for i in range(40):
    c = rng.choice(canons)
    kw = sample_kw(rng, c)
    cases.append({"kind": "single",
                  "text": ID.messy(rng.choice(bases[c]).format(**kw), rng),
                  "tools": [tool_of(c, kw)]})

out = {}
for case in cases:
    root, ctl = fresh()
    r = drain(ctl, ctl.handle(case["text"]))
    ok = False
    if case["kind"] in ("compound", "single"):
        ok = bool(set(case["tools"]) <= tools_of(r)) and \
            r.get("status") in ("done", "partial", "pending_confirm")
    elif case["kind"] == "dependent":
        shop = json.load(open(os.path.join(
            root, "users", "default", "shopping.json")))
        ok = any(rec.get("item") == case["item"] and rec.get("bought")
                 for rec in shop)
    elif case["kind"] == "negation":
        shop = json.load(open(os.path.join(
            root, "users", "default", "shopping.json")))
        n_a = sum(1 for rec in shop if rec.get("item") == case["item"])
        n_b = sum(1 for rec in shop if rec.get("item") == case["exclude"])
        merged = any(case["exclude"] in str(rec.get("item") or "")
                     and case["item"] in str(rec.get("item") or "")
                     for rec in shop)
        ok = n_a == 1 and n_b == 1 and not merged
    g = out.setdefault(case["kind"], {"ok": 0, "n": 0, "miss": []})
    g["n"] += 1
    g["ok"] += bool(ok)
    if not ok:
        g["miss"].append(case["text"][:70])
print("RESULT " + json.dumps(out))
""".replace("__ROOT__", ROOT)


def run(label, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    env.setdefault("REBAR_DECODER_BACKEND", "torch")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", RUNNER], env=env,
                       capture_output=True, text=True, cwd=ROOT)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    if not line:
        print("%-8s FAILED\n%s" % (label, p.stderr[-1500:]), flush=True)
        return None
    r = json.loads(line[0][7:])
    tot_ok = sum(v["ok"] for v in r.values())
    tot_n = sum(v["n"] for v in r.values())
    per = " ".join("%s %d/%d" % (k, v["ok"], v["n"]) for k, v in r.items())
    print("%-8s total %d/%d | %s | %.0fs"
          % (label, tot_ok, tot_n, per, time.time() - t0), flush=True)
    for k, v in r.items():
        for m in v["miss"][:4]:
            print("   miss %-10s %s" % (k, m), flush=True)
    return r


def main():
    frozen = os.path.join(ROOT, "..", "rebar", "models",
                          "rebar-intent-v3d.pt")
    reason = os.environ.get("RETRO", "/tmp/reason_arm.pt")
    cfgs = sys.argv[1:] or ["rules", "frozen", "reason"]
    out = {}
    for cfg in cfgs:
        if cfg == "rules":
            out[cfg] = run(cfg, {"REBAR_DECODER": "0"})
        elif cfg == "frozen":
            out[cfg] = run(cfg, {"REBAR_DECODER": "1",
                                 "REBAR_INTENT_CKPT": frozen,
                                 "REBAR_THINK": ""})
        elif cfg == "reason":
            out[cfg] = run(cfg, {"REBAR_DECODER": "1",
                                 "REBAR_INTENT_CKPT": reason,
                                 "REBAR_THINK": "",
                                 "REBAR_REASON": "1",
                                 "REBAR_CONSTRAIN": "0"})
    json.dump(out, open(os.path.join(HERE, "..", "reason_eval.json"), "w"),
              indent=1)
    print("wrote research/reason_eval.json")


if __name__ == "__main__":
    main()
