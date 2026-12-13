"""Decoder-level think sweep: exact-match on intent val sets.

Battery is ceiling-pinned through the full pipeline (169/170), so the
discriminating instrument is the decoder's own contract: messy text ->
canonical target, batched (decode_many), over val.jsonl (first N rows)
+ val_oov + val_oov_edit. One subprocess per REBAR_THINK config.

Usage: python think_val.py [config ...] [--n 400]
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CKPT = os.environ.get("THINK_CKPT") or os.path.join(
    ROOT, "..", "rebar", "models", "rebar-intent-v3d.pt")
if not os.path.exists(CKPT):
    CKPT = "/data/ornith-byte/rebar8_intent_v3d.pt"
DATA = os.environ.get("THINK_DATA", "/data/ornith-byte/intent")

RUNNER = r"""
import json, os, sys, time
sys.path.insert(0, %r)
os.environ.setdefault("REBAR_DECODER_BACKEND", "torch")
import torch  # noqa: F401  before the decoder puts model/ on sys.path:
# model/compression.py would shadow stdlib compression for bz2/torch
import intent_decoder as D
t0 = time.time()
out = {}
for name, path, cap in (("val", %r, %d), ("oov", %r, 20),
                        ("oov_edit", %r, 20), ("identity", %r, 20)):
    rows = [json.loads(l) for l in open(path)][:cap]
    # decoder refuses >120 bytes; count those as misses the same way
    # decode() would (empty proposal), matching serving behaviour
    got = D.decode_many([r["text"] for r in rows], batch=32, max_new=80)
    ok = sum(1 for r, g in zip(rows, got) if g.strip() == r["target"].strip())
    out[name] = {"ok": ok, "n": len(rows),
                 "miss_sample": [r["text"][:40] for r, g in zip(rows, got)
                                 if g.strip() != r["target"].strip()][:5]}
print("RESULT " + json.dumps({"sets": out, "secs": round(time.time() - t0, 1)}))
""" % (os.path.join(ROOT, "tool_system"),
       os.path.join(DATA, "val.jsonl"), 60,
       os.path.join(DATA, "val_oov.jsonl"),
       os.path.join(DATA, "val_oov_edit.jsonl"),
       os.path.join(DATA, "val_identity.jsonl"))


def main():
    args = [a for a in sys.argv[1:]]
    n = 400
    if "--n" in args:
        i = args.index("--n")
        n = int(args[i + 1])
        del args[i:i + 2]
    global RUNNER
    RUNNER = RUNNER.replace(", 400)", ", %d)" % n)
    configs = args or ["off", "naive:2", "damped:3", "damped_layer:3"]
    results = {}
    for cfg in configs:
        env = dict(os.environ)
        env["REBAR_DECODER"] = "1"
        env["REBAR_INTENT_CKPT"] = CKPT
        env["REBAR_DECODER_BACKEND"] = "torch"
        env["REBAR_THINK"] = "" if cfg == "off" else cfg
        t0 = time.time()
        p = subprocess.run([sys.executable, "-c", RUNNER], env=env,
                           capture_output=True, text=True, cwd=ROOT)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
        if not line:
            print("%-18s FAILED\n%s\n%s" % (cfg, p.stdout[-1500:], p.stderr[-1500:]),
                  flush=True)
            continue
        r = json.loads(line[0][7:])
        r["config"] = cfg
        r["wall_secs"] = round(time.time() - t0, 1)
        results[cfg] = r
        tot_ok = sum(s["ok"] for s in r["sets"].values())
        tot_n = sum(s["n"] for s in r["sets"].values())
        per = " ".join("%s %d/%d" % (k, s["ok"], s["n"])
                       for k, s in r["sets"].items())
        print("%-18s total %d/%d (%.3f) | %s | %.0fs"
              % (cfg, tot_ok, tot_n, tot_ok / max(1, tot_n), per,
                 r["wall_secs"]), flush=True)
    out_path = os.path.join(HERE, "..", "think_val.json")
    json.dump(results, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
