"""Frozen-arm think sweep on the paraphrase battery.

Each config runs in a fresh subprocess through the real serving path
(ToolCtl -> organ.decoder, env REBAR_THINK) so _load_now applies the
config exactly as it would in production. Baseline "off" must reproduce
the released arm's 159/170 recall, 18/18 precision before any delta is
believed.

Usage: python think_sweep.py [config ...]   (default: off naive:2 damped:3 damped_layer:3)
Env:   THINK_CKPT (default ../rebar/models/rebar-intent-v3d.pt resolved
       relative to repo root, or /data/ornith-byte/rebar8_intent_v3d.pt)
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

RUNNER = r"""
import json, os, sys, time
sys.path.insert(0, os.path.join(%r, "tool_system"))
import paraphrase_battery as PB
t0 = time.time()
out = PB.score()
misses = [r["id"] for r in out["rows"] if not r["ok"]]
print("RESULT " + json.dumps({
    "recall": out["recall"], "recall_total": out["recall_total"],
    "precision": out["precision"], "precision_total": out["precision_total"],
    "misses": misses, "secs": round(time.time() - t0, 1)}))
""" % ROOT


def main():
    configs = sys.argv[1:] or ["off", "naive:2", "damped:3", "damped_layer:3"]
    results = {}
    for cfg in configs:
        env = dict(os.environ)
        env["REBAR_DECODER"] = "1"
        env["REBAR_INTENT_CKPT"] = CKPT
        env["REBAR_DECODER_BACKEND"] = "torch"
        env["REBAR_THINK"] = "" if cfg == "off" else cfg
        env["PYTHONPATH"] = ROOT
        t0 = time.time()
        p = subprocess.run([sys.executable, "-c", RUNNER], env=env,
                           capture_output=True, text=True, cwd=ROOT)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
        if not line:
            print("%-18s FAILED\n%s\n%s" % (cfg, p.stdout[-2000:], p.stderr[-2000:]),
                  flush=True)
            continue
        r = json.loads(line[0][7:])
        r["wall_secs"] = round(time.time() - t0, 1)
        r["config"] = cfg
        results[cfg] = r
        print("%-18s recall %3d/%d precision %d/%d  battery %.0fs wall %.0fs  misses %s"
              % (cfg, r["recall"], r["recall_total"], r["precision"],
                 r["precision_total"], r["secs"], r["wall_secs"],
                 ",".join(r["misses"])), flush=True)
    out_path = os.path.join(HERE, "..", "think_sweep.json")
    json.dump(results, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
