#!/usr/bin/env python3
"""p50/p99 decode latency at B=1/8/32 for a memory-100m checkpoint (CPU).

Same model construction as eval_recall.main, but each rep is timed separately so
percentiles are real (eval_recall reports only a mean over 10 reps).
"""
import argparse, json, statistics, time, torch
from memlib import MemoryLM
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--reps", type=int, default=50)
args = ap.parse_args()
ck = torch.load(args.ckpt, weights_only=False); a = ck["args"]; tables = ck["tables"]; st = ck["state"]
layers = 1 + max(int(k.split(".")[1]) for k in st if k.startswith("blocks.") and k.endswith("qkv.weight"))
mlp = st["blocks.0.mlp.0.weight"].shape[0]
model = MemoryLM(d=a["d"], layers=layers, heads=a["heads"], ctx=a["ctx"], mlp=mlp,
                 mem_kind={"dense": "none", "dense2x": "none", "copy": "copy", "shuffle": "copy", "ple": "ple", "both": "both"}[a["arm"]],
                 ns=(2, 3), order=a["order"], topj=a["topj"], d_e=a["d_e"], tables=tables,
                 layer_types=a.get("layer_types"), use_moe=a.get("moe", False), n_exp=a.get("n_exp", 4),
                 moe_hidden=a.get("moe_hidden"), copy_mode=a.get("copy_mode", "always"))
model.load_state_dict(ck["state"]); model.eval()
for t in tables.values(): t.to("cpu")
def pct(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * (len(xs) - 1)))]
out = {}
with torch.no_grad():
    for B in (1, 8, 32):
        x = torch.randint(0, 256, (B, 128))
        for _ in range(3): model(x)
        ts = []
        for _ in range(args.reps):
            t0 = time.perf_counter(); model(x); ts.append((time.perf_counter() - t0) * 1000 / (B * 128))
        out[f"B{B}"] = {"p50_ms_per_token": round(pct(ts, .5), 5), "p99_ms_per_token": round(pct(ts, .99), 5),
                        "mean": round(statistics.mean(ts), 5), "throughput_tok_s": round(1000 / statistics.mean(ts), 0)}
print(json.dumps(out, indent=1))
json.dump(out, open(args.ckpt.rsplit("/", 1)[0] + "/latency_pct.json", "w"), indent=1)
