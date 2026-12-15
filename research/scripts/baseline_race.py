"""The control the architecture claim never had: plain transformer vs the loop, one race.

A plain transformer is not a separate architecture here - it is the m=1 corner of depth_blocks
(k_blocks=N distinct blocks, passes=1). Implementing "the transformer merge" therefore means
racing the corners of our own Net under a matched budget (same data, steps, seed, LR, eval):

    plain-2   (2,1)  params-equal to EVERY loop 2xm configuration
    plain-4   (4,1)  layer-executions-equal to loop-2x4, but 2x its params
    plain-8   (8,1)  layer-executions-equal to loop-2x8, but 4x its params
    loop-2x4  (2,4)  our arch
    loop-2x8  (2,8)  our arch

The architecture-superiority question ("would a scaled REBAR win due to its architecture?")
then becomes two numbers: does the loop beat a plain transformer at EQUAL PARAMETERS
(plain-2 vs loop-2x8), and does it hold when the plain model gets the same layer-execution
budget with MORE parameters (plain-8 vs loop-2x8)?
"""
import os
import sys
import time
import json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np
import torch
from arch_rope import Net

DEV = "cpu"
T, B, STEPS, LR = 256, 8, int(os.environ.get("STEPS", 1200)), 6e-4
KJV = os.path.join(HERE, "_paper/kjv.txt")

def corpus():
    raw = open(KJV, "rb").read()[:2_000_000]
    t = torch.tensor([b if b < 260 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[:n].view(-1, T)
    cut = int(0.95 * t.shape[0])
    return t[:cut], t[cut:]

def run(name, k_blocks, passes, tr, te):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=k_blocks, passes=passes)
    params = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        m.train()
        ids = tr[rng.integers(0, tr.shape[0], B)]
        lg = m(ids)
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        tot = n = 0
        for i in range(0, min(te.shape[0], 32), 8):
            ids = te[i:i + 8]
            lg = m(ids)
            tot += float(torch.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1), reduction="sum"))
            n += ids[:, 1:].numel()
    bpb = tot / 0.6931471805599453 / n
    print("  %-9s k=%d m=%d | params %8d | BPB %.3f | %.0fs"
          % (name, k_blocks, passes, params, bpb, time.perf_counter() - t0), flush=True)
    return {"name": name, "k": k_blocks, "m": passes, "params": params, "bpb": bpb}

if __name__ == "__main__":
    tr, te = corpus()
    print("plain-vs-loop race: d=128, T=%d, %d steps, seed 0, same corpus/eval as window_sweep"
          % (T, STEPS), flush=True)
    cfgs = [("plain-2", 2, 1), ("plain-4", 4, 1), ("plain-8", 8, 1),
            ("loop-2x4", 2, 4), ("loop-2x8", 2, 8)]
    # resume support: a partial run died silently once; RACE_ONLY re-runs selected corners and
    # the seed json keeps the already-measured ones so the final comparison is always complete
    only = set(filter(None, os.environ.get("RACE_ONLY", "").split(",")))
    if only:
        cfgs = [c for c in cfgs if c[0] in only]
    rows = [run(n, k, m, tr, te) for (n, k, m) in cfgs]
    if os.path.exists("baseline_race.json"):
        try:
            prev = json.load(open("baseline_race.json"))
            by = {r["name"]: r for r in prev}
            for r in rows:
                by[r["name"]] = r
            rows = list(by.values())
        except Exception:
            pass
    json.dump(rows, open("baseline_race.json", "w"), indent=1)
    by = {r["name"]: r for r in rows}
    if "plain-2" in by and "loop-2x8" in by:
        print("\n  EQUAL PARAMS  : loop-2x8 %.3f vs plain-2 %.3f -> loop %s by %.3f BPB"
              % (by["loop-2x8"]["bpb"], by["plain-2"]["bpb"],
                 "WINS" if by["loop-2x8"]["bpb"] < by["plain-2"]["bpb"] else "LOSES",
                 abs(by["loop-2x8"]["bpb"] - by["plain-2"]["bpb"])), flush=True)
    if "plain-8" in by and "loop-2x8" in by:
        print("  EQUAL EXEC    : loop-2x8 %.3f vs plain-8 %.3f (plain carries %.1fx params)"
              % (by["loop-2x8"]["bpb"], by["plain-8"]["bpb"],
                 by["plain-8"]["params"] / by["loop-2x8"]["params"]), flush=True)
    if "plain-4" in by and "loop-2x4" in by:
        print("  EXEC-EQUAL 4  : loop-2x4 %.3f vs plain-4 %.3f (plain carries %.1fx params)"
              % (by["loop-2x4"]["bpb"], by["plain-4"]["bpb"],
                 by["plain-4"]["params"] / by["loop-2x4"]["params"]), flush=True)
    print("RACE-DONE", flush=True)
