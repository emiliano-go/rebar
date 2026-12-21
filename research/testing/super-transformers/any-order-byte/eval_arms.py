"""Behavioural profile of the trained AnyOrderByte arms on the general holdout.

Loads each saved arm (anyorder_train.py checkpoint) plus the untouched shipped
arm and measures, on the same held-out windows:

  causal    ordinary next-byte BPB (what the decoder does at inference)
  span      prefix-LM infill BPB: 25% span cut out, context first, span at the
            end, scored only on the span bytes (deterministic spans)
  anyorder  next-byte BPB over 4-byte-chunk permutations (fixed seeds)

It also times one forward per arm in a single process, interleaved round-robin
so host contention hits every arm equally, and reports bytes/s.

Usage: python eval_arms.py <runs-dir> [--threads 4]
"""
import argparse
import glob
import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "model"))
from loader import load_arm  # noqa: E402

ARM = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
HOLDOUT = "/data/ornith-byte/corpus/val.txt"
L = 128
COUNT = 128


def val_windows(data, count, length):
    rows = [data[i * length:(i + 1) * length] for i in range(count)]
    rows = [r for r in rows if len(r) == length]
    return torch.tensor([list(r) for r in rows], dtype=torch.long)


def span_batch(windows, frac=0.25, seed=0):
    rng = random.Random(seed)
    inp = torch.empty_like(windows)
    mask = torch.zeros(windows.shape[0], windows.shape[1] - 1)
    s = int(frac * windows.shape[1])
    for i in range(windows.shape[0]):
        w = windows[i]
        start = rng.randint(0, len(w) - s)
        inp[i] = torch.cat([w[:start], w[start + s:], w[start:start + s]])
        mask[i, len(w) - s - 1:len(w) - 1] = 1.0
    return inp, mask


def anyorder_batch(windows, chunk=4, seed=0):
    rng = random.Random(seed)
    out = torch.empty_like(windows)
    for i in range(windows.shape[0]):
        w = windows[i]
        n = len(w) // chunk
        perm = list(range(n))
        rng.shuffle(perm)
        idx = [c * chunk + j for c in perm for j in range(chunk)]
        out[i] = w[idx]
    return out


@torch.no_grad()
def score(model, ids, mask=None):
    logits = model(ids)[0]
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                        ids[:, 1:].reshape(-1), reduction="none")
    if mask is not None:
        ce = ce.reshape(ids.shape[0], -1) * mask
        nats = float(ce.sum()) / float(mask.sum())
    else:
        nats = float(ce.mean())
    return nats, nats / math.log(2), math.exp(nats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(HERE, "arm_profile.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    data = open(HOLDOUT, "rb").read()
    vals = val_windows(data, COUNT, L)
    sp_in, sp_mask = span_batch(vals, seed=7)
    ao_in = anyorder_batch(vals, seed=7)

    arms = [("shipped", None)]
    for path in sorted(glob.glob(os.path.join(args.runs, "*.pt"))):
        arms.append((os.path.basename(path)[:-3], path))

    models = []
    for name, path in arms:
        model, _ck = load_arm(ARM if path is None else path)
        model.eval()
        models.append((name, model))

    profile = {}
    for name, model in models:
        c_nats, c_bpb, c_ppl = score(model, vals)
        s_nats, s_bpb, s_ppl = score(model, sp_in, sp_mask)
        a_nats, a_bpb, a_ppl = score(model, ao_in)
        profile[name] = {"causal": {"nats": c_nats, "bpb": c_bpb, "ppl": c_ppl},
                         "span": {"nats": s_nats, "bpb": s_bpb, "ppl": s_ppl},
                         "anyorder": {"nats": a_nats, "bpb": a_bpb, "ppl": a_ppl},
                         "params": sum(p.numel() for p in model.parameters())}

    # interleaved forward timing; the arm order flips every round so host
    # load drifts hit every arm equally. Reports the median of --rounds.
    import time
    times = {name: [] for name, _m in models}
    probe = vals[:8]
    with torch.no_grad():
        for name, model in models:
            model(probe)
        for rnd in range(args.rounds):
            order = models if rnd % 2 == 0 else list(reversed(models))
            for name, model in order:
                t0 = time.time()
                model(probe)
                times[name].append(time.time() - t0)
    for name, _m in models:
        ts = sorted(times[name])
        med = ts[len(ts) // 2]
        profile[name]["forward_seconds_b8_l128"] = round(med, 4)
        profile[name]["forward_seconds_min"] = round(ts[0], 4)
        profile[name]["forward_rounds"] = len(ts)
        profile[name]["bytes_per_second"] = round(probe.numel() / med, 1)

    with open(args.out, "w") as fh:
        json.dump(profile, fh, indent=1)
    print("%-20s %9s %9s %9s %9s %9s" % ("arm", "causal", "span", "anyorder",
                                        "fwd_s", "B/s"))
    for name, _m in models:
        p = profile[name]
        print("%-20s %9.4f %9.4f %9.4f %9.4f %9.1f"
              % (name, p["causal"]["bpb"], p["span"]["bpb"],
                 p["anyorder"]["bpb"], p["forward_seconds_b8_l128"],
                 p["bytes_per_second"]))


if __name__ == "__main__":
    main()
