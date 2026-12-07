#!/usr/bin/env python3
"""Score a thinking checkpoint on two protocols, paired on the same examples.

The training-run eval in xthink.py decodes the answer digits from ONE forward
pass over the ground-truth prompt, so digit j is scored with the true digits
0..j-1 already in context. That measures "can it compute each column given the
columns before it", which is weaker than "can it produce the answer".

    tf   teacher-forced prefix: one forward on the clean prompt, argmax at each
         answer position. This reproduces xthink.py's number.
    ar   autoregressive: one forward per digit, writing the model's own guess
         back into the prompt before the next one. This is what a user runs.

Both protocols see identical examples (one seed, one draw per n), so the
difference is the protocol and nothing else. The first answer digit is scored
identically by construction, so it doubles as a harness check: if tf and ar
disagree at digit 0, the two paths are not reading the same offsets.

    REBAR_DEV=cpu python rebar/xthink_ar.py --ckpt /data/ornith-byte/runs/think_direct.pt
"""
import argparse
import json

import numpy as np
import torch

from xthink import DEV, PAD, build, forward, gen_one


def make_examples(kmax, seq, n_per, scratch, pad, seed):
    """One fixed set of examples per n, so both protocols see the same bytes."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in range(1, kmax + 1):
        rows, apos = [], []
        for _ in range(n_per):
            txt, ap, _ss, _meta = gen_one(n, rng, scratch, pad, False)
            assert len(txt) <= seq
            t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            rows.append(t)
            apos.append(ap)
        assert len(set(apos)) == 1, "ragged answer offsets for fixed n"
        ids = torch.full((n_per, seq), PAD, dtype=torch.long)
        for b, t in enumerate(rows):
            ids[b, : len(t)] = t
        out[n] = (ids.to(DEV), apos[0])
    return out


@torch.no_grad()
def score_tf(model, ids, ap, n):
    """Per-digit correctness with the true prefix in context."""
    lg = forward(model, ids)
    pred = lg[:, ap - 1: ap - 1 + n].argmax(-1)
    return pred == ids[:, ap: ap + n]


@torch.no_grad()
def score_ar(model, ids, ap, n):
    """Per-digit correctness when the model eats its own digits."""
    gen = ids.clone()
    ok = torch.zeros(ids.shape[0], n, dtype=torch.bool, device=ids.device)
    for j in range(n):
        pred = forward(model, gen)[:, ap + j - 1].argmax(-1)
        ok[:, j] = pred == ids[:, ap + j]
        gen[:, ap + j] = pred
    return ok


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--ckpt", required=True)
    ap_.add_argument("--kmax", type=int, default=4)
    ap_.add_argument("--seq", type=int, default=256)
    ap_.add_argument("--eval_n", type=int, default=64)
    ap_.add_argument("--scratch", default="none")
    ap_.add_argument("--pad", type=int, default=0)
    ap_.add_argument("--seeds", default="999")
    args = ap_.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    model = build(args.seq)
    model.load_state_dict(ck["model"])
    model.eval()
    print("ckpt %s  scratch=%s pad=%d kmax=%d eval_n=%d"
          % (args.ckpt, args.scratch, args.pad, args.kmax, args.eval_n), flush=True)

    print("%3s %8s %8s  %s" % ("n", "tf", "ar", "ar per-digit"), flush=True)
    agg = {"tf": {}, "ar": {}}
    for seed in [int(s) for s in args.seeds.split(",")]:
        ex = make_examples(args.kmax, args.seq, args.eval_n, args.scratch,
                           args.pad, seed)
        for n, (ids, apos) in ex.items():
            tf = score_tf(model, ids, apos, n)
            ar = score_ar(model, ids, apos, n)
            assert bool((tf[:, 0] == ar[:, 0]).all()), "digit 0 differs: offset bug"
            tf_acc = float(tf.all(1).float().mean())
            ar_acc = float(ar.all(1).float().mean())
            per = " ".join("%.2f" % v for v in ar.float().mean(0).tolist())
            print("%3d %8.4f %8.4f  %s   [seed %d]"
                  % (n, tf_acc, ar_acc, per, seed), flush=True)
            agg["tf"].setdefault(n, []).append(tf_acc)
            agg["ar"].setdefault(n, []).append(ar_acc)
            rec = {"stage": "protocol", "seed": seed, "n": n,
                   "tf": tf_acc, "ar": ar_acc,
                   "ar_digit": ar.float().mean(0).tolist(),
                   "tf_digit": tf.float().mean(0).tolist()}
            print(json.dumps(rec), flush=True)

    print("\n%-3s %8s %8s" % ("n", "tf mean", "ar mean"), flush=True)
    for n in sorted(agg["tf"]):
        print("%-3d %8.4f %8.4f" % (n, np.mean(agg["tf"][n]), np.mean(agg["ar"][n])),
              flush=True)
    for key in ("tf", "ar"):
        print("%s mean over n: %.4f" % (key, np.mean([np.mean(v) for v in agg[key].values()])),
              flush=True)


if __name__ == "__main__":
    main()
