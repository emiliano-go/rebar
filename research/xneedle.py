"""Long-context probe: can final_ts read a 4-byte token D positions back?

The claim under test is "reasons over 16 kB". Next-byte CE cannot test it: 94.6%
of TinyStories targets are copies of a byte within 192, so a flat CE at 16 kB
proves nothing about read distance. This asks the direct question instead.

Two metrics at the query position, both with a control that cannot come back
zero for the wrong reason:

  kl     replace the needle's 4 symbols with 4 different symbols and measure
         KL(p_needle || p_replaced) at the query. Zero means those positions had
         no influence at all, whatever the answer turns out to be.
  b0     greedy first symbol of the needle after the "COPY:" cue. A random
         4-symbol token is reproduced by chance at ~1/2^32, so any hit is real
         reading. tf repeats it conditioned on the true first three symbols.

Architectural prediction, from v6.py:222: the cross-tile KV buffer is truncated
to the last 128 keys per layer, and a tile is 1024 wide. So read distance should
be ~1024 within a tile and ~128 across a tile boundary, and nothing beyond. If
the curve shows those two steps, "16 kB of context" is not merely unproven, it
is ruled out by the shipped code.
"""

import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from runtrial import build_model, load_init  # noqa: E402

DIST = [16, 64, 128, 200, 512, 1024, 1030, 2048, 4096, 8192]
NEEDLE = "QZ7F"
NEEDLE_T = [ord(c) for c in NEEDLE]
OTHER_T = [(c - 65 + 13) % 26 + 65 for c in NEEDLE_T]
CUE = list(b"\nCOPY:\n")


def window(tokens, t_len, dist, needle):
    """t_len symbols, needle ending exactly dist positions before the cue."""
    body = list(tokens[:t_len])
    at = t_len - dist
    assert at > 0
    body[at:at + len(needle)] = needle
    return body + CUE, len(body) + len(CUE) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--val", default="/data/ornith-byte/plain/val-ts/shard-00000")
    ap.add_argument("--t", type=int, default=9216)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device("cuda")
    ns = SimpleNamespace(arm="lean", d=256, layers=8, tile=1024)
    model, _, _ = build_model(ns)
    load_init(model, a.ckpt, 0)
    model.to(dev).eval()
    model.n_passes = 1

    raw = np.fromfile(os.path.join(a.val, "symbols.u16"), dtype=np.uint16).astype(np.int64)
    assert raw.max() < 260, f"unexpected symbol {raw.max()}: wrong file?"
    print(f"corpus {a.val} symbols={len(raw)} max={raw.max()} t={a.t}", flush=True)

    rows = []
    with torch.no_grad():
        for dist in DIST:
            kls, b0_ok, tf_ok = [], [], []
            for i in range(a.trials):
                off = i * 7919
                if off + a.t + 8 >= len(raw):
                    off = 0
                text = raw[off:off + a.t]
                ids_a, qa = window(text, a.t, dist, NEEDLE_T)
                ids_b, qb = window(text, a.t, dist, OTHER_T)
                assert qa == qb
                ta = torch.tensor([ids_a], dtype=torch.long, device=dev)
                tb = torch.tensor([ids_b], dtype=torch.long, device=dev)
                la = model(ta, ids_cpu=ta.cpu(), persistent_index=None)
                lb = model(tb, ids_cpu=tb.cpu(), persistent_index=None)
                la = (la[0] if isinstance(la, tuple) else la).float()[:, qa]
                lb = (lb[0] if isinstance(lb, tuple) else lb).float()[:, qb]
                kls.append(round(float(F.kl_div(la.log_softmax(-1), lb.softmax(-1),
                                                reduction="sum", log_target=False)), 4))
                b0 = int(la[0].argmax(-1))
                b0_ok.append(float(b0 == NEEDLE_T[0]))
                cur = torch.cat([ta, torch.tensor([NEEDLE_T[:3]], dtype=torch.long, device=dev)], dim=1)
                lgc = model(cur, ids_cpu=cur.cpu(), persistent_index=None)
                lgc = (lgc[0] if isinstance(lgc, tuple) else lgc).float()[:, -3:]
                rest = [int(lgc[0, j].argmax(-1)) for j in range(3)]
                tf_ok.append(float(rest == NEEDLE_T[1:]))
            rec = {"dist": dist, "kl": round(sum(kls) / len(kls), 3), "kl_max": max(kls),
                   "b0": round(sum(b0_ok) / len(b0_ok), 3), "tf": round(sum(tf_ok) / len(tf_ok), 3),
                   "trial_kl": kls}
            print(json.dumps(rec), flush=True)
            rows.append(rec)

    with open(a.out, "w") as f:
        json.dump({"ckpt": a.ckpt, "t": a.t, "needle": NEEDLE, "rows": rows}, f, indent=1)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
