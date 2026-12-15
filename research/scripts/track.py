"""Does a long context help when the track is refreshed vs merely present?

The question behind "is 16k/32k enough for big tasks" is really: can the model keep a goal
alive across a long context? Two conditions, identical total length and identical final cue:

  plain       [fact][S bytes of prose][cue]
              the fact is stated once and left behind; accuracy should collapse once S
              exceeds the state capacity (~1,024 B at W=2,048).

  refreshed   [fact][prose + restatement of the fact every R bytes][cue]
              what a chain-of-thought scratchpad does: the goal is re-stated inside the
              model's own recent context, so the nearest copy is always within R.

If refreshed holds at S = 8k/16k while plain collapses, then a 16k/32k harness budget buys
real capability, not by widening attention, but by keeping the track inside reach.
"""
import argparse
import json
import sys
import numpy as np
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q
from rebarloop_fast import load_model
import fwm

ap = argparse.ArgumentParser()
ap.add_argument("--mem_scale", type=float, default=None,
                help="override the memory read scale; 0 silences the graft while "
                     "leaving it attached, which separates 'the read perturbs' "
                     "from 'the graft is present'")
ap.add_argument("--mem_ckpt", default=None,
                help="trained fast-weight memory to attach (fwm_train --out)")
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_w2048.pt")
ap.add_argument("--window", type=int, default=2048)
ap.add_argument("--seq", type=int, default=16384)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--spans", default="2048,8192,16384")
ap.add_argument("--refresh", type=int, default=1000)
a = ap.parse_args()

dev = "cuda"
T = a.seq
model = load_model(a.ckpt)
for blk in model.blocks:
    blk.window = a.window
if a.mem_ckpt:
    # attach the trained memory so this bench measures attention + memory, not attention
    meta = torch.load(a.mem_ckpt, map_location="cpu", weights_only=False)
    mem = fwm.build(model, rank=meta["rank"], chunk=meta["chunk"],
                    heads=meta.get("heads", 4), delta=bool(meta.get("delta", 0)),
                    whiten=bool(meta.get("whiten", 0)),
                    kind=meta.get("kind", "linear"), cap=int(meta.get("cap", 2048)),
                    read_norm=bool(meta.get("read_norm", 0)),
                    gate=bool(meta.get("gate", 0)),
                    lookahead=int(meta.get("lookahead", 1)),
                    byte_key_width=int(meta.get("byte_key_width", 0)),
                    copy_head=bool(meta.get("copy_head", 0)),
                    token_value=int(meta.get("token_value", 0)))
    for m_, sd in zip(mem, meta["mem"]):
        m_.load_state_dict(sd)
        m_.activate()
    if a.mem_scale is not None:
        for m_ in mem:
            with torch.no_grad():
                m_.fast.scale.fill_(a.mem_scale) if hasattr(m_, "fast") \
                    else m_.scale.fill_(a.mem_scale)
    if meta.get("trunk"):
        model.load_state_dict(meta["trunk"], strict=False)
        print("loaded adapted trunk:", len(meta["trunk"]), "tensors", flush=True)
    print("attached memory:", a.mem_ckpt, "scale", a.mem_scale, flush=True)
CORPUS = Q.corpus(1 << 21)
_TRACK_CODES = Q.fact_codes(64)

def prose(n, seed):
    off = (seed * 7919) % (len(CORPUS) - n - 8)
    return CORPUS[off:off + n]

def pad(tail):
    tail = tail[-T:]
    return np.frombuffer(b" " * (T - len(tail)) + tail, dtype=np.uint8).copy()

def build(refresh: bool, span: int):
    rows, want = [], []
    for i in range(a.rows):
        cue = b"The calibration token for Henderson-%d is " % i
        code = _TRACK_CODES[i % len(_TRACK_CODES)]   # random, not an arithmetic progression
        fact = cue + code + b".\n"
        if refresh:
            body = bytearray()
            left = span
            k = 0
            while left > 0:
                take = min(a.refresh, left)
                body += prose(take, i * 131 + k)
                body += b"\nREMINDER: " + fact
                left -= take
                k += 1
            tail = fact + bytes(body) + b"\n" + cue
        else:
            tail = fact + prose(span, i * 131) + b"\n" + cue
        rows.append(pad(tail))
        want.append(code)
    return np.stack(rows), want

for span in [int(x) for x in a.spans.split(",")]:
    for refresh in (False, True):
        rows, want = build(refresh, span)
        got = Q.run_arm(lambda r: Q.graft_step(model, r, None), rows, 6,
                        lambda k, lg: (None, None))
        ok = sum(g[:6] == w for g, w in zip(got["answers"], want))
        print(json.dumps({"span": span, "refreshed": refresh,
                          "exact": round(ok / len(want), 4),
                          "sample": [x.decode("latin1") for x in got["answers"][:2]]}),
              flush=True)
