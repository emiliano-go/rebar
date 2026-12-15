"""How much task state can the model actually carry?

The claim under test: if a goal/track block keeps the model on task, then a 16k or 32k
context is enough for big tasks. That reduces to a concrete question the rig can answer
without a 16k window: how many bytes can sit between the state entry (the open thread id)
and the point of generation before the model stops reading it?

Each row is
    [OPEN THREAD: pending ticket id is NNNNNN.][S bytes of ordinary tracked work][cue]
and the model must complete "The pending ticket is ". Sweeping S gives the state capacity
of a given window, which is the quantity a goal-track design depends on.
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
ap.add_argument("--mem_ckpt", default=None,
                help="trained fast-weight memory to attach (fwm_train --out)")
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_w512.pt")
ap.add_argument("--window", type=int, default=0)
ap.add_argument("--spans", default="64,128,256,512,1024,2048")
ap.add_argument("--rows", type=int, default=32)
ap.add_argument("--seq", type=int, default=4096)
a = ap.parse_args()

dev = "cuda"
T = a.seq
model = load_model(a.ckpt)
if a.window > 0:
    for blk in model.blocks:
        blk.window = a.window
if a.mem_ckpt:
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
    if meta.get("trunk"):
        model.load_state_dict(meta["trunk"], strict=False)
        print("loaded adapted trunk (%d tensors)" % len(meta["trunk"]), flush=True)
    print("attached memory:", a.mem_ckpt, flush=True)
CORPUS = Q.corpus(1 << 20)

def filler(n: int, seed: int) -> bytes:
    # ORDINARY PROSE, because that is what the copy circuit was trained against.
    # A synthetic repeated line ("CHECKED: build step N ok.") scored 0.28 at 64
    # bytes, the filler itself was out of distribution.
    off = (seed * 4099) % (len(CORPUS) - n - 8)
    return CORPUS[off:off + n]

def pad(tail: bytes) -> np.ndarray:
    tail = tail[-T:]
    return np.frombuffer(b" " * (T - len(tail)) + tail, dtype=np.uint8).copy()

def run(span: int):
    rows, want = [], []
    _codes = Q.fact_codes(a.rows)
    for i in range(a.rows):
        # random, NOT 100000 + i*7919 % 900000: that progression is extrapolable across
        # rows, so a model could score without holding anything in state.
        tid = _codes[i]
        # SAME cue the copy circuit was trained on. A different phrasing measures
        # format generalisation, not state capacity, the first version of this
        # script proved that by scoring zero with gibberish output at every span.
        cue = b"The calibration token for Henderson-%d is " % i
        head = cue + tid + b".\n" + filler(span, i)
        tail = head + b"\n" + cue
        rows.append(pad(tail))
        want.append(tid)
    got = Q.run_arm(lambda r: Q.graft_step(model, r, None), np.stack(rows), 6,
                    lambda k, lg: (None, None))
    ok = sum(g[:6] == w for g, w in zip(got["answers"], want))
    return {"span": span, "exact": ok / len(want),
            "sample": [x.decode("latin1") for x in got["answers"][:3]]}

for span in [int(x) for x in a.spans.split(",")]:
    print(json.dumps({"ckpt": a.ckpt.split("/")[-1], **run(span)}), flush=True)
