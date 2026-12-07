"""For each bench row: did the table retrieve the RIGHT entry, and did decoding follow?

Splits the remaining failure in two: retrieval picking a wrong entry, versus the read being
correct and the decoder dropping it.
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q          # noqa: E402
import fwm                    # noqa: E402
from rebarloop_fast import load_model   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_w2048.pt")
ap.add_argument("--mem_ckpt", default="/data/ornith-byte/runs/mem_tbl2.pt")
ap.add_argument("--digits", type=int, default=2)
ap.add_argument("--facts", type=int, default=32)
ap.add_argument("--back", type=int, default=400)
a = ap.parse_args()

dev = "cuda"
T = 1024
model = load_model(a.ckpt)
for b in model.blocks:
    b.window = 8
meta = torch.load(a.mem_ckpt, map_location="cpu", weights_only=False)
mem = fwm.build(model, rank=meta["rank"], chunk=meta["chunk"],
                heads=meta.get("heads", 4), delta=bool(meta.get("delta", 0)),
                whiten=bool(meta.get("whiten", 0)), kind=meta.get("kind", "linear"),
                read_norm=bool(meta.get("read_norm", 0)), gate=bool(meta.get("gate", 0)),
                lookahead=int(meta.get("lookahead", 1)),
                byte_key_width=int(meta.get("byte_key_width", 0)),
                copy_head=bool(meta.get("copy_head", 0)),
                token_value=int(meta.get("token_value", 0)),
                cap=int(meta.get("cap", 2048)),
                distant_bias=float(meta.get("distant_bias", 0.0)))
for m_, sd in zip(mem, meta["mem"]):
    m_.load_state_dict(sd, strict=False)
    m_.activate()

doc, planted = Q.document(1 << 20, a.facts, 1, digits=a.digits)
corpus = Q.corpus(2 ** 19)


def pad(tail: bytes) -> np.ndarray:
    tail = tail[-T:]
    return np.frombuffer(b" " * (T - len(tail)) + tail, dtype=np.uint8).copy()


rows, want = [], []
for i, p in enumerate(planted):
    pre = p["prefix"]; at = p["at"]
    head = doc[max(0, at - len(pre)): at + a.digits + 2]
    f0 = (i * 4096 + 128) % (len(corpus) - a.back - 8)
    filler = corpus[f0:f0 + a.back]
    rows.append(pad(head + b"\n" + filler + b"\n" + pre)); want.append(p["code"])

ids = torch.as_tensor(np.stack(rows).astype(np.int64)).to(dev)
with torch.no_grad():
    lg = model(ids, ids_cpu=ids.cpu())
lg = lg[0] if isinstance(lg, tuple) else lg
pred = lg[:, -1, :].argmax(-1)

# where is the fact's answer inside each row?
hits = 0
for r, w in zip(rows, want):
    tail = bytes(r[-T:])
    at = tail.find(w)
    ok = at >= 0
    hits += ok
print("facts present in the row: %d/%d" % (hits, len(want)))
print("first-byte accuracy: %.3f" % float((pred.cpu().numpy() == np.frombuffer(
    b"".join(want), dtype=np.uint8)[:len(want)]).mean()))
