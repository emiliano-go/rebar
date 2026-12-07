"""Phase 3.1 (d): with the engram ON, the 1 MiB copy must still be 1.000."""
import sys
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import bench_qa as Q, engram as EG, packed_table as PT
from rebarloop_fast import load_model

dev, T, W, NB = "cuda", 1024, 16, 6
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None
for p in model.parameters():
    p.requires_grad_(False)
model.eval()

eng = EG.Engram().to(dev)
eng.load_state_dict(torch.load("engram_3_1.pt", map_location=dev))
eng.eval()

doc, planted = Q.document(1 << 20, 8, 1, digits=6)
keys, vals = PT.build(doc)

def decode(B, use_engram):
    rows = [bytes(b" " * (T - len(p["prefix"])) + p["prefix"]) for p in planted[:B]]
    ctx = [bytearray(r) for r in rows]
    ids = torch.tensor([[b if b < 260 else 32 for b in r] for r in rows],
                       dtype=torch.long, device=dev)
    st, outs = {}, [[] for _ in rows]
    with torch.no_grad():
        model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
        step = torch.zeros(B, 1, dtype=torch.long, device=dev)
        for _ in range(NB):
            fb = torch.tensor([PT.lookup(keys, vals, bytes(c[-W:])) for c in ctx],
                              dtype=torch.long, device=dev)
            seq = ids
            out = model(step, state=st, state_out=st, force_byte=fb)
            lg = out[0] if isinstance(out, tuple) else out
            if use_engram:
                # the engram reads the CURRENT context, not the single stepped byte
                contrib = eng.read(ids)[:, -1:, :]
                lg = lg.clone()
                lg[:, -1, :] = lg[:, -1, :] + contrib[:, 0, :]
            nxt = lg[:, -1, :].argmax(-1)
            nl = nxt.cpu().tolist()
            for i in range(B):
                outs[i].append(nl[i]); ctx[i].append(nl[i])
            step = nxt[:, None].clone()
            st = {}
            with torch.no_grad():
                model(step, state=st, state_out=st)
    return sum(bytes(o) == p["code"] for o, p in zip(outs, planted[:B])) / B

a = decode(8, False)
b = decode(8, True)
print("1 MiB copy, engram OFF: %.3f" % a)
print("1 MiB copy, engram ON : %.3f" % b)
print("gate (d): %s" % ("PASS - engram did not steal retrieval" if b == 1.0 else "FAIL"))
