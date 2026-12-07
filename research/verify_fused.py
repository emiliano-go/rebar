"""Is compile+graph bit-identical to eager? Same rule as before: a fast number without
a correctness comparison is not evidence."""
import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import FastLoop, load_model

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None

SEQ = [b for b in b"In the beginning God created the heaven and the earth"] * 2

def run_eager():
    lp = FastLoop(model, B=1, use_graph=False)
    return [int(lp.step(ch)[0].argmax()) for ch in SEQ]

def run_fused():
    lp = FastLoop(model, B=1, use_graph=False)
    lp._fwd = torch.compile(lp._fwd, mode="default")
    for _ in range(5): lp._fwd()
    torch.cuda.synchronize()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): lp._fwd()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = lp._fwd()
    lp.graph, lp.lp = g, out
    return [int(lp.step(ch)[0].argmax()) for ch in SEQ]

a, b = run_eager(), run_fused()
print("steps:", len(a), "| identical:", a == b, "| mismatches:", sum(x != y for x, y in zip(a, b)))
print("eager:", a[:10])
print("fused:", b[:10])
