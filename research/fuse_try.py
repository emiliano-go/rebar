"""The step is elementwise-bound (500+ tiny kernels). Try fusion, then graph the fused step."""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import FastLoop, load_model

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None

def bench(fn, n=200, warm=30):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n

lp = FastLoop(model, B=1, use_graph=True)
ms = bench(lambda: lp.step(65))
print("baseline graph        : %6.2f ms -> %5.0f tok/s" % (ms, 1000/ms))

# 1) compile the raw step function, no graph
lp2 = FastLoop(model, B=1, use_graph=False)
try:
    f = torch.compile(lp2._fwd, mode="default")
    lp2._fwd = f
    lp2.step(65)
    ms = bench(lambda: lp2.step(65))
    print("compile(default)      : %6.2f ms -> %5.0f tok/s" % (ms, 1000/ms))
except Exception as exc:
    print("compile failed:", type(exc).__name__, str(exc)[:80])

# 2) compile + our own graph capture of the fused step
try:
    lp3 = FastLoop(model, B=1, use_graph=False)
    lp3._fwd = torch.compile(lp3._fwd, mode="default")
    for _ in range(5): lp3._fwd()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): lp3._fwd()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        out = lp3._fwd()
    lp3.graph = g; lp3.lp = out
    ms = bench(lambda: (g.replay(), lp3.lp))
    print("compile + graph       : %6.2f ms -> %5.0f tok/s" % (ms, 1000/ms))
except Exception as exc:
    print("compile+graph failed:", type(exc).__name__, str(exc)[:80])
