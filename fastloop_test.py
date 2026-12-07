"""Does the existing FastLoop graph path capture, and how fast is a replay?"""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import FastLoop, load_model

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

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

for use_graph in (False, True):
    try:
        lp = FastLoop(model, B=1, use_graph=use_graph)
        lp.step(65)                      # warm
        ms = bench(lambda: lp.step(65))
        print("FastLoop(graph=%-5s): %6.2f ms/token -> %5.0f tok/s" % (use_graph, ms, 1000 / ms))
    except Exception as exc:
        print("FastLoop(graph=%s) failed: %s: %s" % (use_graph, type(exc).__name__, str(exc)[:110]))

for B in (2, 4):
    try:
        lp = FastLoop(model, B=B, use_graph=True)
        lp.step([65] * B)
        ms = bench(lambda: lp.step([65] * B))
        print("FastLoop B=%d graph: %6.2f ms/token -> per-stream %4.0f | aggregate %5.0f tok/s"
              % (B, ms, 1000 / ms, 1000 / ms * B))
    except Exception as exc:
        print("FastLoop B=%d failed: %s" % (B, type(exc).__name__))
