"""Single-stream speed: fp32 vs fp16/bf16 weights on the graph path."""
import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import FastLoop, load_model

def bench(fn, n=200, warm=30):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n

def build(dtype):
    m = load_model("/data/ornith-byte/runs/copy_w2048.pt")
    for b in m.blocks: b.window = 8
    m.use_index = False
    if hasattr(m, "slow"): m.slow = None
    if dtype is not None:
        m = m.to(dtype)
    return m

for name, dt in (("fp32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
    try:
        m = build(dt)
        lp = FastLoop(m, B=1, use_graph=True)
        lp.step(65)
        ms = bench(lambda: lp.step(65))
        print("%-5s graph: %6.2f ms -> %5.0f tok/s" % (name, ms, 1000/ms))
    except Exception as exc:
        print("%-5s failed: %s: %s" % (name, type(exc).__name__, str(exc)[:70]))
