import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import load_model
dev="cuda"
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
model.use_index = False
if hasattr(model,"slow"): model.slow = None
model.eval()
ids = torch.randint(1,200,(1,1),device=dev)
def bench(fn,n=100,warm=20):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return 1000*(time.perf_counter()-t0)/n
print("eager: %6.2f ms" % bench(lambda: model(ids), n=20))
for mode in ("reduce-overhead", "default"):
    try:
        t0=time.perf_counter()
        cm = torch.compile(model, mode=mode, fullgraph=False)
        with torch.no_grad():
            cm(ids)
        torch.cuda.synchronize()
        comp = time.perf_counter()-t0
        ms = bench(lambda: cm(ids), n=100, warm=30)
        print("compile(%-15s): %6.2f ms -> %.0f tok/s (compile %.0fs)" % (mode, ms, 1000/ms, comp))
    except Exception as exc:
        print("compile(%s) failed: %s: %s" % (mode, type(exc).__name__, str(exc)[:90]))
