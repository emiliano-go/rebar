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
def bench(fn,n=50,warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return 1000*(time.perf_counter()-t0)/n
print("plain: %6.2f ms" % bench(lambda: model(ids, ids_cpu=ids.cpu()), n=20))
for mode in ("global", "thread_local", "relaxed"):
    try:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.no_grad():
                for _ in range(3): model(ids)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g, capture_error_mode=mode):
            with torch.no_grad(): out = model(ids)
        ms = bench(lambda: g.replay(), n=200, warm=20)
        print("graph(%-12s): %6.2f ms -> %.0f tok/s" % (mode, ms, 1000/ms))
        break
    except Exception as exc:
        print("graph(%s) failed: %s: %s" % (mode, type(exc).__name__, str(exc)[:90]))
