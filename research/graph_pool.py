import sys, time, traceback
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import load_model
dev="cuda"
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
model.use_index = False
if hasattr(model,"slow"): model.slow = None
model.eval()
for p in model.parameters(): p.requires_grad_(False)
ids = torch.randint(1,200,(1,1),device=dev)
pool = torch.cuda.graphs.graph_pool_handle()
try:
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.no_grad():
            for _ in range(3): model(ids)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        with torch.no_grad(): model(ids)
    def bench(fn,n=200,warm=30):
        for _ in range(warm): fn()
        torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize(); return 1000*(time.perf_counter()-t0)/n
    ms = bench(lambda: g.replay())
    print("graph(private pool): %6.2f ms -> %.0f tok/s" % (ms, 1000/ms))
except Exception:
    print("failed:")
    for line in traceback.format_exc().splitlines()[-4:]:
        print(" ", line)
