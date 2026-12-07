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
ids = torch.randint(1,200,(1,1),device=dev)
ids_cpu = torch.empty(1,1,dtype=torch.long,pin_memory=True)
ids_cpu.copy_(ids.cpu())
def bench(fn,n=100,warm=20):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return 1000*(time.perf_counter()-t0)/n
print("plain (pinned ids_cpu): %6.2f ms" % bench(lambda: model(ids, ids_cpu=ids_cpu), n=20))
try:
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.no_grad():
            for _ in range(3): model(ids, ids_cpu=ids_cpu)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with torch.no_grad(): model(ids, ids_cpu=ids_cpu)
    ms = bench(lambda: g.replay())
    print("graph replay: %6.2f ms -> %.0f tok/s" % (ms, 1000/ms))
except Exception:
    for line in traceback.format_exc().splitlines()[-5:]:
        print(line)
