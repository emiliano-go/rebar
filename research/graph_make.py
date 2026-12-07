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
for p in model.parameters():
    p.requires_grad_(False)
ids = torch.randint(1,200,(1,1),device=dev)
def bench(fn,n=100,warm=20):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return 1000*(time.perf_counter()-t0)/n
print("eager: %6.2f ms -> %.0f tok/s" % (bench(lambda: model(ids), n=20), 5*20/bench(lambda: model(ids), n=20)))
try:
    gm = torch.cuda.make_graphed_callables(model, (ids,))
    ms = bench(lambda: gm(ids), n=200, warm=30)
    print("make_graphed_callables: %6.2f ms -> %.0f tok/s" % (ms, 1000/ms))
except Exception:
    for line in traceback.format_exc().splitlines()[-4:]:
        print(line)
