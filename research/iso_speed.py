import sys, time
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import load_model
dev="cuda"; T=1024
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
model.use_index = False
ids = torch.randint(1,200,(1,T),device=dev)
fb = torch.tensor([50], device=dev)

def bench(fn, n=10):
    with torch.no_grad():
        for _ in range(3): fn()
        torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize()
    return 1000*(time.perf_counter()-t0)/n

print("plain            : %6.2f ms" % bench(lambda: model(ids)))
print("with ids_cpu     : %6.2f ms" % bench(lambda: model(ids, ids_cpu=ids.cpu())))
print("with force_byte  : %6.2f ms" % bench(lambda: model(ids, force_byte=fb)))
print("both             : %6.2f ms" % bench(lambda: model(ids, ids_cpu=ids.cpu(), force_byte=fb)))
nxt = torch.tensor([50], device=dev)
print("both + cat       : %6.2f ms" % bench(lambda: model(torch.cat([ids[:,1:], nxt[:,None]],1),
                                                          ids_cpu=ids.cpu(), force_byte=fb)))
