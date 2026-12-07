"""Where do the 2.13 ms of a graph-replayed step go?"""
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

lp = FastLoop(model, B=1, use_graph=True)
for _ in range(50):
    lp.step(65)
torch.cuda.synchronize()

from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
    for _ in range(20):
        lp.step(65)
    torch.cuda.synchronize()
evts = prof.key_averages()
rows = sorted(evts, key=lambda e: getattr(e, "self_device_time_total", 0), reverse=True)[:12]
print("%-42s %10s %8s" % ("kernel", "us/call", "calls/step"))
for e in rows:
    calls = max(1, e.count / 20)
    print("%-42s %10.2f %8.1f" % (e.key[:42], e.self_device_time_total / max(1, e.count), calls))
tot = sum(e.self_device_time_total for e in evts) / 20
print("total device time per step: %.0f us" % tot)
