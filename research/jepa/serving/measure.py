import os, sys, time, statistics, json
sys.path.insert(0, 'training'); sys.path.insert(0, '.')
os.environ.setdefault('OMP_NUM_THREADS','1')
import torch
torch.set_num_threads(1)
import train_intent as tr
import eval_composition as ec
from organ import dense_route as dr

def med(fn, reps=5):
    fn()
    ts=[]
    for _ in range(reps):
        t=time.perf_counter(); fn(); ts.append((time.perf_counter()-t)*1000)
    return statistics.median(ts), ts

text = b"how much did i spend on coffee and milk this week please"
ids = torch.tensor([ec.prompt_ids(text.decode())], dtype=torch.long)
out = {"len": ids.shape[1]}
m, ck, kw, pidx = tr.load_model('models/rebar-intent-v3d.pt', 'cpu')
m.eval()
with torch.no_grad():
    ms, ts = med(lambda: m(ids), 5)
out["torch_prefill_ms"] = ms
out["torch_prefill_runs"] = [round(x,1) for x in ts]

# pooling + small head: x(1,128) -> W(128,256) -> dot with N tool vectors (N,256)
x = torch.randn(1, 128)
W = torch.randn(128, 256)
for N in (10, 64, 256):
    T = torch.randn(N, 256)
    with torch.no_grad():
        ms, _ = med(lambda: (x @ W) @ T.T, 200)
    out[f"torch_head_N{N}_ms"] = ms
    out[f"torch_head_N{N}_us"] = ms*1000
# pooling only (mean of 64x128) + rmsnorm-ish
H = torch.randn(64, 128)
with torch.no_grad():
    ms,_ = med(lambda: H.mean(0, keepdim=True), 200)
out["torch_pool_mean_us"] = ms*1000

# dense_route: 32 specs
tools = {}
for i in range(32):
    tools[f"tool_{i}"] = {"description": f"does thing number {i} with data", "anchors": [f"anchor {i}"], "name": f"tool_{i}"}
idx = dr.build_index(tools)
q = "how much did i spend on coffee and milk this week please"
ms, _ = med(lambda: dr.route(q, idx), 2000)
out["dense_route_route_us"] = ms*1000
ms, _ = med(lambda: dr.embed_text(q), 2000)
out["dense_route_embed_us"] = ms*1000
out["dense_route_specs"] = len(idx)
print(json.dumps(out, indent=2))
