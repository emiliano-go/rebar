"""Find every torch.tensor(<python value>, device=cuda) executed during graph capture."""
import sys, traceback, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
from rebarloop_fast import load_model

HUNT = {"on": False, "hits": []}
_orig = torch.tensor

def patched(data, *a, **kw):
    dev = kw.get("device", None)
    if HUNT["on"] and dev is not None and "cuda" in str(dev):
        st = traceback.extract_stack()[-6:-1]
        site = " <- ".join("%s:%d" % (f.filename.split("/")[-1], f.lineno) for f in st)
        HUNT["hits"].append(site)
    return _orig(data, *a, **kw)

torch.tensor = patched

_orig_item = torch.Tensor.item
def patched_item(self):
    if HUNT["on"]:
        st = traceback.extract_stack()[-5:-1]
        HUNT["hits"].append("ITEM " + " <- ".join("%s:%d" % (f.filename.split("/")[-1], f.lineno) for f in st))
    return _orig_item(self)
torch.Tensor.item = patched_item

_orig_cpu = torch.Tensor.cpu
def patched_cpu(self, *a, **kw):
    if HUNT["on"]:
        st = traceback.extract_stack()[-5:-1]
        HUNT["hits"].append("CPU  " + " <- ".join("%s:%d" % (f.filename.split("/")[-1], f.lineno) for f in st))
    return _orig_cpu(self, *a, **kw)
torch.Tensor.cpu = patched_cpu

dev = "cuda"
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks: b.window = 8
model.use_index = False
if hasattr(model, "slow"): model.slow = None
model.eval()
ids = torch.randint(1, 200, (1, 1), device=dev)

# warmup outside the hunt
with torch.no_grad():
    for _ in range(2): model(ids)

HUNT["on"] = True
try:
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.no_grad():
            for _ in range(2): model(ids)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with torch.no_grad(): model(ids)
    print("CAPTURED")
except Exception as exc:
    print("capture failed:", type(exc).__name__)
finally:
    HUNT["on"] = False

print("offending call sites during capture: %d" % len(HUNT["hits"]))
for h in dict.fromkeys(HUNT["hits"]):
    print("  ", h)
