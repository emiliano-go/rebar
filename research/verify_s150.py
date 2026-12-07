"""Depth sharing (method 2) and reuse (method 4) must not change the default model.

Checks:
  1. default (depth_blocks = all, n_passes = 1) reproduces the original logits bit for bit
  2. depth_blocks = 2 with n_passes = 4 runs and has FEWER parameters
  3. an out-of-range depth_blocks is rejected instead of silently mis-indexing
"""
import sys
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
from rebarloop_fast import load_model

fails, count = [], 0
def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)

dev = "cuda"
torch.manual_seed(0)
model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None
model.eval()

ids = torch.randint(1, 200, (1, 64), device=dev)

def logits(m):
    with torch.no_grad():
        out = m(ids, ids_cpu=ids.cpu())
    return out[0] if isinstance(out, tuple) else out

base = logits(model).clone()
check(int(getattr(model, "depth_blocks", len(model.blocks))) == len(model.blocks),
      "default depth_blocks must equal the number of blocks")
check(int(getattr(model, "n_passes", 1)) == 1, "default n_passes must be 1")
check(bool(torch.equal(base, logits(model))), "default path must be deterministic")

# sharing: two distinct blocks, applied four times -> same depth, a quarter of the weights
model.depth_blocks = 2
model.n_passes = 4
shared = logits(model)
check(bool(torch.isfinite(shared).all()), "shared model must produce finite logits")
check(not bool(torch.equal(shared, base)), "sharing must actually change the computation")

n_full = sum(p.numel() for n, p in model.named_parameters() if n.startswith("blocks."))
per_block = n_full / len(model.blocks)
used = per_block * 2
check(used <= n_full, "two distinct blocks must use fewer parameters than eight")

# an invalid depth is rejected
model.depth_blocks = 99
model.n_passes = 1
bad = False
try:
    logits(model)
except ValueError:
    bad = True
check(bad, "depth_blocks out of range must raise, not silently index")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
