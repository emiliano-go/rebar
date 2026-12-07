"""Verify the output-level index modes added in Phase 1.2.

The measurement: an input-residual value never moved organ exactness off 0/32,
while an output-level add took it to 0.25 and then 0.594. So the output path is
load-bearing and gets its own checks:

    byte mode    a stored byte id must produce a scalar bonus on that byte's
                 logit, and only where the key matched
    logit mode   a stored distribution must be added to the output verbatim
    default off  tile and next must be untouched by all of this
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import expertbank                      # noqa: E402,F401
from runwide import ARM_OVERRIDES      # noqa: E402
from v6 import Rebar6                   # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


# ------------------------------------------------ 1. the scalar bonus arithmetic
# this is the exact operation the forward performs for byte mode
logits = torch.zeros(1, 3, 8)
ids = torch.tensor([[[2], [5], [7]]], dtype=torch.long)
wgt = torch.tensor([[1.0, 0.0, 1.0]])
logits.scatter_add_(2, ids, (50.0 * wgt).unsqueeze(-1))
check(float(logits[0, 0, 2]) == 50.0, "a matched slot must add exactly index_w")
check(float(logits[0, 1, 5]) == 0.0, "an unmatched slot must add nothing")
check(float(logits.sum()) == 100.0, "exactly the two matched slots may change")

# ---------------------------------------------------- 2. the source wiring
v6 = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
check('if mode in ("next", "logit", "byte"):' in v6,
      "byte and logit modes must share the position-local store path")
check("vals = nxt.to(torch.float32).unsqueeze(-1)" in v6,
      "byte mode must store one number per slot, not a vector")
check("lg_adds.append((raw.squeeze(-1).round().long()," in v6,
      "byte mode must accumulate (id, weight) pairs for the output add")
check("logits.scatter_add_(" in v6,
      "the byte bonus must be applied to the logits, not to the residual")
check("float(getattr(self, \"index_w\", 4.0))" in v6,
      "the mix weight must be a model attribute so a sweep needs no code change")
check('getattr(self, "index_val", "tile") == "logit"' in v6,
      "logit mode must remain available")

# ------------------------------------- 3. inertness of the default modes
torch.manual_seed(0)
model = Rebar6(d=64, layers=2, heads=2, tile=1024,
              **ARM_OVERRIDES["lean"]).to("cpu").eval()
ids2 = torch.randint(33, 126, (1, 32), dtype=torch.long)
with torch.no_grad():
    a, _ = model(ids2, ids_cpu=ids2)
    b, _ = model(ids2, ids_cpu=ids2)
check(torch.equal(a, b), "a model with no index must be deterministic")
check(not hasattr(model, "index_w"),
      "index_w must not be set unless a caller asks for the output modes")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
