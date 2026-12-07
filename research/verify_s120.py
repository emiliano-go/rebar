"""Verify M1: the spare-expert bank is inert until activated, and pruning is exact.

Five claims, each asserted on logits rather than on a flag, because a bank that
"returns zero" and a bank that "does nothing" look identical to a flag check and
only the second one is safe.

    inert       attaching a masked bank must not change a single bit
    activate    activating a slot must change the output, or activation is a no-op
    prune       pruning must return to bit-identical output
    distinct    two different slots must not produce the same output
    accounting  the parameter cost must equal 2*d*d_low*layers per expert
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")

import expertbank                      # noqa: E402
from runwide import ARM_OVERRIDES      # noqa: E402
from v6 import Rebar6                   # noqa: E402

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


torch.manual_seed(0)
D, LAYERS, NLOW = 64, 2, 8
model = Rebar6(d=D, layers=LAYERS, heads=2, tile=1024,
              **ARM_OVERRIDES["lean"]).to("cpu").eval()
ids = torch.randint(33, 126, (1, 64), dtype=torch.long)


@torch.no_grad()
def logits(m):
    lg, _ = m(ids, ids_cpu=ids)
    return lg.clone()


base = logits(model)
check(all("expertbank" not in k for k in model.state_dict()),
      "a model must carry no bank keys before one is built, or strict loading breaks")

bank = expertbank.build(model, n_spare=4, d_low=NLOW)
check(any("expertbank" in k for k in model.state_dict()),
      "building a bank must register its parameters")

# ---------------------------------------------------------------- 1. inert
after_attach = logits(model)
check(torch.equal(base, after_attach),
      "attaching a masked bank must not change output by a single bit")
check(bank.active_slots() == [], "a fresh bank must have nothing active")

# ------------------------------------------------------------- 2. activate
bank.activate(0)
a0 = logits(model)
check(not torch.equal(base, a0),
      "activating a slot must change the output, or the bank is decoration")
check(bank.active_slots() == [0], "activate must record the slot")
# Consolidation needs the student to START equal to the teacher, so a fresh
# activation must be near-identity. An init that moved the logits by 53 would
# make the first night's student a different model before training began.
_d = float((base - a0).abs().max())
check(_d < 2.0,
      "a fresh activation must be near-identity, got max|dlogit| %.3f" % _d)
check(_d > 0.0, "a fresh activation must be observable, got exactly zero")

# ---------------------------------------------------------------- 3. prune
bank.prune()
after_prune = logits(model)
check(torch.equal(base, after_prune),
      "prune must return to bit-identical output, asserted on logits")
check(bank.active_slots() == [], "prune must clear the active slot")
check(float(bank.gate.detach().abs().max()) == 0.0, "prune must zero every gate")

# -------------------------------------------------------------- 4. distinct
bank.activate(1)
a1 = logits(model)
check(not torch.equal(a0, a1),
      "two different slots must not produce the same output")
bank.prune()

# ------------------------------------------------------------ 5. accounting
per = 2 * D * NLOW * LAYERS
check(bank.params_per_expert() == per,
      "cost per expert must be 2*d*d_low*layers, got %d vs %d"
      % (bank.params_per_expert(), per))
check(bank.count()["total"] == per * 4, "total must be cost times spares")
check(bank.count()["active"] == 0, "nothing is active after prune")
bank.activate(2)
check(bank.count()["active"] == per,
      "one active slot must cost exactly one expert")
bank.prune()

# ------------------------------------------------------- 6. opt-in wiring
v6src = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
check('getattr(self, "expertbank", None)' in v6src,
      "the forward must look the bank up defensively, so bank-free models run")
check("x = eb.apply(x, li)" in v6src,
      "the forward must apply the bank per layer")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
