"""Verify episode loss alignment with a perfect predictor.

The same off-by-one was written three times independently (recall, repetition, haystack). This
tests the shared helper the way it can actually fail: feed logits that are a one-hot of the TRUE
next byte, and require the loss to be ~0. If the slice is off by one, the loss is large.
"""
import sys

import torch

sys.path.insert(0, ".")
_src = open("fwm_stream.py").read()
_ns = {"torch": torch}
exec(_src[_src.index("def copy_loss"):_src.index("def lm_batch():")], _ns)
copy_loss = _ns["copy_loss"]

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


V, T = 260, 64
torch.manual_seed(0)
ids = torch.randint(0, V, (1, T))

# perfect predictor: logits[i] puts all mass on ids[i+1]
lg = torch.full((1, T, V), -20.0)
lg[0, torch.arange(T - 1), ids[0, 1:]] = 20.0

for first, n in ((T - 6, 6), (20, 10), (T - 1, 1)):
    loss = copy_loss(lg, ids, first, n)
    check(float(loss) < 1e-3,
          "a perfect predictor must give ~0 loss at first=%d n=%d, got %.4f"
          % (first, n, float(loss)))

# a predictor shifted by one must NOT give ~0: this is the failure the test exists for
shifted = torch.full((1, T, V), -20.0)
shifted[0, torch.arange(T - 1), ids[0, :-1]] = 20.0
loss_shifted = copy_loss(shifted, ids, T - 6, 6)
check(float(loss_shifted) > 1.0,
      "an off-by-one predictor must produce a large loss, got %.4f" % float(loss_shifted))

# and a wrong target must be caught
wrong = ids.clone()
wrong[0, T - 3] = (wrong[0, T - 3] + 1) % V
check(float(copy_loss(lg, wrong, T - 6, 6)) > 1e-3,
      "a wrong target byte must raise the loss")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
