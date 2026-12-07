"""Verify the 16-byte index key.

The measurement that motivates this: on a 1 MiB document the 8-byte key fires on
only 34 % of questions and lands near the start of the document, because the
trailing eight bytes of ordinary phrasing occur everywhere. Sixteen bytes are
specific. Five properties, each asserted on keys rather than on a flag:

    default    key_order absent means 8, and the 8-gram fold is unchanged
    sentinel   a 16-byte key's first 15 positions are -1 (no partial key)
    distinct   two contexts sharing the last 8 bytes but differing in the
               preceding 8 must get DIFFERENT keys at 16 -- this is the whole
               point -- and EQUAL keys at 8, which is the bug
    deterministic  same input, same key
    both-halves   changing either half changes the mixed key
"""

import os
import sys

import torch

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from v6 import Rebar6          # noqa: E402


class Bare:
    """Just enough object to borrow the static key builders."""

    _fold8 = staticmethod(Rebar6._fold8)
    _mix = staticmethod(Rebar6._mix)
    pack_keys = Rebar6.pack_keys

    def __init__(self, key_order=None):
        if key_order is not None:
            self.key_order = key_order


fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


# ------------------------------------------------------------ 1. default = 8
ids = torch.arange(64, dtype=torch.long).reshape(1, 64) % 40 + 33
k_default = Bare().pack_keys(ids)
k8 = Bare(8).pack_keys(ids)
check(torch.equal(k_default, k8),
      "an absent key_order must behave exactly as 8, not as a new default")

# the legacy fold, recomputed independently
legacy = torch.zeros_like(ids)
for k in range(8):
    sh = torch.zeros_like(ids)
    sh[:, k:] = ids[:, :64 - k] if k > 0 else ids
    legacy = legacy * 261 + (sh + 1)
legacy[:, :7] = -1
check(torch.equal(k8, legacy),
      "the 8-gram fold must be unchanged by this work")

# ------------------------------------------------------------- 2. sentinel
k16 = Bare(16).pack_keys(ids)
check(int((k16[0, :15] == -1).sum()) == 15,
      "the first 15 positions of a 16-byte key must be the -1 sentinel")
check(int(k16[0, 15]) != -1, "position 15 must hold a real 16-byte key")

# ------------------------------------------------------------- 3. distinct
# two contexts identical in their last 8 bytes, different in the 8 before
tail = list(range(70, 78))            # the shared trailing 8 bytes
a = list(range(33, 41)) + list(range(50, 58)) + tail
b = list(range(80, 88)) + list(range(60, 68)) + tail
assert a[-8:] == b[-8:], "the test rows must share their trailing 8 bytes"
row_a = torch.tensor([a], dtype=torch.long)
row_b = torch.tensor([b], dtype=torch.long)
k8a, k8b = Bare(8).pack_keys(row_a), Bare(8).pack_keys(row_b)
k16a, k16b = Bare(16).pack_keys(row_a), Bare(16).pack_keys(row_b)
check(bool((k8a[0, -1] == k8b[0, -1]).item()),
      "an 8-byte key cannot tell these two contexts apart -- that is the bug")
check(bool((k16a[0, -1] != k16b[0, -1]).item()),
      "a 16-byte key must tell them apart -- that is the fix")

# --------------------------------------------------------- 4. deterministic
check(torch.equal(k16, Bare(16).pack_keys(ids)),
      "the key must be a pure function of the input")

# ----------------------------------------------------------- 5. both halves
# the earlier HALF of the 16-byte window is columns -16..-9, i.e. 8..15 of a
# 24-byte row; column 0 is outside the window and must not matter
same_tail_more = row_a.clone()
same_tail_more[0, 9] = 99
check(int(Bare(16).pack_keys(same_tail_more)[0, -1]) != int(k16a[0, -1]),
      "changing the earlier half of the window must change a 16-byte key")
outside = row_a.clone()
outside[0, 0] = 99
check(int(Bare(16).pack_keys(outside)[0, -1]) == int(k16a[0, -1]),
      "a byte outside the 16-byte window must not change the key")
same_head_new_tail = row_a.clone()
same_head_new_tail[0, -1] = 55      # only the trailing half changes
check(int(Bare(16).pack_keys(same_head_new_tail)[0, -1]) != int(k16a[0, -1]),
      "changing the trailing half must change a 16-byte key")

# ------------------------------------------------------------- 6. admission
v6 = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
check(">= (int(getattr(self, \"key_order\", 8)) - 1)" in v6,
      "store admission must skip the positions whose key is a sentinel")
check('raise ValueError("key_order must be 8 or 16' in v6,
      "an unsupported key_order must fail loudly rather than silently fall back")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
