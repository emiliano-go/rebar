"""Verify context-sensitive loss reweighting.

The intervention (2611.32969) is to put more weight on tokens that can only be predicted by
copying from context. The failure modes that matter:

    novel       text with no repetition must be left at weight 1.0 (no accidental boosting)
    repeat      positions whose preceding n-gram occurred earlier must be boosted
    alignment   n-gram s predicts token s+n, so the weight index must be s+n-1
    bounded     the mean weight must stay within [1, 1+boost]
"""
import sys

import torch

sys.path.insert(0, ".")
_src = open("fwm_stream.py").read()
_ns = {"torch": torch}
exec(_src[_src.index("def context_weight"):_src.index("def lm_batch():")], _ns)
context_weight = _ns["context_weight"]

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


BOOST = 4.0

# all-distinct text: nothing may be boosted
uniq = torch.arange(1, 201, dtype=torch.long)[None]
w = context_weight(uniq, n=4, boost=BOOST)
check(torch.allclose(w, torch.ones_like(w)), "novel text must stay at weight 1.0")

# a repeated block: the second copy must be boosted, the first must not
base = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
ids = torch.cat([base, base])[None]
w = context_weight(ids, n=4, boost=BOOST)
# the repeated 4-gram starts at s = len(base); it predicts token s+n, so the weight
# index is s+n-1, not s+2 (my first version of this check used the wrong index)
check(float(w[0, len(base) + 3]) == 1.0 + BOOST,
      "a position whose 4-gram occurred earlier must be boosted, got %.2f"
      % float(w[0, len(base) + 3]))
check(float(w[0, 1]) == 1.0, "the first copy must not be boosted")

# alignment: n-gram s predicts token s+n
n = 4
ids2 = torch.tensor([5, 6, 7, 8, 9, 5, 6, 7, 8, 9], dtype=torch.long)[None]
w2 = context_weight(ids2, n=n, boost=BOOST)
# the token at index 8 starts the repeated 4-gram (5,6,7,8); its weight is index 8-1=7... at 8
check(float(w2[0, 8]) == 1.0 + BOOST,
      "the token following a repeated n-gram must carry the boost, got %.2f"
      % float(w2[0, 8]))

# bounded
check(float(w2.mean()) <= 1.0 + BOOST + 1e-6,
      "the mean weight must not exceed 1+boost")
check(float(w2.min()) >= 1.0 - 1e-6, "no weight may fall below 1.0")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
