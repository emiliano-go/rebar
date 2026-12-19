"""The hidden-state tap: return_hidden adds the normed states, changes nothing.

A reader head needs the trunk's final hidden states, and the cheapest way to
get them wrong is to change the logits while adding the tap. This checks
bit-identity between the two return shapes on a tiny model, the shape of the
tap, and that the tap refuses the tile-sink path (whose hidden states are
released tile by tile and cannot be returned).
"""
import os
import sys

try:
    import torch
except Exception:
    print("HIDDENTAP-SKIP: no torch in this interpreter")
    raise SystemExit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "training"))

import train_intent as T  # noqa: E402
from v6 import Rebar6  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


torch.manual_seed(7)
m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False)
T.set_geometry(m, 512, carry=512, tile=128, summary=0)
m.eval()
ids = torch.randint(0, 256, (1, 200), generator=torch.Generator().manual_seed(9))
ids[0, 0] = 256

with torch.no_grad():
    plain = m(ids)[0]
    logits, _bank, hidden = m(ids, return_hidden=True)
gate("tap does not change the logits", bool(torch.equal(plain, logits)),
     float((plain - logits).abs().max()))
gate("tap shape is (B, T, d)", tuple(hidden.shape) == (1, 200, 32),
     tuple(hidden.shape))
gate("tap is finite", bool(torch.isfinite(hidden).all()))

# The last position's tap must be the state the output head reads: the logits
# are linear(norm(h), emb) and hn is already normed, so projecting it back
# through the tied embedding has to reproduce the logits exactly.
with torch.no_grad():
    reprojected = torch.nn.functional.linear(hidden, m.emb.weight)
gate("tap is the state the output head reads",
     bool(torch.allclose(reprojected, logits, atol=1e-5)),
     float((reprojected - logits).abs().max()))

try:
    with torch.no_grad():
        m(ids, sink=(0, 128, None), return_hidden=True)
    refused = False
except ValueError:
    refused = True
gate("tap refuses the tile-sink path", refused)

print("FAILURES: %d" % len(FAILS) if FAILS else "HIDDENTAP-OK")
sys.exit(1 if FAILS else 0)
