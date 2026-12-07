"""Is the anchor knob wired through the prose/code trainer, and is its default inert?

Two things must be true before the text arms mean anything: `--anchor row` must
change the applied mask inside `xcode.build` (not just set an attribute nobody
reads), and the default must leave the tensors bit-identical to a model built
before the knob existed.

    REBAR_DEV=cpu python chk_bandx.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xcode  # noqa: E402
from v2 import TILE  # noqa: E402

out = {}


torch.manual_seed(0)
a = xcode.build(anchor="block64")
torch.manual_seed(0)
b = xcode.build(anchor="row")
out["params_equal"] = sum(p.numel() for p in a.parameters()) == \
    sum(p.numel() for p in b.parameters())
out["tile"] = TILE

# attributes: default must not be set at all, row must be set on the model and
# on every block (the block is what the mask reads)
out["default_attr_absent"] = not hasattr(a, "anchor_mode") and \
    not hasattr(a.blocks[0], "anchor_mode")
out["row_attr_set"] = getattr(b, "anchor_mode", None) == "row" and all(
    getattr(blk, "anchor_mode", None) == "row" for blk in b.blocks)

# the mask itself: same seed, so the only difference is the anchor. T > TILE is
# the only branch the anchor reaches, so probe there: 128 query rows against 128
# carried keys plus the tile.
m64 = a.blocks[0]._attn_mask(128, 256, torch.device("cpu"))
mrow = b.blocks[0]._attn_mask(128, 256, torch.device("cpu"))
out["mask_shape"] = list(m64.shape)
out["masks_differ"] = not torch.equal(m64, mrow)
out["mask_cols_block64"] = int(m64.count_nonzero())
out["mask_cols_row"] = int(mrow.count_nonzero())
out["row_is_narrower"] = out["mask_cols_row"] < out["mask_cols_block64"]

# and the forward: same weights, different mask, so logits must differ. The
# length must clear the window as well as the tile: at 128 tokens the 128-byte
# window covers every key and both modes build the same mask, so nothing differs.
ids = torch.randint(2, 250, (1, 5 * TILE))
with torch.no_grad():
    la = xcode.forward(a, ids)
    lb = xcode.forward(b, ids)
out["logits_differ"] = not torch.allclose(la, lb, atol=1e-6)
out["logits_finite"] = bool(torch.isfinite(lb).all())

bad = [k for k, v in out.items()
       if isinstance(v, bool) and not v]
for k, v in out.items():
    print(f"  {k}: {v}")
print("FAILED: " + ", ".join(bad) if bad else "all checks passed")
sys.exit(1 if bad else 0)
