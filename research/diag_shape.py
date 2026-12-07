import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
from runwide import ARM_OVERRIDES
from v6 import Rebar6
m = Rebar6(d=128, layers=8, heads=4, tile=1024, **ARM_OVERRIDES["lean"]).to("cuda").eval()
b0 = m.blocks[0]
print("class", type(b0).__name__, "sinks", b0.sinks, "heads", b0.h)
mk = b0._attn_mask(500, 504, torch.device("cuda"))
print("mask shape", tuple(mk.shape), mk.dtype)
print("has _attn_mask override in v5:", type(b0)._attn_mask is not type(b0).__mro__[1]._attn_mask)
print("mask rowsum[0]", int(mk.reshape(-1, mk.shape[-1]).sum(-1)[0]))
print("pos dims accepted:", b0.rope.inv.shape)
