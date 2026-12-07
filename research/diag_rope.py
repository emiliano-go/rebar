import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
from runwide import ARM_OVERRIDES
from v6 import Rebar6
m = Rebar6(d=128, layers=8, heads=4, tile=1024, **ARM_OVERRIDES["lean"]).to("cuda").eval()
r = m.blocks[0].rope
print("rope class", type(r).__name__)
x = torch.randn(2, 4, 8, 32, device="cuda")
p1 = torch.arange(8, device="cuda")
p2 = p1[None, :].expand(2, 8)
p2s = (p1 + 100)[None, :].expand(2, 8)
a = r(x, p1)
b = r(x, p1[None, :].expand(2, 8))
c = r(x, (p1 + 100)[None, :].expand(2, 8))
print("1d vs 2d same:", torch.equal(a, b))
print("shift by 100 changes:", not torch.allclose(a, c))
print("max diff shift:", (a-c).abs().max().item())
