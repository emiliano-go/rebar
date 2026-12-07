import sys, torch, math
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
from v6 import Rebar6
torch.manual_seed(0)
ids = torch.randint(33,126,(1,1<<20),dtype=torch.long)
k8 = Rebar6._fold8(ids)
prev = torch.zeros_like(ids); prev[:,8:] = ids[:,:ids.shape[1]-8]
k16 = Rebar6._mix(k8, Rebar6._fold8(prev))
k16[:, :15] = -1
for bits in (20, 24):
    size = 1 << bits
    idx = (k16[0] % size)
    uniq = torch.unique(idx).numel()
    n = k16.numel()
    ideal = size * (1 - math.exp(-n / size))
    print(f"bits={bits} n={n} unique={uniq} ideal={ideal:.0f} ratio={uniq/ideal:.3f}")
