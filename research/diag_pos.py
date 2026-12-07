import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
from runwide import ARM_OVERRIDES
from v6 import Rebar6
DEV="cuda"
m = Rebar6(d=128, layers=8, heads=4, tile=1024, **ARM_OVERRIDES["lean"]).to(DEV).eval()
g=torch.Generator().manual_seed(0)
row=[int(b) for b in torch.randint(33,126,(200,),generator=g)]
ids=torch.tensor([row],dtype=torch.long,device=DEV)
def run(**kw):
    with torch.no_grad():
        lg,_=m(ids, ids_cpu=ids.cpu(), **kw)
    return lg[0].float()
a=run()
b=run(pos_off=torch.tensor([0],dtype=torch.long,device=DEV))
c=run(pos_off=torch.tensor([100],dtype=torch.long,device=DEV))
print("pos_off=0 equals none:", torch.equal(a,b))
print("pos_off=100 differs:", not torch.allclose(a,c), (a-c).abs().max().item())
# does an all-True valid mask change anything?
v=torch.ones(1,200,dtype=torch.bool,device=DEV)
d=run(valid=v)
print("valid=all-True equals none:", torch.equal(a,d), (a-d).abs().max().item())
