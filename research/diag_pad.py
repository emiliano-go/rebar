import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
import xtalk as X
from runwide import ARM_OVERRIDES
from v6 import Rebar6
DEV="cuda"
m = Rebar6(d=128, layers=8, heads=4, tile=1024, **ARM_OVERRIDES["lean"]).to(DEV).eval()

def solo(row):
    ids = torch.tensor([row], dtype=torch.long, device=DEV)
    with torch.no_grad():
        lg,_ = m(ids, ids_cpu=ids.cpu())
    return lg[0].float()

def padded(rows, use_pos, use_mask, L=None):
    B=len(rows); L=L or max(len(r) for r in rows)
    buf=torch.full((B,L), X.PAD, dtype=torch.long, device=DEV)
    valid=torch.zeros(B,L,dtype=torch.bool,device=DEV)
    po=torch.zeros(B,dtype=torch.long,device=DEV)
    for i,r in enumerate(rows):
        p=L-len(r); buf[i,p:]=torch.tensor(r,dtype=torch.long,device=DEV)
        valid[i,p:]=True; po[i]=p
    kw={}
    if use_pos: kw["pos_off"]=po
    if use_mask: kw["valid"]=valid
    with torch.no_grad():
        lg,_=m(buf, ids_cpu=buf.cpu(), **kw)
    return lg, [L-len(r) for r in rows]

g=torch.Generator().manual_seed(0)
rows=[[int(b) for b in torch.randint(33,126,(n,),generator=g)] for n in (200,300,400,500)]
r0=rows[0]; s0=solo(r0)
for tag,rs,LL in (("pad1",[r0],600),("B=4",rows,500),("B=2",rows[:2],600)):
    for up,um in ((False,False),(True,False),(False,True),(True,True)):
        lg,pads=padded(rs,up,um,LL)
        b=lg[0,pads[0]:]
        print(f"{tag} pos={int(up)} mask={int(um)} worst={(s0-b).abs().max().item():.3e}", flush=True)
