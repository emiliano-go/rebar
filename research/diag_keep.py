import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
from rebarloop_fast import load_model
from v6 import PersistentIndex
DEV="cuda"
g=torch.Generator().manual_seed(0)
# non-repeating printable text: no 8-gram should recur, so `seen` stays 0 and
# the readout cannot contribute at all
ids=torch.randint(33,126,(1,512),generator=g).long().to(DEV)
out={}
for tag,ck in (("v7","/data/ornith-byte/rebar8_v7.pt"),
               ("ro","/data/ornith-byte/runs/ro_next2_fixed.pt")):
    m=load_model(ck); m.index_val="next"
    pi=PersistentIndex(table_bits=18,d=m.d,device=DEV)
    with torch.no_grad():
        lg,_=m(ids, ids_cpu=ids.cpu(), persistent_index=pi)
    out[tag]=lg.float()
    print(tag,"idx params", [round(float(p.abs().sum()),4) for n,p in m.named_parameters() if "idx_proj" in n or "idx_gate" in n])
d=(out["v7"]-out["ro"]).abs().max().item()
print("max|dlogit| between the two checkpoints on non-repeating text:", d)
print("identical:", torch.equal(out["v7"], out["ro"]))
