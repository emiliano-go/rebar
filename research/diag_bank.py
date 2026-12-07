import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
import expertbank
from rebarloop_fast import load_model
DEV="cuda"
m = load_model("/data/ornith-byte/rebar8_v7.pt")
ids = torch.randint(33,126,(1,256),device=DEV)
with torch.no_grad():
    base,_ = m(ids, ids_cpu=ids.cpu())
bank = expertbank.build(m, n_spare=4, d_low=32)
with torch.no_grad():
    after,_ = m(ids, ids_cpu=ids.cpu())
tot = sum(p.numel() for p in m.parameters())
print("total params with bank:", tot)
print("inactive bit-identical:", torch.equal(base, after))
print("count:", bank.count())
print("bank share of model: %.2f%%" % (100.0*bank.params_per_expert()*4/tot))
bank.activate(0)
with torch.no_grad():
    act,_ = m(ids, ids_cpu=ids.cpu())
print("activation changes logits:", not torch.equal(base, act), "max|d|=%.4f" % (base-act).abs().max().item())
bank.prune()
with torch.no_grad():
    pruned,_ = m(ids, ids_cpu=ids.cpu())
print("prune restores bit-identical:", torch.equal(base, pruned))
