import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
from rebarloop_fast import load_model
from byte_agent.shards import TargetDataset
DEV="cuda"
ds = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
ids = torch.stack([torch.as_tensor(ds[i][0])[:1024] for i in range(4)]).to(DEV)
for tag, ck in (("v7","/data/ornith-byte/rebar8_v7.pt"),
                ("readout","/data/ornith-byte/runs/ro_next2_fixed.pt")):
    m = load_model(ck)
    with torch.no_grad():
        lg,_ = m(ids, ids_cpu=ids.cpu())
    p = torch.softmax(lg.float(), -1)
    digits = p[..., 48:58].sum(-1).mean().item()
    letters = p[..., 97:123].sum(-1).mean().item()
    space = p[..., 32].mean().item()
    print(f"{tag}: digit_mass={digits:.2e} letter_mass={letters:.3f} space_mass={space:.3f}")
