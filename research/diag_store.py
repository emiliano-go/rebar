import sys, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
import bench_million as M
from rebarloop_fast import load_model
from v6 import PersistentIndex
DEV="cuda"
total=1310720; D=1048576
from byte_agent.shards import TargetDataset
va=TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
docs=[torch.as_tensor(va[i][0]).tolist() for i in range(8)]
bg=M.background(docs,total)
import random
rng=random.Random(0); taken=set(); recs=[]
for k in range(3):
    p=total-16-D-k*40
    n=M.make_needle(rng,bg,taken); bg[p:p+16]=n
    recs.append({"pos":p,"needle":n})
stream=list(bg)
for r in recs:
    stream.extend(r["needle"][:8]); r["q"]=len(stream)-1; stream.extend(M.SEP)
model=load_model("/data/ornith-byte/rebar8_v7.pt"); model.index_val="next"
pi=PersistentIndex(table_bits=18,d=model.d,device=DEV)
lp_all,cut,tail,model,pi=M.prefill(model,stream,pi)
w=model.emb.weight.float()
for r in recs:
    j=r["q"]-cut
    kq=model.pack_keys(tail)[:,j].reshape(-1)
    raw,sn=pi.retrieve(kq); raw=raw[0].float()
    sc=w@raw; top3=sc.topk(3).indices.tolist()
    def cs(b): return round(float(torch.nn.functional.cosine_similarity(raw[None], w[b][None])),3)
    print(f"pos%1024={r['pos']%1024} true={r['needle'][8]} top3={top3} "
          f"cos_true={cs(r['needle'][8])} cos_space={cs(32)} seen={float(sn.max()):g}")
