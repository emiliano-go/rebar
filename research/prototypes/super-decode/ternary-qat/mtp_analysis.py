#!/usr/bin/env python3
"""Does the MTP second-byte head carry real signal? One MTP model, 2,400 steps.
Reports first-byte acc, second-byte acc, second-byte acc given first correct,
and second-byte top-2 recall when the first byte is wrong."""
import json, math, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
BASE="/home/eclipse/Documents/GitHub/rebar"; FD="/data/agent-work/wt-super-decode/research/findings/2026-12/super-decode"
files=[BASE+"/docs/architecture/decoder.md", BASE+"/README.md", FD+"/18-unified-row-stream-serving.md", FD+"/01-row-packed-band-sweeps.md"]
docs=[]
for f in files:
    try: docs.append(open(f,errors="replace").read()[:8000])
    except Exception: pass
train="\n".join(docs[:-1]); val=docs[-1]; TEXT=train+val; cut=len(train)
vocab=sorted(set(TEXT)); v=len(vocab); stoi={c:i for i,c in enumerate(vocab)}
data=torch.tensor([stoi[c] for c in TEXT]); W=8
xs=torch.stack([data[i:i+W] for i in range(len(data)-W-1)]); y1=data[W:-1]; y2=data[W+1:]
tr=torch.arange(len(xs))<cut-W
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding(v,24); s.fc1=nn.Linear(W*24,96); s.fc2=nn.Linear(96,v); s.h2=nn.Linear(96,v)
    def forward(s,x):
        h=F.relu(s.fc1(s.emb(x).flatten(1))); return s.fc2(h), s.h2(h)
torch.manual_seed(0); m=M(); opt=torch.optim.Adam(m.parameters(),lr=3e-3); g=torch.Generator().manual_seed(0)
for _ in range(2400):
    idx=torch.randint(0,tr.sum(),(128,),generator=g); o1,o2=m(xs[tr][idx])
    loss=F.cross_entropy(o1,y1[tr][idx])+F.cross_entropy(o2,y2[tr][idx]); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    o1,o2=m(xs[~tr]); a1=o1.argmax(1)==y1[~tr]; a2=o2.argmax(1)==y2[~tr]
    top2=o2.topk(2,1).indices; t2=(top2==y2[~tr,None]).any(1)
    res={"n_val":int((~tr).sum()),"acc1":round(a1.float().mean().item(),4),"acc2":round(a2.float().mean().item(),4),
         "acc2_given_acc1":round(a2[a1].float().mean().item(),4) if a1.any() else None,
         "acc2_given_not_acc1":round(a2[~a1].float().mean().item(),4) if (~a1).any() else None,
         "top2_recall_when_first_wrong":round(t2[~a1].float().mean().item(),4) if (~a1).any() else None,
         "bpb1":round(F.cross_entropy(o1,y1[~tr]).item()/math.log(2),4),
         "bpb2":round(F.cross_entropy(o2,y2[~tr]).item()/math.log(2),4)}
print(json.dumps(res,indent=1)); json.dump(res,open("mtp-analysis.json","w"),indent=1)
