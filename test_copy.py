import sys
sys.path.insert(0,'/home/eclipse/Documents/GitHub/eclipse/src'); sys.path.insert(0,'.')
import torch, bench_qa as Q, fwm
from rebarloop_fast import load_model
dev='cuda'
model = load_model('/data/ornith-byte/runs/copy_w2048.pt')
for b in model.blocks: b.window = 8
mem = fwm.build(model, rank=16, chunk=64, heads=4, kind="copy", byte_key_width=16)
for m in mem: m.deactivate()
mem[-1].activate()
T=1024
doc, planted = Q.document(1<<20, 8, 1, digits=2)
corpus = Q.corpus(2**19)
ok=0
for p0 in planted:
    pre=p0['prefix']; at=p0['at']
    head = doc[max(0,at-len(pre)):at+p0['code'].__len__()+2]
    filler = corpus[:400]
    row = bytes(b" "*(T-len(head+b"\n"+filler+b"\n"+pre)) + head+b"\n"+filler+b"\n"+pre)
    ids = torch.tensor([[b if b<260 else 32 for b in row]], dtype=torch.long, device=dev)
    with torch.no_grad():
        lg = model(ids, ids_cpu=ids.cpu())
    lg = lg[0] if isinstance(lg, tuple) else lg
    pred = bytes([int(lg[0,-1].argmax())])
    ok += (pred == p0['code'][:1])
print("copy table first-byte: %d/%d" % (ok, len(planted)))
