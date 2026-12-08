import sys, numpy as np, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
import bench_qa as Q
from rebarloop_fast import load_model
from v6 import PersistentIndex
dev="cuda"
doc, planted = Q.document(1<<20, 64, 1)
rows, _ = Q.windows(doc, planted, 1024)
m = load_model("/data/ornith-byte/runs/ro_next2_fixed.pt")
m.use_index=True; m.index_val="byte"; m.key_order=16
pi = PersistentIndex(table_bits=23, d=1, device=dev, ways=2)
st={}; step=4096
with torch.no_grad():
    for lo in range(0, len(doc)-step+1, step):
        ids=torch.as_tensor(np.frombuffer(doc[lo:lo+step],dtype=np.uint8)[None].astype(np.int64)).to(dev)
        m(ids, ids_cpu=ids.cpu(), persistent_index=pi, state=st, state_out=st)
for w in (0.0, 100.0):
    m.index_w=w
    lg = Q.graft_step(m, rows[:4], pi)
    print("w",w,"argmax",lg.argmax(-1).tolist(),"codes",[p["code"].decode() for p in planted[:4]])
