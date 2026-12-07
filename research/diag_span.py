import sys, random, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
import bench_million as M
from byte_agent.shards import TargetDataset
from rebarloop_fast import load_model
from v6 import PersistentIndex
DEV="cuda"
D = 1 << 20
TOTAL = D + (1 << 16)   # the stream must be longer than the distance
va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
docs=[torch.as_tensor(va[i][0]).tolist() for i in range(8)]
bg = M.background(docs, TOTAL)
rng = random.Random(7); taken=set(); recs=[]
for k in range(8):
    p = TOTAL - 16 - D - k*48
    n = M.make_needle(rng, bg, taken); bg[p:p+16] = n
    recs.append({"pos":p, "needle":n})
stream = list(bg)
for r in recs:
    stream.extend(r["needle"][:8]); r["q"]=len(stream)-1; stream.extend(M.SEP)
model = load_model("/data/ornith-byte/rebar8_v7.pt"); model.index_val="next"
pi = PersistentIndex(table_bits=20, d=model.d, device=DEV)
got = M.prefill(model, stream, pi, [r["q"] for r in recs])
in_span = exact = hit_n = 0
for r in recs:
    ctx = torch.tensor([stream[r["q"]-7:r["q"]+1]], dtype=torch.long, device=DEV)
    kq = model.pack_keys(ctx)[:, -1].reshape(-1)
    pos, hit = pi.retrieve_pos(kq)
    p = int(pos[0]); h = bool(hit[0])
    hit_n += h
    exact += int(h and p == r["pos"] + 7)
    in_span += int(h and (r["pos"] <= p < r["pos"] + 16))
    print(f"q={r['q']} needle_at={r['pos']} retrieved_pos={p} hit={h} "
          f"offset={p-r['pos'] if h else None}")
print(f"SUMMARY hit={hit_n}/8 in_span={in_span}/8 exact_key_pos={exact}/8")
