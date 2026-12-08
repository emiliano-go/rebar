"""Why do 7 of 32 facts never match? Compare the key at the fact with the key at the query."""
import sys, numpy as np, torch
sys.path.insert(0,"/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0,".")
import bench_qa as Q
from rebarloop_fast import load_model
from v6 import PersistentIndex
DEV="cuda"
TOTAL=1048576; FACTS=32; T=2048
doc, planted = Q.document(TOTAL, FACTS, 1)
rows, cues = Q.windows(doc, planted, T)
model = load_model("/data/ornith-byte/runs/ro_next2_fixed.pt")
model.index_val="byte"; model.key_order=16
bits = int(sys.argv[1]) if len(sys.argv) > 1 else 20
pi = PersistentIndex(table_bits=bits, d=1, device=DEV)
st={}; step=4096
WRITTEN = set()
POSITIONS = set()
_orig_store = pi.store
def _hook(keys, snapshots, positions=None):
    _orig_store(keys, snapshots, positions)
    if positions is not None:
        for kk, pp in zip(keys.tolist(), positions.tolist()):
            WRITTEN.add((kk, pp))
            POSITIONS.add(pp)
pi.store = _hook
with torch.no_grad():
    for lo in range(0, len(doc)-step+1, step):
        ids=torch.as_tensor(np.frombuffer(doc[lo:lo+step],dtype=np.uint8)[None].astype(np.int64)).to(DEV)
        model(ids, ids_cpu=ids.cpu(), persistent_index=pi, state=st, state_out=st)
def key_at(buf, end):
    # the 16-byte key ending at buf[end]
    seg = torch.tensor([[int(b) for b in buf[end-15:end+1]]], dtype=torch.long, device=DEV)
    return model.pack_keys(seg)[:, -1]
miss_store = miss_query = hit = 0
for p, row in zip(planted, rows):
    at = p["at"]                      # first code digit
    k_fact = key_at(doc, at-1)        # key as the document would store it
    k_q = key_at(bytes(row), len(row)-1)
    _, h_fact = pi.retrieve(k_fact)
    _, h_q = pi.retrieve(k_q)
    same = bool((k_fact == k_q).all())
    hit += int(bool(h_q[0]))
    miss_store += int(not bool(h_fact[0]))
    miss_query += int(not same)
print(f"SUMMARY query_hit={hit}/32 fact_key_stored={32-miss_store}/32 "
      f"fact_key==query_key={32-miss_query}/32")
proc_end = ((len(doc)-step+1)//step)*step
print("doc_len", len(doc), "processed_to", proc_end, "pairs_stored", len(WRITTEN), "distinct_positions", len(POSITIONS))
for i,(p,row) in enumerate(zip(planted, rows)):
    at = p["at"]; k = key_at(doc, at-1); _, h = pi.retrieve(k)
    if not bool(h[0]):
        slot = int(k.item()) % pi.size
        fp = int(pi.fp[slot]); sn = float(pi.seen[slot])
        # the chunk the fill used, and the key it would compute there
        lo = ((at-1) // step) * step
        chunk = doc[lo:lo+step]
        if len(chunk) == step:
            seg = torch.tensor([[int(b) for b in chunk[at-1-lo-15:at-1-lo+1]]],
                               dtype=torch.long, device=DEV)
            k_fill = model.pack_keys(seg)[:, -1]
        else:
            k_fill = None
        print(f"MISS i={i} at={at} at%1024={(at-1)%1024} "
              f"slot_seen={sn:g} slot_empty={fp==-1} slot_is_ours={fp==int(k.item())} "
              f"fill_key_equals_doc_key={None if k_fill is None else bool((k_fill==k).all())} "
              f"pair_reached_store={(int(k.item()), at-1) in WRITTEN} "
              f"pos_reached={(at-1) in POSITIONS}")
