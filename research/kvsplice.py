"""Can the model use a chunk that retrieval puts in front of it?

Attention reach is 1,280 bytes. Retrieval finds the right position 99.5 % of the time.
This tests the join: fetch the 512-byte chunk around the retrieved position, put it in
the window immediately before the cue, and ask the model to continue the cue.

Two arms, identical decode and identical final cue, so the model's format ability is
held constant and only the presence of the evidence changes:

    spliced   [evidence chunk containing the fact][newline][cue]  -> digits are ~50-400
              bytes earlier, INSIDE the window
    control   [newline][cue]                                      -> digits are 400 kB
              earlier in the document, outside the window

If spliced answers and control does not, the join works and the document distance stops
mattering. If both fail, the model cannot use in-window evidence either, and the blocker
is not attention -- it is that nothing trained it to copy on demand.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import bench_qa as Q
from rebarloop_fast import load_model
from v6 import PersistentIndex

dev = "cuda"
T = 1024
FACTS = 32
doc, planted = Q.document(1 << 20, FACTS, 1)
model = load_model("/data/ornith-byte/runs/ro_next2_fixed.pt")
model.use_index = True; model.index_val = "byte"; model.key_order = 16; model.index_w = 100.0
pi = PersistentIndex(table_bits=24, d=1, device=dev, ways=2)
st = {}; step = 4096
with torch.no_grad():
    for lo in range(0, len(doc) - step + 1, step):
        ids = torch.as_tensor(np.frombuffer(doc[lo:lo+step], dtype=np.uint8)[None]
                              .astype(np.int64)).to(dev)
        model(ids, ids_cpu=ids.cpu(), persistent_index=pi, state=st, state_out=st)
pi.read_only = True

def pad(tail: bytes) -> np.ndarray:
    tail = tail[-T:]
    return np.frombuffer(b" " * (T - len(tail)) + tail, dtype=np.uint8).copy()

def arm(use_evidence: bool):
    rows = []
    for p in planted:
        pre = p["prefix"]; at = p["at"]
        if use_evidence:
            head = doc[max(0, at - 400):at + 8]      # cue + code + ".\n"
            rows.append(pad(head + b"\n" + pre))
        else:
            rows.append(pad(b"\n" + pre))
    got = Q.run_arm(lambda r: Q.graft_step(model, r, pi), np.stack(rows), 6,
                    lambda k, lg: (None, None))
    return Q.score(got["answers"], planted), [a.decode("latin1") for a in got["answers"][:4]]

# The index must be OFF for the decode, or both arms are answered by the index and
# the splice is never tested. It stays on only for the position lookup above.
model.use_index = False

for name, use in (("control", False), ("spliced", True)):
    s, sample = arm(use)
    print(json.dumps({"arm": name, "exact_frac": s["exact_frac"],
                      "first_byte_frac": s["first_byte_frac"],
                      "mean_digits_right": s["mean_digits_right"],
                      "sample": sample}), flush=True)
