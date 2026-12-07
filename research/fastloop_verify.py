"""Is the graph path CORRECT, or just fast?"""
import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import torch
from rebarloop_fast import FastLoop, load_model

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None

SEQ = [b for b in b"In the beginning God created the heaven"] * 2

def run(use_graph):
    lp = FastLoop(model, B=1, use_graph=use_graph)
    outs = []
    for ch in SEQ:
        out = lp.step(ch)                     # step() RETURNS the logits
        outs.append(int(out[0].argmax()))
    return outs

a = run(False)
b = run(True)
print("steps compared:", len(a))
print("graph-off argmax :", a[:12], "...")
print("graph-on  argmax :", b[:12], "...")
print("identical:", a == b)
diff = sum(1 for x, y in zip(a, b) if x != y)
print("mismatches: %d/%d" % (diff, len(a)))
