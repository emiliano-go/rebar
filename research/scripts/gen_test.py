"""Can Rebar7 WRITE, or can it only copy? Free generation from a short prompt."""
import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import torch
from rebarloop_fast import FastLoop, load_model

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None

PROMPTS = [b"Peter was ",
           b"The apostle Paul wrote ",
           b"David was a king who ",
           b"In the beginning God created the heaven and the earth. And the earth was "]

torch.manual_seed(0)
for prompt in PROMPTS:
    lp = FastLoop(model, B=1, use_graph=True)
    out = bytearray()
    for ch in prompt:
        r = lp.step(ch)
    for _ in range(200):
        nxt = int(r[0].argmax())
        out.append(nxt if nxt < 256 else 32)
        r = lp.step(nxt)
    txt = bytes(out).decode("latin-1").replace("\n", " ")
    print("\nprompt: %r" % prompt.decode())
    print("  ->    %s" % txt[:190])
