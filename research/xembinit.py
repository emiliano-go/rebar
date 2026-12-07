"""Init fact: tied head + nn.Embedding default std 1.0 => logits std ~22 => CE ~233.

Also reports the embedding std the trained checkpoint settled on, which is what
a fresh run has to reach by itself.
"""
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

for path in ["/data/ornith-byte/runs/final_ts.pt",
             "/data/ornith-byte/runs/trial_ce_6k_lr1e5_b.pt"]:
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        print(path, "unreadable", e)
        continue
    sd = ck.get("model", ck)
    w = sd.get("emb.weight")
    if w is None:
        print(path, "no emb.weight", list(sd)[:4])
        continue
    print("%-58s emb std %.5f  mean|w| %.5f  max|w| %.3f"
          % (path.split("/")[-1], float(w.std()), float(w.abs().mean()), float(w.abs().max())))
