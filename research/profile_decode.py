"""Decode-speed profile for the REBAR inference path (CPU, production route).

Times a no-KV-cache greedy decode (the same re-prefill loop the intent
fallback uses) over prompts of several lengths, and one train-style forward
pass, on CPU with the base checkpoint. Pure measurement; no writes.
"""
import sys, os, time
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
import v6

CK = "/data/ornith-byte/rebar8_v6_clean.pt"
ck = torch.load(CK, map_location="cpu", weights_only=False)
kw = dict(levels=4, gdn2=True, use_index=False, exact_every=4, moe=True, zp=True)
model = v6.Rebar6(d=128, layers=8, **kw)
sd = {k: v for k, v in ck["model"].items() if k in model.state_dict()}
model.load_state_dict(sd, strict=False)
model.eval()

def forward1(ids):
    t = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(t, ids_cpu=t)
    return logits

def decode(prompt_ids, max_new=48):
    ids = list(prompt_ids)
    for _ in range(max_new):
        logits = forward1(ids)
        nxt = int(logits[0, -1].argmax())
        if nxt == 256:
            break
        ids.append(nxt)
    return ids[len(prompt_ids):]

prompts = {
    "32B": b"add milk to my shopping list\n",
    "64B": b"hey, could you maybe add some milk and also bread to my shopping list\n",
    "128B": b"um so i was thinking like maybe you could help me out here and add milk and bread and also eggs to my shopping list please if you dont mind\n",
}

print("== forward pass (1 seq, CPU) ==")
for name, p in prompts.items():
    ids = [256] + list(p)
    t0 = time.time(); forward1(ids); dt = time.time() - t0
    print("%s: prompt %dB, forward %.0f ms" % (name, len(p), dt * 1000))

print("== greedy decode, 48 new bytes, CPU ==")
for name, p in prompts.items():
    ids = [256] + list(p) + list(b"tool> ")
    t0 = time.time()
    out = decode(ids, max_new=48)
    dt = time.time() - t0
    print("%s: %.1f s for %d bytes (%.0f ms/byte, %d re-prefills)"
          % (name, dt, len(out), dt * 1000 / max(1, len(out)), len(out)))

print("PROFILE-DONE")
