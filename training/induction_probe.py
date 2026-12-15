import sys
import random
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from train_intent import load_model, set_geometry

def randbytes(rng, n):
    return [rng.randrange(32, 127) for _ in range(n)]

def acc_at(model, seqs, spans):
    ids = torch.tensor(seqs, dtype=torch.long)
    with torch.no_grad():
        logits = model(ids)
        if isinstance(logits, tuple):
            logits = logits[0]
    pred = logits.argmax(-1)
    out = []
    for (lo, hi) in spans:
        tgt = ids[:, lo+1:hi+1]
        got = pred[:, lo:hi]
        out.append(float((tgt == got).float().mean()))
    return out

def probe(name, ckpt, window, tile, summary=0, rate=2, carry=None):
    rng = random.Random(7)
    m, ck, kw, _ = load_model(ckpt, "cpu", summary=summary, rate=rate)
    set_geometry(m, window, carry=carry or window, tile=tile,
                 summary=summary if summary else None, rate=rate)
    m.eval()
    B, R, F = 16, 64, 64
    seqs = []
    for _ in range(B):
        r = randbytes(rng, R)
        f = randbytes(rng, F)
        seqs.append([256] + r + f + r)
    a = acc_at(m, seqs, [(0, R), (R+1, R+F), (R+F+1, R+F+R)])
    # KV recall: 8 pairs of 3-byte key -> 4-byte value, then query first two keys
    seqs2 = []
    for _ in range(B):
        pairs = [(randbytes(rng,3), randbytes(rng,4)) for _ in range(8)]
        s = [256]
        for k,v in pairs:
            s += k+v
        for k,v in pairs[:2]:
            s += k+v
        seqs2.append(s[:256])
    q0 = 1+8*7
    kv = acc_at(m, seqs2, [(q0, q0+6), (q0+7, q0+13)])
    print("%-28s repeat-copy 1st=%.3f filler=%.3f 2nd=%.3f | KV-query acc=%.3f %.3f (chance %.3f)"
          % (name, a[0], a[1], a[2], kv[0], kv[1], 1/95))

probe("production v3d w128", "/data/ornith-byte/rebar8_intent_v3d.pt", 128, 64)
probe("s2e step6600 w8192", "/data/ornith-byte/xctx/s2e/s2e-w8192-step6600.pt", 8192, 512)
probe("s2e16 step2000 w16384", "/data/ornith-byte/xctx/s2e16/s2e16-w16384-step2000.pt", 16384, 512, summary=1536, rate=8, carry=4096)
print("PROBE-DONE")
