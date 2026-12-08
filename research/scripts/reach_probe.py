"""The reach ruler (plan C1, 07/12/26), frozen before any window work.

Two probe families at gaps 512B..32KB, base weights vs copy-gate overlay:

1. farcopy - verbatim 64B phrase repeated after G bytes. Measures pure
   retrieval reach: the dense window dies past ~1.3KB (8 layers x 160B
   composed), the ByteIndex overlay is gap-independent by design.

2. kvbind - 8-byte key at 64, 8-byte value at 76; the key recurs at
   G+64 and the CE of the value span at G+76 is the associative-binding
   reach. This is the probe the 8k->16k->32k ladder must move: long-range
   REASONING is binding, not verbatim copy.

Run: venv python reach_probe.py [--max 32768]
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from byte_agent.shards import TargetDataset  # noqa: E402
from copyfix import ByteIndex, CopyGate, stream_hits, mixed_log_probs  # noqa: E402
from runcopyfix import load_model  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/rebar8_v6_clean.pt"
GATE_CKPT = "/data/ornith-byte/rebar8_copygate.pt"
GAPS = [512, 1024, 2048, 4096, 8192, 16384, 32768]
OUT = "/data/ornith-byte/reach_results.json"


def build_stream(va, length, plants):
    """length bytes of validation text with (pos, bytes) plants."""
    buf, i, n = [], 0, 0
    while n < length:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:length].clone()
    for pos, payload in plants:
        s[pos:pos + len(payload)] = payload.to(s.device)
    return s[None]


def span_ce(model, emb, gate, ids, lo, hi, mode):
    ids = ids.to(dev)
    with torch.no_grad():
        bi = ByteIndex(table_bits=18, device=dev)
        logits, _ = model(ids, ids_cpu=ids.cpu())
        hits, nbs = stream_hits(model, ids, bi)
    lg = logits[:, lo - 1:hi - 1].reshape(-1, 260).float()
    tgt = ids[:, lo:hi].reshape(-1)
    h = hits[:, lo - 1:hi - 1].reshape(-1, 1)
    nb = nbs[:, lo - 1:hi - 1].reshape(-1)
    if mode == "off":
        return float(F.cross_entropy(lg, tgt)), 0.0
    base_lp = F.log_softmax(lg, dim=-1)
    g = gate(base_lp, emb[nb.clamp(0, 259)], h)
    lp_t = mixed_log_probs(lg, nb, h, g, targets=tgt)
    return float(-lp_t.mean()), float(g[h.squeeze(-1) > 0].mean()) \
        if (h > 0).any() else 0.0


def main():
    max_gap = 32768
    if "--max" in sys.argv:
        max_gap = int(sys.argv[sys.argv.index("--max") + 1])
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model, _ = load_model(CKPT)
    emb = model.emb.weight.detach()
    gate = CopyGate(d_emb=128).to(dev)
    gate.load_state_dict(torch.load(GATE_CKPT, map_location=dev,
                                    weights_only=False)["gate"])
    gate.eval()

    gp = torch.Generator().manual_seed(1234)
    phrase = torch.randint(1, 255, (64,), generator=gp)
    key = torch.randint(1, 255, (8,), generator=gp)
    val = torch.randint(1, 255, (8,), generator=gp)

    rows = []
    for g_bytes in [g for g in GAPS if g <= max_gap]:
        at = g_bytes + 64
        length = at + 256
        # -- farcopy: verbatim phrase, cue at 64, target at G+64 --------
        s = build_stream(va, length, [(64, phrase), (at, phrase)])
        for mode in ("off", "on"):
            ce, gh = span_ce(model, emb, gate, s, at, at + 64, mode)
            rows.append({"probe": "farcopy", "gap": g_bytes, "gate": mode,
                         "ce": round(ce, 4), "g_at_hits": round(gh, 4)})
            print(json.dumps(rows[-1]), flush=True)
        # -- kvbind: key@64 value@72 (the fact); key cue@G+64; the value
        # recurs at G+72 and its CE is the binding reach. The value sits
        # immediately after the key so the probe is diagnostic: base-off
        # measures pure attention binding, gate-on measures retrieval-
        # assisted recall (the key's 8-gram matches, its stored
        # continuation IS the value) ------------------------------------
        plants = [(64, key), (72, val), (at, key), (at + 8, val)]
        s = build_stream(va, length, plants)
        for mode in ("off", "on"):
            ce, gh = span_ce(model, emb, gate, s, at + 8, at + 16, mode)
            rows.append({"probe": "kvbind", "gap": g_bytes, "gate": mode,
                         "ce": round(ce, 4), "g_at_hits": round(gh, 4)})
            print(json.dumps(rows[-1]), flush=True)

    json.dump(rows, open(OUT, "w"), indent=1)
    print("REACH-PROBE-DONE %d rows -> %s" % (len(rows), OUT))


if __name__ == "__main__":
    main()
