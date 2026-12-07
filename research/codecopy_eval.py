"""Can the byte model ingest CODE and copy/generate off it? (phase 2)

For each repo: hold out 20% of .py files, build a ByteIndex from the other
80% (the "ingest"), then measure on the held-out stream:
  - base CE (gate off) vs mixed CE (gate on, ingest hits only)
  - hit fraction: how often the 8-gram context exists in the ingested code
  - CE on hit positions, base vs mixed (the copy payoff)
  - far-copy demo: a real 64-byte snippet FROM THE INGESTED CODE placed at
    distance 4096 in held-out code - exact-byte accuracy, gate off vs on.

The gate is rebar8_copygate.pt (trained on natural text, zero-shot on code).

Run: ~/Documents/GitHub/accroresolv/.venv/bin/python codecopy_eval.py
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6 import PersistentIndex  # noqa: E402
from copyfix import ByteIndex, CopyGate, stream_hits, mixed_log_probs  # noqa: E402
from runcopyfix import load_model  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/rebar8_v6_clean.pt"
GATE = "/data/ornith-byte/rebar8_copygate.pt"
REPOS = {
    "dbwarden": "/home/eclipse/Documents/GitHub/dbwarden-org/dbwarden/dbwarden",
    "trustsight": "/home/eclipse/Documents/GitHub/trustsight/trustsight/src",
}
CHUNK = 16384  # 16 tiles


def files_of(root):
    out = []
    for r, dirs, fs in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for f in sorted(fs):
            if f.endswith(".py"):
                out.append(os.path.join(r, f))
    return sorted(out)


def stream_of(files):
    b = bytearray()
    for f in files:
        b += open(f, "rb").read()
        b += b"\n\n"
    return torch.frombuffer(bytes(b), dtype=torch.uint8).long().to(dev)


def populate(model, bidx, ids):
    keys = model.pack_keys(ids[None])[0]
    # key at p (8-gram ending at p) pairs with byte ids[p+1]: p runs 7..T-2
    k, nb = keys[7:-1], ids[8:]
    for i in range(0, len(k), 2_000_000):
        bidx.store(k[i:i + 2_000_000].contiguous(), nb[i:i + 2_000_000].contiguous())


def snapshot(bidx):
    return (bidx.nb.clone(), bidx.fp.clone(), bidx.seen.clone())


def restore(bidx, snap):
    bidx.nb, bidx.fp, bidx.seen = snap[0].clone(), snap[1].clone(), snap[2].clone()


def run_repo(name, root, model, gate, emb):
    files = files_of(root)
    cut = int(len(files) * 0.8)
    idx_ids = stream_of(files[:cut])
    ev_ids = stream_of(files[cut:])
    bidx = ByteIndex(table_bits=22, device=dev)
    populate(model, bidx, idx_ids)
    snap = snapshot(bidx)

    tot = torch.tensor(0.0, device=dev)
    base_sum = hit_n = 0
    mixed_sum = base_at_hit_sum = mixed_at_hit_sum = 0.0
    for i in range(0, len(ev_ids) - 1, CHUNK):
        ids = ev_ids[i:i + CHUNK][None]
        T = ids.shape[1]
        restore(bidx, snap)
        with torch.no_grad():
            zi = PersistentIndex(table_bits=18, d=128, device=dev)
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=zi)
            hits, nbs = stream_hits(model, ids, bidx)
            lg = logits[:, :T - 1].reshape(-1, 260).float()
            tgt = ids[:, 1:].reshape(-1)
            h = hits[:, :T - 1].reshape(-1, 1)
            nb = nbs[:, :T - 1].reshape(-1)
            base_ce = F.cross_entropy(lg, tgt, reduction="sum")
            tot += base_ce
            base_sum += T - 1
            base_lp = F.log_softmax(lg, dim=-1)
            g = gate(base_lp, emb[nb.clamp(0, 259)], h)
            lp = mixed_log_probs(lg, nb, h, g)
            mixed_sum += float(-lp.gather(1, tgt[:, None]).sum())
            hm = h.squeeze(-1) > 0
            hit_n += int(hm.sum())
            if hm.any():
                base_at_hit_sum += float(F.cross_entropy(lg[hm], tgt[hm], reduction="sum"))
                mixed_at_hit_sum += float(-lp[hm].gather(1, tgt[hm][:, None]).sum())
            del logits, lg, lp
    base_ce = float(tot) / base_sum
    mixed_ce = mixed_sum / base_sum
    hit_frac = hit_n / base_sum

    # far-copy demo: a real snippet from the INGESTED code, placed at 4K
    phrase = idx_ids[100_000:100_064]
    s = ev_ids[:4300].clone()
    s[4096:4160] = phrase
    ids = s[None]
    restore(bidx, snap)
    with torch.no_grad():
        zi = PersistentIndex(table_bits=18, d=128, device=dev)
        logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=zi)
        hits, nbs = stream_hits(model, ids, bidx)
        lg = logits[:, 4096:4160].reshape(-1, 260).float()
        tgt = ids[0][4097:4161]
        h = hits[:, 4096:4160].reshape(-1, 1)
        nb = nbs[:, 4096:4160].reshape(-1)
        base_exact = float((lg.argmax(-1) == tgt).float().mean())
        base_lp = F.log_softmax(lg, dim=-1)
        g = gate(base_lp, emb[nb.clamp(0, 259)], h)
        lp = mixed_log_probs(lg, nb, h, g)
        mixed_exact = float((lp.argmax(-1) == tgt).float().mean())
        frac_hits = float(h.mean())
    return {
        "repo": name, "files": len(files),
        "idx_mb": round(len(idx_ids) / 1e6, 2), "ev_kb": round(len(ev_ids) / 1e3),
        "base_ce": round(base_ce, 4), "mixed_ce": round(mixed_ce, 4),
        "ce_delta": round(base_ce - mixed_ce, 4),
        "hit_frac": round(hit_frac, 4),
        "base_ce_at_hits": round(base_at_hit_sum / max(hit_n, 1), 4),
        "mixed_ce_at_hits": round(mixed_at_hit_sum / max(hit_n, 1), 4),
        "far4k": {"base_exact": round(base_exact, 3),
                  "mixed_exact": round(mixed_exact, 3),
                  "hit_frac_at_phrase": round(frac_hits, 3)},
    }


def main():
    model, ck = load_model(CKPT)
    gck = torch.load(GATE, map_location=dev, weights_only=False)
    gate = CopyGate().to(dev)
    gate.load_state_dict(gck["gate"])
    gate.eval()
    emb = model.emb.weight.detach()
    for name, root in REPOS.items():
        t0 = time.time()
        print(name, flush=True)
        r = run_repo(name, root, model, gate, emb)
        r["sec"] = round(time.time() - t0, 1)
        print({k: v for k, v in r.items() if k != "repo"}, flush=True)
    print("CODECOPY-EVAL-DONE")


if __name__ == "__main__":
    main()
