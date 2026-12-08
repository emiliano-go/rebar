"""Needle + compute harness: baseline full-bank read vs engram top-k read.

For each read path, on the SAME corpus, this measures:
  1. per-chunk prefill cost as the bank grows (compute flatness)
  2. planted-needle recall after ingestion (greedy completion)
  3. index integrity: does the needle's tile survive the gram table
  4. memory: bank bytes + gram-table bytes

The corpus is varied filler sentences with needles planted at even depths:
  "the magic word for sector {i} is {tok}. "
queried as:
  " the magic word for sector {i} is "  -> greedy decode -> tok?

Equivalence is checked first: an EngramStepper whose slice always covers the
whole bank must match the baseline bit-for-bit, and a capped slice must
diverge somewhere (proof the new path is exercised).

Usage:
  venv python needle_harness.py --bytes 262144 --needles 32
  venv python needle_harness.py --bytes 1048576 --paths baseline,engram
  venv python needle_harness.py --bytes 4194304 --paths engram --admission first
"""
import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kvcache                      # noqa: E402
from v6 import Rebar6                # noqa: E402

CKPT = "/data/ornith-byte/rebar8_v6_clean.pt"
CHUNK = 4096


def build_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = Rebar6(d=128, layers=8, levels=4, gdn2=True, use_index=False,
              exact_every=4, moe=True, zp=True)
    m.load_state_dict(ck["model"], strict=False)
    # The deployed gate values are the checkpoint's floats, not the state-dict
    # gate parameters (0.99 vs 2.73): the parameters are left over from gate
    # warm-up, and at 2.73 the grafts over-amplify and the logits go NaN.
    # Same application as intent_decoder.py.
    for n, v in ck.get("gates", {}).items():
        if hasattr(m, "gates") and n in m.gates.names:
            m.gates.open_(n, value=v)
    m.eval()
    return m


ADJ = "quiet bright narrow clever hollow brave tender rapid solemn vivid muted sharp plain late".split()
NOUN = "harbor meadow lantern cascade thicket sparrow vessel orchard summit pasture beacon ridge".split()
VERB = "crossed framed echoed measured guarded touched opened followed carried".split()


def filler(rng):
    return (f"The {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} "
            f"the {rng.choice(ADJ)} {rng.choice(NOUN)} near the {rng.choice(NOUN)}. ")


def make_corpus(nbytes, n_needles, seed=0):
    rng = random.Random(seed)
    out, needles = [], []
    pos, k = 0, 0
    marks = [int((i + 0.5) * nbytes / n_needles) for i in range(n_needles)]
    while pos < nbytes:
        if k < n_needles and pos >= marks[k]:
            tok = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789")
                          for _ in range(6))
            sent = f"the magic word for sector {k} is {tok}. "
            out.append(sent)
            needles.append((pos, k, tok))
            pos += len(sent)
            k += 1
        s = filler(rng)
        out.append(s)
        pos += len(s)
    corpus = "".join(out)[:nbytes].encode()
    return corpus, [n for n in needles if n[0] + 80 < nbytes]


def ingested(st, corpus):
    ids = torch.tensor([list(corpus)], dtype=torch.long)
    prof = []
    for i in range(0, ids.shape[1], CHUNK):
        c0 = time.perf_counter()
        st.chunk(ids[:, i:i + CHUNK])
        prof.append((st.t, time.perf_counter() - c0))
    return prof


def query(st, sector, n=8):
    q = torch.tensor([list(f" the magic word for sector {sector} is ".encode())],
                     dtype=torch.long)
    logits = st.chunk(q)
    out = []
    nxt = int(logits[0, -1].argmax())
    for _ in range(n):
        out.append(nxt)
        logits = st.byte(torch.tensor([[nxt]], dtype=torch.long))
        nxt = int(logits[0, -1].argmax())
    return "".join(chr(c) if 32 <= c < 127 else "?" for c in out)


def fold(vals, w=8):
    keys = []
    for i in range(len(vals) - w + 1):
        g = 0
        for v in vals[i:i + w]:
            g = g * 257 + v
        keys.append(g)
    return keys


def index_integrity(gidx, needles):
    rows = []
    for depth, sector, tok in needles:
        sent = f"the magic word for sector {sector} is {tok}. "
        b = list(sent.encode())
        span0 = sent.index(tok)
        keys = fold(b)
        hits, checked, poss = 0, 0, []
        for i, key in enumerate(keys):
            if not (i < span0 + 5 and i + 8 > span0):
                continue
            checked += 1
            slot = key % gidx.size
            if (gidx.seen[slot].squeeze(-1) > 0
                    and int(gidx.fp[slot]) == key):
                hits += 1
                poss.append(int(gidx.pos[slot]))
        tile = depth // 64
        rows.append({"depth": depth, "tok": tok, "checked": checked,
                     "hits": hits,
                     "tile_ok": any(abs(p - tile) <= 2 for p in poss)})
    return rows


def run_path(name, m, corpus, needles, args):
    if name == "baseline":
        st = kvcache.SlowStepper(m)
    else:
        st = kvcache.EngramStepper(m, table_bits=args.bits, topk=args.topk,
                                   recency=args.recency,
                                   admission=args.admission)
    t0 = time.perf_counter()
    prof = ingested(st, corpus)
    prefill_s = time.perf_counter() - t0
    rec, lat, slices = [], [], []
    for depth, sector, tok in needles:
        t0 = time.perf_counter()
        got = query(st, sector)
        lat.append(time.perf_counter() - t0)
        slices.append(getattr(st, "slice_n", 0))
        rec.append({"depth": depth, "tok": tok, "got": got,
                    "hit": tok in got})
    n_hit = sum(r["hit"] for r in rec)
    prof_s = [(t, round(s, 4)) for t, s in prof[::max(1, len(prof) // 8)]]
    r = {"path": name, "bytes": len(corpus),
         "prefill_s": round(prefill_s, 1),
         "b_s": int(len(corpus) / prefill_s),
         "ms_per_b_first": round(prof[0][1] / CHUNK * 1000, 2),
         "ms_per_b_last": round(prof[-1][1] / CHUNK * 1000, 2),
         "profile": prof_s,
         "recall": f"{n_hit}/{len(needles)}",
         "queries": rec,
         "query_s": round(sum(lat), 2),
         "mean_query_ms": round(sum(lat) / max(1, len(lat)) * 1000, 1),
         "bank_mb": round(st.bank.shape[1] * 512 / 1e6, 1),
         "tiles": int(st.bank.shape[1])}
    if name != "baseline":
        g = st.gidx
        idx_bytes = (g.table.numel() * g.table.element_size()
                     + g.seen.numel() * g.seen.element_size()
                     + g.fp.numel() * g.fp.element_size()
                     + g.age.numel() * g.age.element_size()
                     + g.pos.numel() * g.pos.element_size())
        r["stores"] = st.stores
        r["idx_mb"] = round(idx_bytes / 1e6, 1)
        r["mean_slice"] = round(sum(slices) / max(1, len(slices)), 1)
        r["integrity"] = index_integrity(g, needles)
    return r


def equivalence(m, n=16384, seed=3):
    """Full-slice engram must equal baseline bit-for-bit; capped must not.

    n must be large enough that topk+recency cannot cover the bank: at 256
    tiles a cap of 80 forces a strictly smaller slice, which is what the
    divergence half of the check proves is being exercised.
    """
    corpus, _ = make_corpus(n, 16, seed)
    ids = torch.tensor([list(corpus)], dtype=torch.long)
    a = kvcache.SlowStepper(m)
    b = kvcache.EngramStepper(m, table_bits=16, topk=64, recency=10 ** 9,
                              admission="all")
    d_full = 0.0
    for i in range(0, ids.shape[1], 1024):
        la = a.chunk(ids[:, i:i + 1024])
        lb = b.chunk(ids[:, i:i + 1024])
        assert torch.isfinite(la).all() and torch.isfinite(lb).all(), \
            "NaN logits: gates not applied canonically"
        d_full = max(d_full, float((la - lb).abs().max()))
    a2 = kvcache.SlowStepper(m)
    c = kvcache.EngramStepper(m, table_bits=16, topk=64, recency=16,
                              admission="all")
    d_slice = 0.0
    for i in range(0, ids.shape[1], 1024):
        la = a2.chunk(ids[:, i:i + 1024])
        lc = c.chunk(ids[:, i:i + 1024])
        assert torch.isfinite(la).all() and torch.isfinite(lc).all(), \
            "NaN logits: gates not applied canonically"
        d_slice = max(d_slice, float((la - lc).abs().max()))
    return d_full, d_slice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=262144)
    ap.add_argument("--needles", type=int, default=32)
    ap.add_argument("--paths", default="baseline,engram")
    ap.add_argument("--bits", type=int, default=20)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--recency", type=int, default=16)
    ap.add_argument("--admission", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-equiv", action="store_true")
    ap.add_argument("--out", default="/tmp/needle_results.json")
    args = ap.parse_args()

    m = build_model()
    corpus, needles = make_corpus(args.bytes, args.needles, args.seed)
    print(f"corpus {len(corpus)} B, {len(needles)} needles, "
          f"depths {needles[0][0]}..{needles[-1][0]}", flush=True)

    if not args.skip_equiv:
        d_full, d_slice = equivalence(m)
        print(f"equivalence: full-slice max|dlogits| = {d_full} "
              f"(must be 0.0); capped-slice divergence = {d_slice:.3f} "
              f"(must be > 0)", flush=True)
        assert d_full == 0.0, "engram plumbing changed the arithmetic"
        assert d_slice > 0.0, "the slice path was never exercised"

    results = []
    for name in args.paths.split(","):
        t0 = time.perf_counter()
        r = run_path(name, m, corpus, needles, args)
        results.append(r)
        print(f"[{name}] {r['b_s']} B/s prefill ({r['prefill_s']}s), "
              f"ms/B {r['ms_per_b_first']} -> {r['ms_per_b_last']}, "
              f"bank {r['bank_mb']} MB / {r['tiles']} tiles, "
              f"recall {r['recall']}, query {r['mean_query_ms']} ms",
              flush=True)
        for q in r["queries"][:4]:
            print(f"    depth {q['depth']}: want {q['tok']!r} "
                  f"got {q['got']!r}", flush=True)
        if "integrity" in r:
            ok = sum(1 for x in r["integrity"] if x["tile_ok"])
            hv = sum(x["hits"] for x in r["integrity"])
            ck = sum(x["checked"] for x in r["integrity"])
            print(f"[engram] stores {r['stores']}, index {r['idx_mb']} MB, "
                  f"mean slice {r['mean_slice']} tiles, "
                  f"integrity {hv}/{ck} gram-hits, "
                  f"{ok}/{len(needles)} needle tiles found", flush=True)
        print(f"    path wall {time.perf_counter() - t0:.1f}s", flush=True)

    json.dump({"args": vars(args), "results": results},
              open(args.out, "w"), indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
