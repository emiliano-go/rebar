"""Does the index hold the answer at 1M, and does the model use it?

§117 showed the summary index fires at a megabyte (`seen` = 1.0) while the
answer stays at chance, and blamed a granularity mismatch: a local 8-gram key
with a per-tile mean as its value. This separates the two halves of that claim
with a direct read of the stored value.

  store     the value retrieved at the query is a d-vector, and the output head
            is tied to `emb.weight`, so a nearest-embedding read of it is the
            most the index could possibly know. `direct_top1` is that read.
  model     the logits the network actually produces, after `idx_proj` and
            `idx_gate` have had their say.

A store that holds the answer while the model does not use it points at the
readout, which is three small layers, rather than at reach or capacity, which
§117 already ruled out.

One prefill serves every needle: the queries are appended in order and their
logits are read out of the final call, so N needles cost one pass rather than N.
"""

import argparse
import math
import random
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
from rebarloop_fast import load_model  # noqa: E402
from v6 import PersistentIndex        # noqa: E402

DEV = "cuda"
ALPHA = [b for b in range(33, 127) if b not in (34, 39, 92)]
CHUNK = 1024
SEP = b" and then the story goes on. "


def background(docs, total):
    out, i = [], 0
    while len(out) < total:
        out.extend(int(b) for b in docs[i % len(docs)])
        i += 1
    return out[:total]


def make_needle(rng, bg, taken):
    windows = {tuple(bg[i:i + 8]) for i in range(len(bg) - 7)}
    for _ in range(20000):
        n = bytes(rng.choice(ALPHA) for _ in range(16))
        if n in taken or tuple(n[:8]) in windows:
            continue
        taken.add(n)
        return n
    raise RuntimeError("could not build a unique needle")


@torch.no_grad()
def prefill(model, stream, pi, qpos):
    """Chunked windowed prefill; logits are kept only at query positions.

    1,024-byte chunks keep every call tile-aligned, which is what the tile-keyed
    grafts require of a carried state. Queries are not assumed to fall in the
    final chunk: with more than about 25 needles the appended query block spans
    several, and an earlier version indexed off the end of the last one.
    """
    st = {}
    got = {}
    qpos = set(qpos)
    reading = False
    for a in range(0, len(stream), CHUNK):
        b = min(a + CHUNK, len(stream))
        if pi is not None and not reading and any(a <= q < b for q in qpos):
            # From the first window that contains a query, stop storing: the
            # queries would otherwise write themselves over the entries they
            # are about to read.
            pi.read_only = True
            reading = True
        ids = torch.tensor([stream[a:b]], dtype=torch.long, device=DEV)
        lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pi,
                      state=st, state_out=st)
        for q in qpos:
            if a <= q < b:
                got[q] = torch.log_softmax(lg[0, q - a].float(), dim=-1)
    return got


def score(lp, correct):
    p = math.exp(float(lp[correct]))
    rank = int((lp > lp[correct]).sum().item()) + 1
    return p, rank, int(lp.argmax().item()) == correct


def run(total, distances, bits, val_mode, needles, seed=0,
        ckpt="/data/ornith-byte/rebar8_v7.pt"):
    from byte_agent.shards import TargetDataset
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    docs = [torch.as_tensor(va[i][0]).tolist() for i in range(8)]
    bg = background(docs, total)

    rng = random.Random(seed)
    taken = set()
    recs = []
    for D in distances:
        for k in range(needles):
            p = total - 16 - D - k * 40
            if p < 64:
                continue
            n = make_needle(rng, bg, taken)
            bg[p:p + 16] = n
            recs.append({"want": D, "pos": p, "needle": n})
    if not recs:
        raise SystemExit("no distance fits in --total")

    stream = list(bg)
    for rec in recs:
        stream.extend(rec["needle"][:8])
        rec["q"] = len(stream) - 1
        stream.extend(SEP)

    model = load_model(ckpt)
    model.index_val = val_mode
    pi = PersistentIndex(table_bits=bits, d=model.d, device=DEV) \
        if model.use_index else None
    got = prefill(model, stream, pi, [r["q"] for r in recs])

    rows = []
    for rec in recs:
        lp = got[rec["q"]]
        prob, rank, top1 = score(lp, rec["needle"][8])
        dt1, dcos, seen = None, None, 0.0
        if pi is not None:
            # The key at the query is the trailing 8-gram of the stream, so it
            # is rebuilt from the stream rather than from whichever chunk the
            # query happened to land in.
            ctx = torch.tensor([stream[rec["q"] - 7:rec["q"] + 1]],
                               dtype=torch.long, device=DEV)
            kq = model.pack_keys(ctx)[:, -1].reshape(-1)
            raw, sn = pi.retrieve(kq)
            # seen gates the whole read: a slot whose fingerprint does not match
            # holds some other key's value, so reading it directly reports a
            # collision as a store failure. Count a store hit only when the
            # fingerprint matched.
            seen = float(sn.max())
            raw = raw[0].float()
            w = model.emb.weight.float()
            dt1 = int((w @ raw).argmax()) == rec["needle"][8]
            dcos = float(torch.nn.functional.cosine_similarity(
                raw[None], w[rec["needle"][8]][None]))
        rows.append((rec["want"], rec["q"] - (rec["pos"] + 8), prob, rank,
                     top1, dt1, dcos, seen))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1310720)
    ap.add_argument("--distances", default="65536,1048576")
    ap.add_argument("--bits", type=int, default=18)
    ap.add_argument("--val_mode", default="tile", choices=["tile", "next"])
    ap.add_argument("--needles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v7.pt")
    a = ap.parse_args()

    rows = run(a.total, [int(x) for x in a.distances.split(",")],
               a.bits, a.val_mode, a.needles, a.seed, a.ckpt)
    for want, dist, prob, rank, top1, dt1, dcos, seen in rows:
        print(f"val={a.val_mode} want={want:<8} dist={dist:<8} "
              f"model_top1={top1} rank={rank:<4} prob={prob:.4g} "
              f"store_top1={dt1} cos={None if dcos is None else round(dcos, 3)} "
              f"seen={seen:g}",
              flush=True)
    for want in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == want]
        n = len(sel)
        hits = [r for r in sel if r[7] >= 0.5]
        print(f"SUMMARY val={a.val_mode} want={want} n={n} "
              f"model_top1={sum(r[4] for r in sel)}/{n} "
              f"seen={len(hits)}/{n} "
              f"store_top1={sum(bool(r[5]) for r in hits)}/{len(hits)} "
              f"median_rank={sorted(r[3] for r in sel)[n // 2]}", flush=True)


if __name__ == "__main__":
    main()
