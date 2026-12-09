"""Fine-tune rebar8_v6_clean.pt as the intent decoder (build-order item 2).

Task: messy user text -> canonical doorman command, byte-level SFT. The skill
must live in WEIGHTS (the shipped-skill doctrine), so the persistent index is
OFF both here and at inference: canonical commands repeat heavily across
training streams and a live index would become load-bearing, which a fresh
session would not reproduce.

Stream format (matches intent_decode.py exactly):
  [EOT] <text> \n tool> <target> \n [EOT] <text> \n tool> <target> \n ...

Eval during training: val CE + greedy-decode exact accuracy on held-out
examples (the metric that matters; CE is only a proxy).
"""
# rebar layout: the network lives in model/
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from v6 import Rebar6, PersistentIndex  # noqa: E402

EOT = 256
TOOL_PREFIX = b"\ntool> "
DATA = "/data/ornith-byte/intent"


def load_model(ckpt, dev, use_index=False):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    kw = dict(levels=4, gdn2=True, use_index=use_index, exact_every=4,
              moe=True, zp=True)
    m = Rebar6(d=128, layers=8, **kw).to(dev)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    if unexpected:
        print("unexpected keys (ok, index grafts):", len(unexpected))
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    pidx = None
    if use_index:
        # index-graft variant: the session graft is live during training
        # (it updates from stream snapshots) and its trained state ships
        # with the checkpoint so eval/inference see the same graft.
        pidx = PersistentIndex(table_bits=18, d=128, device=dev)
        ix = ck.get("index") or {}
        if isinstance(ix, dict) and "table" in ix:
            pidx.table = ix["table"].to(dev)
            pidx.seen = ix["seen"].to(dev)
            print("persistent index: loaded from ckpt")
        else:
            print("persistent index: fresh (none in ckpt)")
    return m, ck, kw, pidx


def enc(row):
    b = bytes(row["text"], "utf-8") + TOOL_PREFIX + bytes(row["target"], "utf-8")
    return list(b) + [10, EOT]


def build_streams(path, seq_len, rng):
    rows = [json.loads(l) for l in open(path)]
    ids_pool = []
    for r in rows:
        ids_pool.append(enc(r))
    streams = []
    cur = [EOT]
    i = 0
    while True:
        if i >= len(ids_pool) and len(cur) > 1:
            if len(cur) < seq_len:
                cur = cur + [EOT] * (seq_len - len(cur))
            streams.append(cur[:seq_len])
            break
        ex = ids_pool[i]
        i += 1
        if len(cur) + len(ex) > seq_len:
            if len(cur) > 1:
                cur = cur + [EOT] * (seq_len - len(cur))
                streams.append(cur[:seq_len])
            cur = [EOT]
        cur = cur + ex
    return streams, rows


def decode_once(model, text, dev, pidx=None, max_new=200):
    """Inference decode: EOT + text + '\\ntool> ' -> greedy until EOT/\\n."""
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            ids = torch.tensor([prompt + out], device=dev, dtype=torch.long)
            logits, _ = model(ids, ids_cpu=ids.cpu(),
                              persistent_index=pidx)
            nxt = int(logits[0, -1].argmax())
            if nxt == EOT or nxt == 10:
                break
            if nxt >= 256:
                break
            out.append(nxt)
    return bytes(out).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v6_clean.pt")
    ap.add_argument("--out", default="/data/ornith-byte/rebar8_intent.pt")
    ap.add_argument("--data", default="/data/ornith-byte/intent")
    ap.add_argument("--use_index", action="store_true",
                    help="index-graft variant: live PersistentIndex during "
                         "training; its trained state ships with the ckpt")
    ap.add_argument("--window", type=int, default=128,
                    help="per-layer attention reach in bytes; 128 is the "
                         "shipped number and leaves every existing run "
                         "bit-identical, because 128 is also the default the "
                         "model already carries")
    ap.add_argument("--carry", type=int, default=0,
                    help="keys carried across tile joins; defaults to "
                         "--window, and must not be smaller than it or every "
                         "tile join is a discontinuity (see copy_train.py)")
    a = ap.parse_args()
    carry = a.carry or a.window
    if carry < a.window:
        ap.error("--carry %d is below --window %d: the carried keys are the "
                 "only route by which a byte reaches past its own tile, so a "
                 "smaller carry turns every tile join into a discontinuity"
                 % (carry, a.window))
    torch.manual_seed(a.seed)
    dev = "cuda"

    model, ck, kw, pidx = load_model(a.ckpt, dev, use_index=a.use_index)
    # The window is three names on the model: the mask reads each block's
    # window, the tile join reads win_kv, and carry mirrors it for the older
    # builders. Setting one and not the others widens the mask and then drops
    # the extra reach at the join, which reads as "the window did nothing".
    model.window = a.window
    model.carry = carry
    model.win_kv = carry
    for blk in model.blocks:
        blk.window = a.window
    if a.window != 128 or carry != 128:
        print("window: reach %d bytes, carry %d keys (default 128/128)"
              % (a.window, carry))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    tr_streams, _ = build_streams(a.data + "/train.jsonl", a.seq, None)
    va_rows = [json.loads(l) for l in open(a.data + "/val.jsonl")]
    print("train streams: %d (%d bytes), val rows: %d"
          % (len(tr_streams), len(tr_streams) * a.seq, len(va_rows)))

    def val_pass():
        """Val CE over packed single-example rows + exact-decode on a small
        sample. Full decode accuracy is measured once by eval_intent.py after
        training - the per-byte re-prefill decode is too slow to run over the
        whole val set on every checkpoint."""
        model.eval()
        ces, exact, n_ex = [], 0, 0
        with torch.no_grad():
            for r in va_rows[:100]:
                ids = torch.tensor([enc(r)], device=dev, dtype=torch.long)
                logits, _ = model(ids, ids_cpu=ids.cpu(),
                                  persistent_index=pidx)
                ce = F.cross_entropy(logits[0, :-1].reshape(-1, 260).float(),
                                     ids[0, 1:])
                ces.append(float(ce))
            for r in va_rows[:30]:
                got = decode_once(model, r["text"], dev, pidx)
                # canonical-only exact: trace targets ('... >> canonical')
                # and plain targets score the same contract - the replayed
                # proposal - so the metric is comparable across formats
                if " >> " in got:
                    got = got.rsplit(" >> ", 1)[1]
                tgt = (r["target"].rsplit(" >> ", 1)[1]
                       if " >> " in r["target"] else r["target"])
                if got.strip() == tgt.strip():
                    exact += 1
                n_ex += 1
        model.train()
        return sum(ces) / len(ces), exact / max(1, n_ex)

    ce0, ex0 = val_pass()
    print("step 0: val CE %.3f exact %.3f" % (ce0, ex0))
    t0 = time.time()
    order = torch.randperm(len(tr_streams)).tolist()
    ptr = 0
    for step in range(1, a.steps + 1):
        if ptr + a.batch > len(order):
            order = torch.randperm(len(tr_streams)).tolist()
            ptr = 0
        batch = torch.tensor([tr_streams[order[ptr + i]]
                              for i in range(a.batch)], device=dev,
                             dtype=torch.long)
        ptr += a.batch
        logits, _ = model(batch, ids_cpu=batch.cpu(), persistent_index=pidx)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                               batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print("step %d: loss %.4f (%.1fs)" % (step, float(loss),
                                                  time.time() - t0))
        if step % 400 == 0 or step == a.steps:
            ce, ex = val_pass()
            print("step %d: val CE %.3f exact %.3f"
                  % (step, ce, ex))
    save = {"model": model.state_dict(), "arm_kw": kw, "steps": a.steps,
            "base": a.ckpt}
    if a.use_index:
        save["index_state"] = {"table": pidx.table.detach().cpu(),
                               "seen": pidx.seen.detach().cpu()}
    torch.save(save, a.out)
    print("saved %s" % a.out)


if __name__ == "__main__":
    main()
