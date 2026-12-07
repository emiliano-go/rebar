"""Teach the model to copy a span from its own window.

Measured problem (kvsplice2.py, 02/12/26): with the index off, a six-digit code
placed 0, 8, 16, 40, 120 or 400 bytes before an identical cue is copied
**0.000** of the time and the model emits six spaces. Thirty bytes is inside any
attention band, so this is not reach, distance or bandwidth: there is no copy or
induction circuit at all. Every plan that assumed the model would use what
retrieval hands it was built on that assumption being true.

The task taught here is the smallest one that requires an induction circuit:

    <preface> <cue><code>. <filler, decoys> <cue>            -> predict <code>

Decoys matter. The filler contains OTHER "<cue><other code>" sentences, so a
model that learns "emit the most recent digit run" scores zero. It has to match
the name in the cue against the earlier occurrence and copy what followed it.
Distance (0-200 filler bytes) and decoy count vary per sample.

Replay: a fraction of batches is ordinary next-byte loss on the same corpus the
model was trained on, so the copy circuit is not bought with the language model.

    python copy_train.py                    # train, save, report
    python copy_train.py --steps 1200       # longer run
"""
import argparse
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q                     # noqa: E402  (corpus loader)
from rebarloop_fast import load_model     # noqa: E402

PAD = 32
TEMPLATES = [
    b"The calibration token for %s is ",
    b"The access code for %s is ",
    b"The account number for %s is ",
    b"The verification key for %s is ",
    b"The serial number for %s is ",
    b"The passphrase for %s is ",
    b"The unlock code for %s is ",
    b"The credential for %s is ",
]
# Names are random letters, never the bench's own name list, so a high score is
# generalisation and not a memorised vocabulary.
LETTERS = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def make_name(rng: torch.Generator, n: int = 8) -> bytes:
    idx = torch.randint(0, len(LETTERS), (n,), generator=rng).tolist()
    return bytes(LETTERS[i] for i in idx)


def make_code(rng: torch.Generator) -> bytes:
    d = torch.randint(0, 10, (6,), generator=rng).tolist()
    return bytes(48 + x for x in d)


def make_sample(rng, corpus: bytes, T: int, max_filler: int, decoy_max: int = 2):
    """One left-padded training row plus the mask over the six answer bytes."""
    name = make_name(rng)
    if torch.rand(1, generator=rng).item() < 0.5:
        name += b"-%d" % int(torch.randint(0, 40, (1,), generator=rng))
    code = make_code(rng)
    tpl = TEMPLATES[int(torch.randint(0, len(TEMPLATES), (1,), generator=rng))]

    def cue(nm):
        return tpl.replace(b"%s", nm)

    # preface: ordinary prose so the row looks like text, not a synthetic task
    plen = int(torch.randint(120, 640, (1,), generator=rng))
    p0 = int(torch.randint(0, len(corpus) - plen - 400, (1,), generator=rng))
    preface = corpus[p0:p0 + plen].replace(b"\x00", b" ")

    first = cue(name) + code + b".\n"

    # filler with decoys that look exactly like the answer
    flen = int(torch.randint(0, max_filler, (1,), generator=rng))
    f0 = int(torch.randint(0, len(corpus) - flen - 400, (1,), generator=rng))
    filler = corpus[f0:f0 + flen].replace(b"\x00", b" ")
    ndec = int(torch.randint(0, decoy_max + 1, (1,), generator=rng))
    decoys = b""
    for _ in range(ndec):
        other = make_name(rng, int(torch.randint(5, 10, (1,), generator=rng)))
        decoys += b"\n" + cue(other) + make_code(rng) + b".\n"

    seq = preface + b"\n" + first + filler + decoys + b"\n" + cue(name) + code
    seq = seq[-T:]
    if len(seq) < T:
        seq = b" " * (T - len(seq)) + seq

    ids = torch.tensor([[b if b < 260 else PAD for b in seq]], dtype=torch.long)
    # position of the first answer byte
    p = len(seq) - 6
    mask = torch.zeros(T, dtype=torch.bool)
    for j in range(6):
        # position t predicts byte t+1, so the byte at p+j is predicted at p+j-1
        if 0 <= p + j - 1 < T - 1:
            mask[p + j - 1] = True
    return ids, mask


def batch(rng, corpus, n, T, max_filler, decoy_max=2):
    rows, masks = [], []
    for _ in range(n):
        ids, m = make_sample(rng, corpus, T, max_filler, decoy_max)
        rows.append(ids)
        masks.append(m)
    return torch.cat(rows, 0), torch.stack(masks, 0)


def copy_ce(model, ids, mask):
    logits, _ = model(ids, ids_cpu=ids.cpu())
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    tgt = ids[:, 1:]
    nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    m = mask[:, :-1]
    return (nll * m).sum() / m.sum().clamp(min=1)


def text_ce(model, ids):
    logits, _ = model(ids, ids_cpu=ids.cpu())
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                           ids[:, 1:].reshape(-1))


@torch.no_grad()
def evaluate(model, rng, corpus, T, max_filler, n=64, text=None):
    model.eval()
    ids, mask = batch(rng, corpus, n, T, max_filler)
    ids = ids.to(next(model.parameters()).device)
    mask = mask.to(ids.device)
    # greedy copy of six bytes at the masked positions
    outs = []
    cur = ids.clone()
    # Every row ends at the last answer byte, so the slot that predicts the
    # NEXT answer byte is constant: each shift moves the answers one place left
    # and appends the byte just emitted.
    base = int(mask[0].float().nonzero()[0][0])
    for j in range(6):
        logits, _ = model(cur, ids_cpu=cur.cpu())
        nxt = logits[:, base].argmax(-1)
        outs.append(nxt)
        # append by shifting: keep the row ending at the current answer byte
        cur = torch.cat([cur[:, 1:],
                         torch.where(nxt < 260, nxt, torch.full_like(nxt, PAD))[:, None]],
                        dim=1)
    got = torch.stack(outs, -1)
    want = ids[:, -6:]
    exact = float((got == want).all(-1).float().mean())
    res = {"copy_exact": exact,
           "copy_ce": float(copy_ce(model, ids, mask))}
    if text is not None:
        res["text_ce"] = float(text_ce(model, text))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win_kv", type=int, default=0,
                    help="cross-tile carry; must be >= window or the model has a discontinuity at every tile join")
    ap.add_argument("--window", type=int, default=0,
                    help="per-layer attention window; 0 keeps the checkpoint's 128. Mask-only, so a resume is safe")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--replay", type=float, default=0.25,
                    help="fraction of batches spent on ordinary text loss")
    ap.add_argument("--max_filler", type=int, default=400)
    ap.add_argument("--filler_lo", type=int, default=-1,
                    help="when >= 0, disable the ramp and draw every sample gap "
                         "uniformly from [0, max_filler): a mixture of short and long "
                         "in every batch, so extending the band cannot unlearn the "
                         "short distances")
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/ro_next2_fixed.pt")
    ap.add_argument("--out", default="/data/ornith-byte/runs/copy_ft.pt")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--resume", default=None,
                    help="start from an existing copy-trained checkpoint")
    ap.add_argument("--eval_every", type=int, default=100)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    dev = torch.device("cuda")
    _src = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = load_model(a.resume or a.ckpt)
    if a.window > 0:
        for blk in model.blocks:
            blk.window = a.window
        if a.win_kv > 0:
            model.win_kv = a.win_kv
        print(json.dumps({"stage": "windows", "per_layer": a.window,
                          "carry": int(getattr(model, "win_kv", 128))}), flush=True)
        print(json.dumps({"stage": "window", "per_layer": a.window}), flush=True)
    model.to(dev).train()
    corpus = Q.corpus(2 ** 20 + 8192)
    # a fixed text slice for the retention number, and a fixed eval seed
    text = torch.as_tensor(
        [[b if b < 260 else PAD for b in corpus[:a.seq]]], dtype=torch.long).to(dev)
    ev_rng = torch.Generator().manual_seed(999)
    fixed_eval = batch(ev_rng, corpus, 64, a.seq, a.max_filler)

    before = evaluate(model, torch.Generator().manual_seed(999), corpus, a.seq,
                      a.max_filler, text=text)
    print(json.dumps({"stage": "before", **before}), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.15)
    t0 = time.perf_counter()
    best = -1.0
    for step in range(1, a.steps + 1):
        if torch.rand(1, generator=rng).item() < a.replay:
            p0 = int(torch.randint(0, len(corpus) - a.seq - 8, (1,), generator=rng))
            bud = torch.as_tensor(
                [[b if b < 260 else PAD for b in corpus[p0:p0 + a.seq]]],
                dtype=torch.long).to(dev)
            loss = 0.3 * text_ce(model, bud)
        else:
            # curriculum: near answers with at most one decoy first, then the
            # full distance and decoy load. The circuit has to exist before it
            # can be asked for anything hard.
            prog = step / a.steps
            # The ramp starts at 24 bytes and only reaches max_filler at the end,
            # so a long eval set is scored against a model that has barely seen long
            # gaps. With --filler_lo the ramp is off and every batch draws gaps
            # uniformly from the whole range: a mixture, not a schedule.
            mf = (a.max_filler if a.filler_lo >= 0
                  else int(24 + (a.max_filler - 24) * prog))
            dm = 0 if prog < 0.15 else (1 if prog < 0.45 else 2)
            ids, mask = batch(rng, corpus, a.batch, a.seq, mf, dm)
            ids, mask = ids.to(dev), mask.to(dev)
            loss = copy_ce(model, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, torch.Generator().manual_seed(999), corpus,
                          a.seq, a.max_filler, text=text)
            model.train()
            el = time.perf_counter() - t0
            per = el / step
            print(json.dumps({"step": step, "loss": round(float(loss), 4),
                              "s": round(el, 1),
                              "eta_s": round(per * (a.steps - step), 0),
                              **{k: round(v, 4) for k, v in ev.items()}}),
                  flush=True)
            if ev["copy_exact"] > best:
                best = ev["copy_exact"]
                # Carry the SOURCE checkpoint's architecture metadata forward
                # verbatim. Hand-writing it collides with what the loader passes
                # ("multiple values for keyword 'd'"), and emptying it makes
                # load_state_dict fail because the arms are what build the
                # differently-shaped modules. Copy, do not invent.
                torch.save({"model": model.state_dict(),
                            "arch": _src.get("arch", "Rebar7"),
                            "arm_kw": _src.get("arm_kw"),
                            "overrides": _src.get("overrides"),
                            "gates": _src.get("gates"),
                            "copy_exact": best, "step": step}, a.out)
    print(json.dumps({"stage": "done", "best_copy_exact": best, "out": a.out,
                      "steps": a.steps}), flush=True)


if __name__ == "__main__":
    main()
