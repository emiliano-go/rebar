"""Pointer-head invariants on a tiny random-init model (no checkpoint).

The pointer mix (model/v6.py _ptr_block) makes three promises the 32k
rung leans on: probabilities are a proper distribution; the copy side
can only point strictly backwards (the mask) at the *next* byte of the
pointed-at position; and chunked training-time logits equal one full
forward. Each is checked against the arithmetic, not against a trained
checkpoint, so a regression fails here before it can be mistaken for
"the rung is just hard".
"""
import os
import sys

try:
    import torch
except Exception:
    print("PTRHEAD-SKIP: no torch in this interpreter")
    raise SystemExit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "training"))

import train_intent as T  # noqa: E402
from v6 import Rebar6  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def tiny():
    torch.manual_seed(3)
    m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
               pointer_head=1)
    T.set_geometry(m, 4096, carry=4096, tile=512, summary=0, pointer=1)
    m.eval()
    return m


m = tiny()
g = torch.Generator().manual_seed(5)
ids = torch.randint(0, 256, (1, 700), generator=g)
ids[0, 0] = 256

with torch.no_grad():
    lg = m(ids)[0]
    # forward returns log-probs of the mixture: rows are distributions
    s = lg.float().exp().sum(-1)
    gate("mixed rows sum to 1", bool(((s - 1).abs() < 1e-4).all()),
         float((s - 1).abs().max()))
    gate("no NaN/inf in mixed logits", bool(torch.isfinite(lg).all()))

    # chunked (training shape, tile-aligned) == full forward: chunking
    # detaches the carry for backward but must not change forward values.
    parts = T.chunked_logits(m, ids, 512, None)
    cdiff = (parts.float() - lg.float()).abs().max().item()
    gate("chunked_logits == full forward at tile-aligned chunk",
         parts.shape == lg.shape and cdiff < 1e-4, cdiff)

    # copy-only mode: force gate shut (bias -20 -> g~0) so logits are the
    # copy distribution; on a repeated pattern the copy side must be able
    # to put mass on the byte that followed the earlier occurrence.
    pat = b"the magic word is zephyrzx "
    seq = b"pack my box and " + pat + b"lots of filler bytes here " + pat
    toks = torch.tensor([[256] + list(seq)], dtype=torch.long)
    m2 = tiny()
    with torch.no_grad():
        m2.ptr_gate.bias.fill_(-20.0)
        out = m2(toks)[0]
    last = out[0, -1].float().exp()
    want = pat[len(pat) - 1]  # byte after 'zephyrzx ' first occurrence end
    gate("copy-only mode puts top mass on the repeated-pattern next byte",
         int(last.argmax()) == want or float(last[want]) > 0.5,
         (int(last.argmax()), want, float(last[want])))

    # mask: at position 1 there is exactly one legal past byte (pos 0);
    # copy mass must land on ids[1] (the byte after position 0), never
    # on a future byte.
    m3 = tiny()
    with torch.no_grad():
        m3.ptr_gate.bias.fill_(-20.0)
        two = torch.tensor([[256, ord('a'), ord('z')]])
        o2 = m3(two)[0]
    p1 = o2[0, 1].float().exp()
    gate("strict-past mask: position 1 copies only byte-after-pos0",
         float(p1[ord('a')]) > 0.99, float(p1[ord('a')]))

# auxiliary supervision (--ptr-aux-weight path): finite term, gradient
# reaches ptr_q, and no targets means no term -- the contract that keeps
# aux-off recipes bit-identical.
m4 = tiny()
m4.train()
aux = torch.full((1, 700), -1, dtype=torch.long)
aux[0, 100] = 40
aux[0, 101] = 41
m4.ptr_aux_full = aux
m4.ptr_aux_weight = 1.0
out4 = m4(ids)[0]
term = T.ptr_aux_term(m4)
gate("ptr aux term exists and is finite",
     term is not None and bool(torch.isfinite(term)), term)
if term is not None:
    term.backward()
    gq = m4.ptr_q.weight.grad
    gate("ptr aux gradient reaches ptr_q",
         gq is not None and float(gq.abs().sum()) > 0,
         None if gq is None else float(gq.abs().sum()))
m4.ptr_aux_full = torch.full((1, 700), -1, dtype=torch.long)
_ = m4(ids)[0]
gate("no aux targets -> no aux term",
     T.ptr_aux_term(m4) is None or float(m4._ptr_aux_cnt) == 0.0,
     None if getattr(m4, "_ptr_aux_cnt", None) is None else float(m4._ptr_aux_cnt))

print("FAILURES: %d" % len(FAILS) if FAILS else "PTRHEAD-OK")
sys.exit(1 if FAILS else 0)
