"""Differential gate at the 32k geometry: SlowStepper == forward, pointer on.

stepper_window_test proves the carry derivation on a stub at windows
128/512. The 32k rung adds three things that stub never exercised together:
tile=512 supertile joins at window=carry=32768, the pointer head's
_hist carry across tiles, and chunked prefill longer than one tile.
This suite runs a tiny random-init Rebar6 at that exact geometry over a
shorter-than-window sequence (the arithmetic is window-size independent
once the joins fire) and requires bit-close logits and identical greedy
continuations between the stepper and the plain forward.
"""
import os
import sys

try:
    import torch
except Exception:
    print("STEPPER32K-SKIP: no torch in this interpreter")
    raise SystemExit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "organ"))

from kvcache import SlowStepper  # noqa: E402
import train_intent as T  # noqa: E402
from v6 import Rebar6  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


torch.manual_seed(7)
m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
           pointer_head=1)
T.set_geometry(m, 32768, carry=32768, tile=512, summary=0, pointer=1)
m.eval()

g = torch.Generator().manual_seed(11)
ids = torch.randint(0, 256, (1, 2500), generator=g)
ids[0, 0] = 256

with torch.no_grad():
    full = m(ids)[0]
    _hist_after_full = getattr(m, "_ptr_hist", []) or []
    st = SlowStepper(m, window=32768, band=64)
    lg = st.chunk(ids)
    # stepper serves the prompt then predicts; compare every position
    # after the first tile boundary (inside-tile rows are the forward).
    diff = (lg[:, 512:].float() - full[:, 512:].float()).abs().max().item()
    gate("stepper logits match forward past the first tile join (32k geom)",
         diff < 1e-4, diff)
    # greedy continuation identical for 32 bytes
    seq_full, seq_step = ids.clone(), ids.clone()
    lg_f = full[:, -1:]
    ok = True
    for _ in range(32):
        b_f = int(lg_f[0, -1].argmax())
        b_s = int(lg[0, -1].argmax())
        if b_f != b_s:
            ok = False
            break
        seq_full = torch.cat([seq_full, torch.tensor([[b_f]])], dim=1)
        lg_f = m(seq_full)[0]
        lg = st.byte(torch.tensor([[b_s]]))
    gate("greedy continuations identical for 32 bytes", ok)
    gate("pointer history holds every position after one forward",
         sum(h[1].shape[1] for h in _hist_after_full) >= 2500,
         [(h[0].shape[1], h[1].shape[1]) for h in _hist_after_full][:4])

print("FAILURES: %d" % len(FAILS) if FAILS else "STEPPER32K-OK")
sys.exit(1 if FAILS else 0)
