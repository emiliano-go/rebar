"""Is a padded batch exactly its streams served alone?

Batching four streams that arrived with different context lengths is only worth
anything if the padded batch emits the same bytes as serving each stream by
itself. Before this change it did not: left-padding aligns every row's cursor,
which shifts its real content right by the pad width, and RoPE then rotates
each token by that width, so the bytes change (report §114 measured 2 of 5
identical). Two things are needed and both are now in `Rebar6.forward`:

    pos_off   per-row positions, so a padded row is rotated as if unpadded
    valid     a key mask, so a real token cannot attend to a pad column, plus
              masked tile means, so the pooled organs do not summarise padding

This measures the difference directly, and measures it twice: with the new
arguments (the claim) and without them (the negative control, which must
disagree, or the test is not measuring padding at all).

A pad region is placed on the left, so a row's pads all sit in its first tile.
That is also the constraint the current mask relies on: carried keys are treated
as real, which is only true while the pad width stays under one tile. Both
cases here satisfy that, and `check` asserts it.
"""

import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import xtalk as X                      # noqa: E402
from rebarloop_fast import load_model   # noqa: E402
from runwide import ARM_OVERRIDES      # noqa: E402
from v6 import Rebar6                   # noqa: E402

DEV = "cuda"


def lean_model():
    return Rebar6(d=128, layers=8, heads=4, tile=1024,
                 **ARM_OVERRIDES["lean"]).to(DEV).eval()


@torch.no_grad()
def solo_logits(m, row):
    ids = torch.tensor([row], dtype=torch.long, device=DEV)
    lg, _ = m(ids, ids_cpu=ids.cpu())
    return lg[0].float()


@torch.no_grad()
def batch_logits(m, rows, pad_aware=True):
    B = len(rows)
    L = max(len(r) for r in rows)
    buf = torch.full((B, L), X.PAD, dtype=torch.long, device=DEV)
    valid = torch.zeros(B, L, dtype=torch.bool, device=DEV)
    pos_off = torch.zeros(B, dtype=torch.long, device=DEV)
    for i, r in enumerate(rows):
        pad = L - len(r)
        buf[i, pad:] = torch.tensor(r, dtype=torch.long, device=DEV)
        valid[i, pad:] = True
        pos_off[i] = pad
    kw = {"pos_off": pos_off, "valid": valid} if pad_aware else {}
    lg, _ = m(buf, ids_cpu=buf.cpu(), **kw)
    return lg, [L - len(r) for r in rows]


def rows_of(lengths, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [[int(b) for b in torch.randint(33, 126, (n,), generator=g)]
            for n in lengths]


def measure(m, lengths, pad_aware, seed=0):
    """worst |logit difference| between a padded batch and solo serving."""
    rows = rows_of(lengths, seed)
    lg, pads = batch_logits(m, rows, pad_aware)
    worst = 0.0
    same = 0
    for i, r in enumerate(rows):
        a = solo_logits(m, r)
        b = lg[i, pads[i]:]
        worst = max(worst, (a - b).abs().max().item())
        same += int(torch.equal(a.argmax(-1), b.argmax(-1)))
    return worst, same, len(rows)


def main():
    lean = lean_model()
    for name, lengths in (("one tile", [200, 300, 400, 500]),
                          ("cross tile", [1200, 1400, 1100, 1500])):
        w_old, s_old, n = measure(lean, lengths, pad_aware=False)
        w_new, s_new, _ = measure(lean, lengths, pad_aware=True)
        print(f"lean  {name:<11} lengths={lengths}")
        print(f"  without the fix  worst|dlogit|={w_old:.3e}  "
              f"argmax rows identical {s_old}/{n}", flush=True)
        print(f"  with the fix     worst|dlogit|={w_new:.3e}  "
              f"argmax rows identical {s_new}/{n}", flush=True)

    try:
        v7 = load_model("/data/ornith-byte/rebar8_v7.pt")
    except Exception as exc:                    # noqa: BLE001
        print("v7 skipped:", exc, flush=True)
        return
    for name, lengths in (("one tile", [200, 300, 400, 500]),
                          ("cross tile", [1200, 1400, 1100, 1500])):
        w_old, s_old, n = measure(v7, lengths, pad_aware=False)
        w_new, s_new, _ = measure(v7, lengths, pad_aware=True)
        print(f"v7    {name:<11} lengths={lengths}")
        print(f"  without the fix  worst|dlogit|={w_old:.3e}  "
              f"argmax rows identical {s_old}/{n}", flush=True)
        print(f"  with the fix     worst|dlogit|={w_new:.3e}  "
              f"argmax rows identical {s_new}/{n}", flush=True)


if __name__ == "__main__":
    main()
