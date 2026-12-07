"""Does any organ carry a summary across a tile join?

The graph's own attention cannot reach past the carried 128 keys, and the
report measures exactly zero influence at 1,280 bytes and beyond. So if a byte
planted in the first tile changes the readout several tiles later, the change
did not travel through attention -- it travelled through an organ. This asks
which organ, and how far, instead of assuming.

Three configurations, same weights, same stream:

  full      slow path + persistent index   (what the v7 arm ships)
  slow      slow path only                 (recurrent delta-rule memory)
  neither   neither                        (the reach of attention alone)

A perturbation at 64 bytes is the positive control. It sits inside the local
window, so it MUST move the readout; if it does not, the instrument is broken
and every zero below is meaningless. Distances past 1,280 are the question.

The slow path is a delta rule with no decay, so its own source notes that the
read accumulates without bound and the tanh read saturates. `norms` is printed
per level for that reason: a summary that survives 64 writes and one that has
been washed out both show up here before they show up as a retrieval number.
"""

import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
from rebarloop_fast import load_model  # noqa: E402
from v6 import PersistentIndex        # noqa: E402

DEV = "cuda"
ALPHA = [b for b in range(33, 127) if b not in (34, 39, 92)]
DISTANCES = [64, 1024, 4096, 65536]
PERTURB_AT = 8


def stream_of(n, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(ALPHA), (n,), generator=g)
    return [ALPHA[int(i)] for i in idx]


@torch.no_grad()
def readout(model, stream, make_pi=None):
    # A FRESH index per call. Reusing one across the two runs would let the
    # second run retrieve the first run's summaries -- identical 8-grams, one
    # byte apart -- which measures cross-stream memory, not a summary carried
    # inside one stream. That contaminated this arm on the first run.
    pi = make_pi() if make_pi else None
    ids = torch.tensor([stream], dtype=torch.long, device=DEV)
    lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pi)
    return lg[0, len(stream) - 1].float()


def arms():
    """Same weights under each organ configuration, built fresh each time."""
    for name in ("full", "slow", "neither"):
        m = load_model("/data/ornith-byte/rebar8_v7.pt")
        if name == "slow":
            m.use_index = False
        elif name == "neither":
            m.use_index = False
            m.slow = None
        yield name, m


def main():
    for D in DISTANCES:
        n = D + 1 + PERTURB_AT
        base = stream_of(n, 1234 + D)
        pert = list(base)
        # one byte, one tile, one join away from the query
        pert[PERTURB_AT] = ALPHA[(ALPHA.index(base[PERTURB_AT]) + 1)
                                 % len(ALPHA)]
        for name, m in arms():
            mk = None
            if name == "full":
                mk = lambda m=m: PersistentIndex(table_bits=18, d=m.d,
                                                 device=DEV)  # noqa: E731
            a = readout(m, base, mk)
            b = readout(m, pert, mk)
            d = (a - b).abs().max().item()
            same = int(a.argmax()) == int(b.argmax())
            extra = ""
            if m.slow is not None:
                extra = f" norms={m.slow.norms()}"
            print(f"D={D:<6} arm={name:<8} max|dlogit|={d:.3e} "
                  f"argmax_same={same}{extra}", flush=True)
            del a, b, m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
