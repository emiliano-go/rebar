"""The invariants xthink2's comparison rests on. Run on CPU, ~20 s.

1. The hops corpus is what it says: for k=1..6 the answer is re-derived by a
   second loop, no example has its answer in the prompt, and every example at a
   fixed depth has the same layout, so one answer offset serves the batch.
2. Zero-initialised latent thoughts are free at K=0: the latent model and the
   static model, same seed, must produce identical logits with no thought. If
   this fails, "latent beats static" could be an initialisation difference.
3. The pause arm at zero fillers is the static arm: same bytes, same weights,
   identical logits.
4. emb_override is a no-op when it equals the embedding lookup, so the v6 change
   cannot move any existing arm.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from xthink2 import (FILL, SYM, build, logits_of, hops_one, example_fixed,
                     hidden_tap, run_latent, recur_pass_logits, NSYM)  # noqa: E402

checks = 0
seq = 128


def check(cond, msg):
    global checks
    checks += 1
    assert cond, msg


# 1. corpus
rng = np.random.default_rng(0)
for k in range(1, 7):
    aps = set()
    for _ in range(200):
        txt, ap, pp, meta = hops_one(k, rng)
        aps.add(ap)
        table = txt[txt.index(b"T ") + 2: txt.index(b"\nQ\n")]
        check(len(table) == NSYM, f"table is {len(table)} bytes at k={k}")
        x0 = int(txt.split(b"X ")[1].split(b"\n")[0])
        v = x0
        for _ in range(k):
            v = SYM.index(table[v])
        check(txt[ap:ap + 1] == bytes([SYM[v]]), f"answer wrong at k={k}")
        check(not (k and v == x0), f"copyable example at k={k}")
        check(txt[pp:pp + len(b"Q\nANS ")] == b"Q\nANS ",
              "pause fallback: fillers would land after the answer")
    check(len(aps) == 1, f"ragged answer offsets at k={k}: {sorted(aps)}")

# 2-4. the model-side invariants
ids_np = np.random.default_rng(1)
txt, ap, pp, _meta = hops_one(4, ids_np)
buf = torch.full((2, seq), 257, dtype=torch.long)
t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
buf[0, :len(t)] = t
buf[1, :len(t)] = t

torch.manual_seed(0)
static = build("hops", seq, "static")
torch.manual_seed(0)
latent = build("hops", seq, "latent")
check(latent.latent_proj.weight.abs().sum() == 0, "latent projection is not zero-initialised")

lg_s = logits_of(static, buf)
tap = hidden_tap(latent)
lg_l, fpasses = run_latent(latent, buf, pp, 0, tap)
tap["h"]  # noqa: B018  (breakpoint for the shape assertion below)
check(fpasses == 1, "zero thoughts did not cost exactly one forward")
check(torch.equal(lg_s, lg_l), "K=0 latent differs from static at the same weights")

# a thought must not be free once it exists
lg_l1, fp1 = run_latent(latent, buf, pp, 1, tap)
check(fp1 == 2, "one thought cost the wrong number of forwards")
check(not torch.equal(lg_s, lg_l1), "one zero thought left the logits unchanged")

# 4. emb_override is a no-op on the lookup
lg_e = logits_of(static, buf, static.emb(buf))
check(torch.equal(lg_s, lg_e), "emb_override changed the default path")
check(static.n_passes == 1 and latent.n_passes == 1, "n_passes default moved")

# the pause arm at zero fillers is the static bytes
a = example_fixed("hops", 3, np.random.default_rng(2), 0, 0, "static")
b = example_fixed("hops", 3, np.random.default_rng(2), 0, 0, "pause")
check(a[0] == b[0] and a[1] == b[1], "pause at zero fillers changed the bytes")
c = example_fixed("hops", 3, np.random.default_rng(2), 0, 2, "pause")
check(len(c[0]) == len(a[0]) + 2 and c[1] == a[1] + 2, "fillers shifted the wrong field")
check(c[0][c[2]:c[2] + 2] == FILL * 2, "fillers landed before the question")

# 5. deep supervision: one readout per pass, and the last is the honest forward
one = recur_pass_logits(static, buf, 1)
check(len(one) == 1 and torch.equal(one[0], lg_s), "1-pass deep readout is not the plain forward")
three = recur_pass_logits(static, buf, 3)
check(len(three) == 3, f"3 passes produced {len(three)} readouts")
static.n_passes = 3
ref = logits_of(static, buf)
static.n_passes = 1
check(torch.equal(three[0], ref), "deep readout changed the final logits")
check(static.n_passes == 1, "deep supervision left n_passes set")
check(len({tuple(t.detach().flatten()[:4].tolist()) for t in three}) == 3,
      "passes produced identical readouts: the loop is not recurring")

print(f"OK {checks} checks")
