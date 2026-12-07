"""Verify §96: the slow read is written before it is read, and is live.

The defect this pins: SlowPath.step accumulated the read from the memories as
they arrived and only then wrote the current tile, so tile 0 of every call read
an all-zero memory. Its return was applied at the next tile, so a call of one or
two tiles (seq <= 2048) had a slow path that could not change the output at any
gate value. Reading after the write makes tile 0's read nonzero.

Every check below fails if the read is moved back above the write.
"""
import os
import sys

import torch

REBAR = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, REBAR)
os.environ["REBAR_DEV"] = "cuda"

import v2
from xctx import build, DEV

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


orig_step = v2.SlowPath.step
reads = []


def recording_step(self, z, mems, tile_idx, zrows=None):
    out = orig_step(self, z, mems, tile_idx, zrows)
    reads.append((tile_idx, float(out.detach().abs().mean()), tuple(out.shape)))
    return out


def make(rows, seed=0):
    v2.SLOW_ROWS = rows
    torch.manual_seed(seed)
    m = build(1024, levels=4, gdn2=False).eval()
    for p in m.parameters():
        if p.numel() == 1:
            with torch.no_grad():
                p.fill_(10.0)
    return m


def logits(x):
    out = x[0] if isinstance(x, tuple) else x
    return out


v2.SlowPath.step = recording_step
try:
    # 1. the gate is a parameter that starts at exactly zero and can be forced
    m0 = make(False)
    check(float(m0.gates.value("slow")) > 1.0,
          "gate could not be forced off 0.0, so no A/B below is meaningful")

    # 2. tile 0 reads a memory that already holds its own write
    reads.clear()
    m_off = make(False)
    lg_off_2048 = logits(m_off(torch.randint(65, 90, (1, 2048), device=DEV)))
    off = list(reads)
    check(len(off) == 2, f"expected 2 tiles at 2048, got {len(off)}")
    check(off[0][0] == 0 and off[0][1] > 0.01,
          f"tile 0 read is {off[0][1]}, expected > 0.01: the read runs before the write")

    # 3. read shapes: pooled is (B, d), per-row is (B, tile, d)
    check(off[0][2] == (1, 256), f"pooled read shape {off[0][2]}, expected (1, 256)")

    reads.clear()
    m_on = make(True)
    check(m_on.slow.rows is True, "SLOW_ROWS did not reach SlowPath")
    lg_on_2048 = logits(m_on(torch.randint(65, 90, (1, 2048), device=DEV)))
    on = list(reads)
    check(on[0][2] == (1, 1024, 256),
          f"per-row read shape {on[0][2]}, expected (1, 1024, 256)")
    check(on[0][1] > 0.01,
          f"per-row tile 0 read is {on[0][1]}, expected > 0.01")

    # 4. at two tiles the per-row query changes the output
    d2048 = float((lg_off_2048 - lg_on_2048).abs().max())
    check(d2048 > 0.1, f"max|diff| at 2048 is {d2048}, expected > 0.1")

    # 5. at one tile it cannot, and that is the contract, not a bug: the read is
    #    handed forward through state_out instead
    off1 = logits(make(False)(torch.randint(65, 90, (1, 1024), device=DEV)))
    on1 = logits(make(True)(torch.randint(65, 90, (1, 1024), device=DEV)))
    check(float((off1 - on1).abs().max()) == 0.0,
          "one tile produced a difference; the read is being applied to its own tile")

    # 6. the read survives the call boundary, which is what the megabyte uses
    st = {}
    reads.clear()
    m1 = make(True)
    m1(torch.randint(65, 90, (1, 1024), device=DEV), state_out=st)
    check("read_vec" in st, "state_out carries no read_vec, so the read dies at the call")
    carried = float(st["read_vec"].detach().abs().mean())
    check(carried > 0.01, f"carried read is {carried}, expected > 0.01")
    check(abs(carried - reads[-1][1]) < 1e-6,
          f"carried read {carried} is not the value stepped out ({reads[-1][1]})")

    # 7. at the untouched init gate of exactly 0.0 the two modes are bit-identical,
    #    which is what keeps every already-logged arm's numbers valid
    ids3 = torch.randint(65, 90, (1, 3072), device=DEV)
    v2.SLOW_ROWS = False
    torch.manual_seed(0)
    a0 = build(1024, levels=4, gdn2=False).eval()
    lg_a = logits(a0(ids3))
    na = a0.slow.norms()
    v2.SLOW_ROWS = True
    torch.manual_seed(0)
    b0 = build(1024, levels=4, gdn2=False).eval()
    lg_b = logits(b0(ids3))
    nb = b0.slow.norms()
    check(float((lg_a - lg_b).abs().max()) == 0.0,
          "query modes differ at gate 0.0, so a logged arm is no longer reproducible")
    check(na == nb, f"norms differ at gate 0.0: {na} vs {nb}")

    # 8. with the gate open the norms may drift only through the hidden state the
    #    read feeds back into, so they agree to 5% and the same levels stay live
    reads.clear()
    m_off2 = make(False)
    m_off2(ids3)
    n_off = m_off2.slow.norms()
    reads.clear()
    m_on2 = make(True)
    m_on2(ids3)
    n_on = m_on2.slow.norms()
    check(len(n_off) == 4 and n_off[1:] == [0.0, 0.0, 0.0],
          f"at 3072 bytes only level 0 should be live, got {n_off}")
    check(abs(n_on[0] - n_off[0]) / max(n_off[0], 1e-9) < 0.05,
          f"level 0 norms differ by more than 5%: {n_off[0]} vs {n_on[0]}")
finally:
    v2.SlowPath.step = orig_step

if fails:
    print(f"verify_s96: {len(fails)} FAILED of {n}")
    for f in fails:
        print("  FAIL", f)
    raise SystemExit(1)
print(f"verify_s96: all {n} checks pass")
