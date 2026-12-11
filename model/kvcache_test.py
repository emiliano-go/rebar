"""The steppers must be exact where they are used and must refuse where they are not.

`model/kvcache.py` ships three decode paths. The decoder runs `SlowStepper` on a
checkpoint with the tile-keyed grafts, and `Compiled` is the lean, traced one. Until
09/12/26 nothing in this repo instantiated `Compiled` at all and its docstring quoted
a speed against an equality harness (`bench_cached.py`) that is not in this tree, so
both halves of its claim were unmeasured. Measuring them found the constructor raising
TypeError on every call - the required `keep` check compared the None parameter rather
than the width `__init__` had just resolved - and, once that was fixed, the class
answering logits 12.8 nats away from a full forward on the audit checkpoint instead of
refusing: it is the lean assembly and does not carry slow, pool or zp_w.

So these gates hold the pair apart: the stepper the decoder actually runs is exact
against a full forward, and the fast one refuses a checkpoint it cannot carry rather
than answering. A speed-up that only exists on the wrong checkpoint is worse than no
speed-up, because it looks like one.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tool_system"))

FAILS = []
SEEN = []


def gate(name, ok, detail=""):
    SEEN.append(name)
    if not ok:
        FAILS.append(name)
    print("%-58s %s %s" % (name, "ok" if ok else "FAIL", detail if not ok else ""))


def main():
    try:
        import torch
        from intent_decoder import _load
        from model.kvcache import Compiled, SlowStepper, Stepper
    except Exception as e:  # a suite run without torch still reports, not crashes
        print("kv_cache: skipped, %s: %s" % (type(e).__name__, e))
        return 0
    try:
        m, _t, _pidx, _base = _load()
    except Exception as e:
        print("kv_cache: skipped, no usable checkpoint: %s: %s" % (type(e).__name__, e))
        return 0

    ids = torch.arange(512, dtype=torch.long).remainder(251).unsqueeze(0) + 1

    def last_diff(model, stepper):
        """How far a stepper is from that model's own forward.

        The reference has to come from the model the stepper is stepping. A
        graft-free stepper measured against a grafted model is out by the graft -
        12.8 nats here - which is indistinguishable from a broken stepper, and was
        how the first draft of this file managed to fail the exact one.
        """
        with torch.no_grad():
            ref, _ = model(ids, ids_cpu=ids)
            got = stepper(model).chunk(ids)
        return (got[0, -1] - ref[0, -1]).abs().max().item()

    grafted = (getattr(m, "slow", None) is not None
               or getattr(m, "pool", None) is not None
               or getattr(m, "zp_w", None) is not None)

    if grafted:
        d = last_diff(m, SlowStepper)
        gate("the stepper the decoder runs is exact against a full forward",
             d == 0.0, d)
        try:
            Compiled(m)
            refused = ""
        except NotImplementedError as e:
            refused = str(e)
        gate("the lean stepper refuses a checkpoint with the grafts",
             "slow" in refused and "pool" in refused and "zp_w" in refused, refused)
    else:
        gate("a lean checkpoint needs no refusal", last_diff(m, SlowStepper) == 0.0)

    # The equality claim for the fast path, on the same weights with the grafts
    # stripped: this is what "exact" means for it, and it is float reassociation
    # from tracing rather than a different function, so it is bounded not zero.
    lean = m
    lean.slow = lean.pool = lean.zp_w = None
    # truly lean: exact blocks read the bank, and the plain stepper does
    # not carry it - strip exact too, or the comparison is vacuous
    # (both sides skipped the bank before the has_bank need_z fix)
    for _b in lean.blocks:
        _b.exact = False
    d = last_diff(lean, Stepper)
    gate("the untraced stepper is exact on the lean assembly", d == 0.0, d)
    d = last_diff(lean, Compiled)
    gate("the traced stepper agrees with it to float noise", d < 1e-4, d)

    # the plain stepper refuses an assembly whose exact blocks read a bank
    _banky = m
    try:
        Stepper(_banky)
        _refused = ""
    except NotImplementedError as _e:
        _refused = str(_e)
    gate("the plain stepper refuses a bank-reading assembly",
         "bank" in _refused, _refused)

    # The constructor bug: the keep check compared a None parameter, so it raised
    # TypeError before it could ever raise its own ValueError.
    try:
        Compiled(lean, keep=8)
        why = "built a carry too small for its window"
    except ValueError as e:
        why = str(e)
    except Exception as e:
        why = "%s: %s" % (type(e).__name__, e)
    gate("a carry too small for the window is refused as a carry",
         "cannot hold" in why, why)

    print("\n%d gates, %d failed" % (len(SEEN), len(FAILS)))
    if FAILS:
        print("KV-CACHE-FAIL")
        return 1
    print("KV-CACHE-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
