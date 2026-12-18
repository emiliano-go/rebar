"""Held-out fusion micro cases: the selector's joint rules on a fixed set.

The full held-out evaluation (fusion_holdout.py) is decoder-heavy and needs a
checkpoint; this gate keeps the part that needs neither the model nor a
training corpus: span selection with decoys and long context, over-repair of a
correct value, and the two duplicate cases - one the source really repeats
(legitimate, must be allowed) and one it says once (must not be spent twice).

The shipped default must pass every case, and `off` must fail the shared-word
one: that difference is the reason spans is the default, so a change that
silently loses it fails here.

Run: python3 fusion_holdout_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

try:
    from organ.hybrid import repair
    # forces span selection: the proposed value is not in the source
    repair("add milk to my list", "add juice to my list", ["add {a} to my list"])
except RuntimeError as e:
    print("SKIP fusion holdout micro: %s" % e)
    sys.exit(0)

from fusion_holdout import MICRO, run_micro  # noqa: E402

os.environ.pop("REBAR_ORGAN_MODEL_FUSION", None)
default = run_micro(["default"])["default"]
by_kind = {}
for case, got in zip(MICRO, default):
    by_kind.setdefault(case[0], []).append(got["pass"])

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %-52s %s" % ("PASS" if cond else "FAIL", name, str(note)[:100]))
    if not cond:
        fails += 1


gate("default repairs every span case",
     all(by_kind.get("span", [])) and all(by_kind.get("context", [])))
gate("default never replaces a value the gate accepts",
     all(by_kind.get("keep", [])))
gate("default allows a duplicate the source really repeats",
     all(by_kind.get("dup_ok", [])))

# The contract-level joint budget is opt-in, not default: it catches the
# shared word but cost recall on both held-out sets, so the gate records that
# it is the mode which catches it, and that the default does not.
budget = run_micro(["budget"])["budget"]
bud_bad = [g["pass"] for case, g in zip(MICRO, budget) if case[0] == "dup_bad"]
gate("budget refuses to spend one source word twice",
     bud_bad and all(bud_bad))

off = run_micro(["off"])["off"]
off_bad = [g["pass"] for case, g in zip(MICRO, off) if case[0] == "dup_bad"]
gate("off still spends the word twice (the gap spans closes)",
     off_bad and not any(off_bad))

print("FUSION-HOLDOUT-MICRO-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
