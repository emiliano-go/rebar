"""The loop's rules in Python and in Lean (proofs/RebarLoop.lean) decide the same on random turns."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from organ.graph import big_loop, rules

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarLoop.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
FACTS = ("passed", "changed", "lacks", "repeat", "quiet", "more", "passed_on", "done", "asks", "wants", "owns")


def turns(n):
    rng = random.Random(11)
    for _ in range(n):
        tally = rules.Tally(rng.randrange(0, 14), rng.randrange(0, 14), rng.random() < .3, rng.random() < .3)
        often = rng.choice([.1, .3, .6])
        seen = rules.Seen(**{f: rng.random() < often for f in FACTS},
                          said=rng.choice(["finish", "repair", "abstain", "clarify", "continue"]))
        yield tally, rng.random() < .5, rng.random() < .3, seen


def low(x):
    return str(x).lower() if isinstance(x, bool) else str(x)


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_python_and_lean_decide_the_same():
    made = list(turns(5000))
    feed = "".join(" ".join(str(int(x)) if not isinstance(x, str) else x for x in (
        t.moves, t.rounds, t.claimed, t.wrote, owns, several, *(getattr(s, f) for f in FACTS), s.said)) + "\n"
        for t, owns, several, s in made)
    got = subprocess.run([LEAN, "--run", str(PROOF)], input=feed, capture_output=True, text=True,
                         timeout=300, check=True).stdout.splitlines()
    ours = []
    for t, owns, several, s in made:
        after, action, undone = rules.settle(t, s)
        ours.append(" ".join(map(low, (rules.may_round(t), rules.may_run(t, owns, several), after.moves,
                                       after.rounds, after.claimed, after.wrote, action, undone))))
    assert got == ours
    assert len({line.split()[6] for line in ours}) == 7        # every outcome was reached


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_the_proof_has_no_holes():
    names = ("moves_capped always_stops runs_bounded at_most_one_save_from_start one_save_over_attempts kept_save_ends left_out_is_undone "
             "pass_keeps_nothing unfinished_goes_on no_finish_on_a_miss writer_only_first").split()
    text = PROOF.read_text() + "".join("\n#print axioms RebarLoop.%s" % n for n in names)
    got = subprocess.run([LEAN, "--stdin"], input=text, capture_output=True, text=True, timeout=300)
    assert got.returncode == 0, got.stdout
    said = [x for x in got.stdout.splitlines() if "axiom" in x]
    assert len(said) == len(names)
    # propext, Quot.sound and Classical.choice are Lean's own; anything else would be ours
    assert not any(a not in "propext Quot.sound Classical.choice".split()
                   for x in said if "[" in x for a in x.split("[")[1].rstrip("]").split(", "))


class Txn:
    def __init__(self): self.rows = []
    def savepoint(self): return len(self.rows)
    def rollback(self, point): del self.rows[point:]
    def changes(self, point): return [("notes", str(n), None, {"t": r}) for n, r in enumerate(self.rows[point:])]


def test_the_real_loop_keeps_the_rules_whatever_the_organs_do():
    """The loop itself, not the rules: hostile organs that save, lie, repeat and never give up."""
    rng = random.Random(5)
    for _ in range(400):
        txn, calls = Txn(), []

        def organ(name, rng=rng, txn=txn, calls=calls):
            def run(part, state):
                calls.append(name)
                if rng.random() < .4:
                    txn.rows.append("%s-%d" % (name, len(calls)))
                if rng.random() < .2:
                    return None
                data = {k: True for k in ("refused", "more", "read_miss", "lost") if rng.random() < .25}
                return big_loop.Obs(rng.choice(big_loop.STATUSES), "said %d" % len(calls), data=data)
            return big_loop.Move(name, run, lambda _p, w=rng.random() < .5: w)
        moves = [organ("m%d" % i) for i in range(rng.randrange(1, 6))]
        # with other things the words could mean, and a question inside the question
        again = rng.random() < .5
        ask = "how old is the author of the boat book" if again else "tell me about the boat"
        res = big_loop.run(ask, moves, txn=txn,
                           readings=(lambda part: ["the boat of Ann", "the boat of Tom"]) if again else None,
                           value_of=(lambda q, a: "Ann") if again else None)
        assert len(txn.rows) <= 1, (txn.rows, res.status)
        assert not txn.rows or res.status in ("done", "ambiguous") or res.text, res
        assert res.state.moves <= rules.MAX_MOVES
        assert len(calls) <= rules.MAX_ROUNDS * len(moves) * 6
