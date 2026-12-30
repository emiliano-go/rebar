"""What the business organ puts on the loop: the same in Lean and here, on random results."""
import random
import subprocess
from pathlib import Path

from organ.graph import business_turn
from organ.internal import business

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarOrganTurn.lean"
LEAN = Path.home() / ".elan" / "bin" / "lean"


def _result(kind, n):
    if kind == "none":
        return None
    if kind == "reply":
        return "r%d" % n
    return business.Plan(intro="p%d" % n)


def _shown(kind, n):
    return "-" if kind == "none" else "%s:%d" % (kind, n)


def test_no_answer_puts_nothing_and_an_answer_puts_itself_once():
    assert business_turn.entries(None) == []
    assert business_turn.entries("ok") == [("reply", "ok")]
    plan = business.Plan(intro="later")
    assert business_turn.entries(plan) == [("plan", plan)]


def test_a_message_the_organ_does_not_read_puts_nothing_and_writes_no_row():
    rows = []
    assert business_turn.turn("tell me a joke about cheese", rows, None) == []
    assert rows == []


def test_the_same_in_lean(tmp_path):
    rng, cases, want = random.Random(11), [], []
    for _ in range(300):
        kind = rng.choice(("none", "reply", "plan"))
        n = rng.randrange(1000)
        # the Python side reads the result it was given the same way the Lean side reads its own
        got = business_turn.entries(_result(kind, n))
        assert [k for k, _ in got] == ([] if kind == "none" else [kind])
        want.append(_shown(kind, n))
        cases.append({"none": ".none", "reply": ".reply %d" % n, "plan": ".plan %d" % n}[kind])
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text() + """
open RebarOrganTurn
def out : Effect → String
  | .reply t => s!"reply:{t}"
  | .plan t => s!"plan:{t}"
def showOne (r : Result) : String :=
  match entries r with
  | [] => "-"
  | es => String.intercalate ";" (es.map out)
def cases : List Result := [""" + ", ".join(cases) + """]
#eval IO.println (String.intercalate "\\n" (cases.map showOne))
""")
    done = subprocess.run([str(LEAN), str(file)], capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stdout[-600:] + done.stderr[-600:]
    assert done.stdout.split() == want
