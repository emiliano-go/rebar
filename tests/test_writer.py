"""New wording is held to the request: nothing with a figure, day, name or address that was not said."""
import random
import subprocess
from pathlib import Path

import pytest

from organ.graph import writer

LEAN = Path.home() / ".elan/bin/lean"
PROOF = Path(__file__).parents[1] / "proofs" / "RebarDraft.lean"
ASK = "tell Ines I will bring 2 chairs on friday"


@pytest.mark.parametrize("draft,fine", [
    ("Hi Ines, I'll bring 2 chairs on Friday.", True), ("Hi Ines,\n\nI will bring two chairs on Friday.\n\nThank you.", True),
    ("Hi Ines, I'll bring 2 chairs on Friday at 6.", False), ("Hi Ines, I'll bring 2 chairs on Saturday.", False),
    ("Hi Ines, Marco and I will bring 2 chairs on Friday.", False), ("I'll bring 2 chairs on Friday.\n\nBest,\nSam", False),
    ("Hi Ines, 2 chairs on Friday, see www.chairs.test", False), ("Hi Ines, 2 chairs on Friday.\n\n[your name]", True)])
def test_what_a_draft_may_claim(draft, fine):
    got = writer.write(ASK, model=lambda _request, _at: draft)
    assert (got is not None) == fine


def test_a_bad_draft_is_written_again_and_a_lost_figure_is_told():
    tries = ["Hi Ines, 2 chairs on Monday.", "Hi Ines, I'll bring chairs on Friday.", "Hi Ines, I'll bring 2 chairs on Friday."]
    assert writer.write(ASK, model=lambda _r, at: tries[at]).left_out == ()
    lost = writer.write(ASK, model=lambda _r, at: tries[1])
    assert lost.left_out == ("2",)


def test_a_draft_is_no_source_for_a_later_turn():
    import json
    from organ.graph import chat_graph
    from organ.graph.turn_graph import TurnGraph
    graph = TurnGraph()
    asked = graph.request("write a note to Ines")
    text = "Here's a draft:\n\nHi Ines, the kiln is hot."
    graph.add("evidence", {"status": "done", "text": text, "value": "", "data": {"trace": "Write: 1 tries, 1 kept to the request",
              "result": {"status": "done", "action": "draft"}}}, "write", for_=asked)
    past = chat_graph.join([json.loads(json.dumps({"asked": "write a note to Ines", "commits": graph.commits}))])
    assert [t.asked for t in chat_graph.talk(past)] == ["write a note to Ines"]
    assert "kiln" not in repr(chat_graph.talk(past)) + repr(chat_graph.held(past))


@pytest.mark.skipif(not LEAN.exists(), reason="Lean is not installed")
def test_the_same_choice_in_lean(tmp_path):
    rng, rows, want = random.Random(4), [], []
    pick = lambda n: rng.sample(range(8), rng.randint(0, n))
    for _ in range(400):
        asked, needed = pick(8), pick(4)
        drafts = [(str(i), frozenset(pick(3)), frozenset(pick(6))) for i in range(rng.randint(0, 5))]
        got = writer.best(drafts, frozenset(asked), frozenset(needed))
        want.append("none" if got is None else "%s:%s" % (got[0], len(got[1])))
        rows.append("(%s, %s, [%s])" % (asked, needed, ", ".join("⟨%s, %s, %s⟩" % (i, sorted(c), sorted(f)) for i, c, f in drafts)))
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text() + """
open RebarDraft in
def one (x : List Nat × List Nat × List Draft) : String := match best x.1 x.2.1 x.2.2 none with | none => "none" | some d => s!"{d.id}:{(lost x.2.1 d).length}"
""" + "".join('def r%d : List (List Nat × List Nat × List RebarDraft.Draft) := [%s]\n#eval IO.println (String.intercalate "\\n" (r%d.map one))\n' % (i, ", ".join(rows[i:i + 40]), i) for i in range(0, len(rows), 40)))
    done = subprocess.run([str(LEAN), str(file)], capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stdout[-900:]
    assert done.stdout.split() == want and 40 < want.count("none") < 360


def test_a_draft_and_a_sum_are_accounted_for():
    from core_py import attest
    from core_py.voice_lines import say
    token = attest.start()
    try:
        attest.read("draft", "Hi Ines,\n\nI'll bring 2 chairs.")
        attest.read("asked", "what is 12 times 11?")
        attest.expression("12*11")
        attest.check(say({"ask": "x"}, "write.draft", draft="Hi Ines,\n\nI'll bring 2 chairs."))
        attest.check(say({"ask": "x"}, "calc.is", sum="12 × 11", value="132"))
        with pytest.raises(attest.Unattested):
            attest.check(say({"ask": "x"}, "write.draft", draft="Hi Ines, I'll bring 3 chairs and a lamp."))
    finally:
        attest.stop(token)
