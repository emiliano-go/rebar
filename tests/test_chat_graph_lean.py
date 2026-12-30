"""What the past supplies: the same in Python and in Lean (proofs/RebarChatGraph.lean)."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from organ.graph.turn_graph import TurnGraph

from organ.graph.chat_graph import Held, join, supply

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarChatGraph.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")


def chats(n):
    rng = random.Random(5)
    for _ in range(n):
        calls = sorted(rng.randrange(4) for _ in range(rng.randrange(7)))
        yield [(c, rng.random() < .6, rng.randrange(3), i) for i, c in enumerate(calls)]


def python(chat):
    got = supply([Held(c, frozenset(), ("x",) if named else (), v, str(i)) for c, named, v, i in chat],
                 lambda v: (True, v), lambda h: bool(h.key))
    return "none" if got is None else "%s %s" % got


@pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean is not installed")
def test_the_same_in_lean(tmp_path):
    cases = list(chats(3000))
    rows = ["[%s]" % ", ".join("⟨%d, %s, %d, %d⟩" % (c, str(n).lower(), v, i) for c, n, v, i in chat) for chat in cases]
    parts = [rows[i:i + 50] for i in range(0, len(rows), 50)]
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text() + "\nopen RebarChatGraph in\ndef out (vs : List Held) : String := match supply vs with | none => \"none\" | some h => s!\"{h.value} {h.node}\"\n"
                    + "".join("def cases%d : List (List RebarChatGraph.Held) := [%s]\n#eval IO.println (String.intercalate \"\\n\" (cases%d.map out))\n"
                              % (i, ", ".join(part), i) for i, part in enumerate(parts)))
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-600:] + done.stderr[-600:]
    want = [python(c) for c in cases]
    assert done.stdout.split() == " ".join(want).split()
    assert 300 < want.count("none") < 2700


@pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean is not installed")
def test_joined_the_same_in_lean(tmp_path):
    rng, cases = random.Random(8), []
    for _ in range(200):
        turns = []
        for _ in range(rng.randrange(1, 6)):
            graph = TurnGraph()
            for i in range(rng.randrange(1, 7)):
                graph.add("request", {"text": str(i + 1)}, "input", parents=("n%d" % rng.randrange(1, i + 1),) if i else ())
            turns.append({"asked": "x", "commits": graph.commits})
        cases.append(turns)
    want = []
    for turns in cases:
        nodes = join(turns).nodes()
        for n in nodes.values():        # a parent is still the parent, in the same turn
            assert all(nodes[p]["turn"] == n["turn"] for p in n["parents"])
            own = turns[n["turn"]]["commits"][int(n["data"]["text"]) - 1]["ops"][0][1]
            assert [nodes[p]["data"]["text"] for p in n["parents"]] == [p[1:] for p in own["parents"]]
        want.append(" ".join(i[1:] for i in nodes))
    rows = ", ".join("[%s]" % ", ".join(str(len(t["commits"])) for t in turns) for turns in cases)
    file = tmp_path / "Join.lean"
    file.write_text(PROOF.read_text() + "\ndef cases : List (List Nat) := [%s]\n" % rows
                    + "def ids (s : List Nat) : List Nat := (List.range s.length).flatMap fun t => (List.range (s.getD t 0)).map fun i => RebarChatGraph.joined s t (i + 1)\n"
                    + "#eval IO.println (String.intercalate \"\\n\" (cases.map fun s => \" \".intercalate ((ids s).map toString)))\n")
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-600:] + done.stderr[-600:]
    assert done.stdout.split("\n")[:len(cases)] == want
