"""Which earlier turns are read: the same in Lean and here, and the same however long the chat is."""
import random
import subprocess
from pathlib import Path

import pytest

from organ.graph import links
from organ.graph.turn_graph import TurnGraph

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarLinks.lean"
LEAN = Path.home() / ".elan" / "bin" / "lean"


def _chat(*turns, now):
    """turns: (text, tool, args, back)"""
    g = TurnGraph()
    def put(turn, kind, data, for_="", parents=()):
        ident = "n%d" % (len(g.nodes(live_only=False)) + 1)
        g.commit("x", [["node", {"id": ident, "kind": kind, "data": data, "for": for_, "parents": list(parents), "turn": turn, "of": "", "was": ident}]])
        return ident
    for at, (text, tool, args, back) in enumerate(turns):
        asked = put(at, "request", {"text": text, "needs": "", "required": True})
        call = put(at, "call", {"tool": tool, "args": args}, asked)
        put(at, "evidence", {"value": back, "status": "done"}, asked, (call,))
    put(len(turns), "request", {"text": now, "needs": "", "required": True})
    return g


def _tool(name, **need):
    return {"name": name, "parameters": {"type": "object", "properties": need, "required": list(need)}}


NOBODY = lambda request, shown: set()


OTHERS = [("how heavy is parcel %d" % i, "weigh_parcel", {"parcel": "P-%d" % i}, {"grams": 100 + i, "scale": "north"}) for i in range(100)]


@pytest.mark.parametrize("many", (0, 1, 30, 100))
def test_a_named_thing_is_found_and_nothing_else_is_read(many):
    kiln = ("how hot is the blue kiln", "show_kiln", {"called": "blue kiln"}, {"kiln_no": "K7", "called": "blue kiln", "heat": "low"})
    g = _chat(kiln, *OTHERS[:many], now="please empty the blue kiln")
    assert links.linked(g, [_tool("empty_kiln", kiln_no={"type": "string"})], NOBODY) == {0}


@pytest.mark.parametrize("many", (0, 1, 30, 100))
def test_the_latest_state_goes_along(many):
    turns = [("unlock the attic", "unlock_room", {"room": "attic"}, {"unlocked": "attic"}), *OTHERS[:many], ("lock up", "lock_room", {}, {"unlocked": None})]
    assert links.linked(_chat(*turns, now="put the lamp in the attic"), [_tool("store_lamp", lamp={"type": "string"})], NOBODY) >= {0, len(turns) - 1}


def test_the_head_is_shown_every_turn_with_what_came_back():
    seen = []

    def last(request, pages):
        seen.append((request, pages))
        return {pages[-1][-1][0]}
    assert links.linked(_chat(*OTHERS[:90], now="do it again"), [_tool("ring_bell")], last) == {89}
    (request, pages), = seen
    assert request == "do it again" and {t for p in pages for t, _ in p} == set(range(90))
    assert all(len(c) <= links.CARD for p in pages for _, c in p) and all(sum(len(c) for _, c in p) <= links.PAGE for p in pages)
    assert all(any(t == i and "grams %d" % (100 + i) in c for p in pages for t, c in p) for i in range(90))


def test_nothing_a_long_turn_brought_is_missing_from_its_cards():
    big = {"rows": [{"called": "crate %d" % i, "colour": "shade%d" % i} for i in range(80)], "note": "word " * 100 + "end"}
    seen = []
    links.linked(_chat(("show all crates", "list_crates", {}, big), now="the shade71 one"), [], lambda r, pages: seen.extend(c for p in pages for _, c in p) or set())
    text = " ".join(seen)
    assert all("crate %d" % i in text and "shade%d" % i in text for i in range(80)) and "end" in text and all(len(c) <= links.CARD for c in seen)


def test_the_view_holds_the_request_and_those_turns():
    g = _chat(*OTHERS[:5], now="what about it")
    assert {n["turn"] for n in links.view(g, {2}).nodes().values()} == {2, 5} and len(g.nodes()) == 16


@pytest.mark.skipif(not LEAN.exists(), reason="Lean is not installed")
def test_the_same_in_lean(tmp_path):
    rng, cases = random.Random(5), []
    for _ in range(400):
        cases.append((rng.sample(range(4), rng.randrange(4)), [(i, rng.random() < .15, rng.sample(range(4), rng.choice((0, 0, 1, 2))), rng.sample(range(3), rng.choice((0, 0, 1)))) for i in range(rng.randrange(12))]))
    row = lambda c: "(%s, [%s])" % (c[0], ", ".join("⟨%d, %s, %s, %s⟩" % (i, str(n).lower(), h, k) for i, n, h, k in c[1]))
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text() + "\ndef cases : List (List Nat × List RebarLinks.Turn) := [%s]\n#eval IO.println (String.intercalate \"\\n\" (cases.map fun c => toString ((RebarLinks.read c.1 c.2).map (·.id))))\n" % ",\n".join(map(row, cases)))
    sizes = [([rng.randrange(1, 40) for _ in range(rng.randrange(25))], rng.randrange(1, 90)) for _ in range(300)]
    with file.open("a") as fh:
        fh.write("def cards : List (List Nat × Nat) := [%s]\n#eval IO.println (String.intercalate \"\\n\" (cards.map fun c => toString (RebarLinks.pages (·) c.2 c.1)))\n" % ", ".join("(%s, %d)" % c for c in sizes))
    done = subprocess.run([str(LEAN), str(file)], capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stdout[-400:] + done.stderr[-400:]
    import json
    lines = done.stdout.strip().splitlines()
    for (cards, room), line in zip(sizes, lines[len(cases):], strict=True):
        assert [[len(c) for _, c in p] for p in links.pages([(0, "x" * n) for n in cards], room)] == json.loads(line)
    for (wanted, turns), line in zip(cases, lines[:len(cases)], strict=True):
        got = links.choose([t[0] for t in turns], {i for i, n, _, _ in turns if n}, [[i for i, _, h, _ in turns if w in h] for w in wanted], {i: set(k) for i, _, _, k in turns})
        assert got == set(json.loads(line))
