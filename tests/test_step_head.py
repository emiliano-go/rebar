"""The steps of a request, read off the graph. The head is a stand-in: what the code does is tested."""
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from organ.graph import chat_graph, state_text, step_head
from organ.graph.turn_graph import TurnGraph

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarStep.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")


def _tool(name, need=(), **props):
    return {"name": name, "description": "Does %s." % name, "parameters": {"type": "object", "properties": props, "required": list(need)}}


def _chat(text, *calls):
    out = [{"role": "user", "content": text}]
    for i, (tool, args, back) in enumerate(calls):
        out.append({"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "function": {"name": tool, "arguments": json.dumps(args)}}]})
        if back is not None:
            out.append({"role": "tool", "tool_call_id": str(i), "content": json.dumps(back)})
    return out


def _graph(*messages):
    return chat_graph.whole([*messages, {"role": "tool"}], [], lambda m: m.get("content") or "")


class Scripted:
    """Answers from a list: "finish", "ask", (tool, values, lacks), or "refused": a proposal that does
    not stand when it is read back."""

    def __init__(self, reads):
        self.reads, self.graphs = list(reads), []

    def next(self, graph, tools, refused=frozenset()):
        self.graphs.append(state_text.write(graph).text)
        self.now = self.reads.pop(0) if self.reads else "finish"
        return ("finish" if self.now == "refused" else self.now) if isinstance(self.now, str) else self.now[0]

    def link(self, request, shown):
        return set()

    def check(self, graph, tool, args):
        return () if self.now == "refused" else None

    def values(self, graph, tool, refused=None):
        return self.now[1], {}, self.now[2]


@pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean is not installed")
def test_the_same_rounds_in_lean(tmp_path):
    rng, cases = random.Random(3), []
    for _ in range(1500):
        cases.append([rng.choice(("finish", "ask", "refused", "refused", "refused", *(("step", rng.randrange(3), rng.random() < .4) for _ in range(5)))) for _ in range(rng.randrange(11))])
    rows = ["[%s]" % ", ".join(".%s" % r if isinstance(r, str) else ".step %d %s" % (r[1], str(r[2]).lower()) for r in c) for c in cases]
    parts = [rows[i:i + 50] for i in range(0, len(rows), 50)]
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text() + "\nopen RebarStep in\ndef out (o : Outcome) : String := s!\"{o.steps.map toString} {match o.how with | .finish => \"finish\" | .ask => \"ask\" | .wait => \"wait\"}\"\n" + "".join(
        "def c%d : List (List RebarStep.Read) := [%s]\n#eval IO.println (String.intercalate \"\\n\" (c%d.map (fun r => out (RebarStep.plan 20 r [] [] 5))))\n" % (i, ", ".join(p), i) for i, p in enumerate(parts)))
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stdout[-500:] + done.stderr[-500:]
    tools, want = [_tool(str(i)) for i in range(3)], []
    for c in cases:
        got = step_head.plan(_graph(*_chat("go")), tools, Scripted([r if isinstance(r, str) else (str(r[1]), {}, ["x"] if r[2] else []) for r in c]))
        want.append("[%s] %s" % (", ".join(s.tool for s in got.steps), got.end))
    assert done.stdout.strip().splitlines() == want
    assert len({w.split()[-1] for w in want}) == 3


def test_a_step_that_lacks_something_is_put_on_the_graph_and_read_again():
    head = Scripted([("book", {}, ["dock_id"]), ("find", {"name": "Looe"}, []), "finish"])
    got = step_head.plan(_graph(*_chat("book Looe")), [_tool("book", ["dock_id"], dock_id={"type": "string"}), _tool("find")], head)
    assert [s.tool for s in got.steps] == ["find"] and got.end == "wait"
    assert "missing: dock id for book" in head.graphs[1] and "waiting" in head.graphs[2]


def test_the_graph_given_is_not_changed():
    graph = _graph(*_chat("go"))
    before = graph.commits
    step_head.plan(graph, [_tool("a")], Scripted([("a", {}, [])]))
    assert graph.commits == before


def test_a_failed_step_is_taken_again_only_after_something_worked():
    tools = [_tool("rent"), _tool("open")]
    again = lambda *calls: step_head.plan(_graph(*_chat("rent it", *calls)), tools, Scripted([("rent", {}, [])])).steps
    failed, opened = ("rent", {}, {"error": "closed"}), ("open", {}, {"ok": True})
    assert not again(failed) and [s.tool for s in again(failed, opened)] == ["rent"] and not again(failed, opened, ("rent", {}, {"ok": True}))


def test_a_value_pointed_at_in_a_step_is_the_steps_own_whole_and_of_its_type():
    state = state_text.write(_graph(*_chat("go", ("find", {"q": "Looe"}, {"dock": {"id": 7041, "open": True, "label": "North Pier 12"}}))))
    at = lambda words: (state.text.index(words), state.text.index(words) + len(words))
    assert step_head.taken(state, state.text, *at("704"), {"type": "integer"})[0] == 7041
    value, node = step_head.taken(state, state.text, *at("Pier"), {"type": "string"})
    assert value == "North Pier 12" and node == "n3"
    assert step_head.taken(state, state.text, *at("True"), {"type": "boolean"})[0] is True
    assert step_head.taken(state, state.text, *at("Pier"), {"type": "integer"}) in (None, (12, "n3"))
    assert step_head.taken(state, state.text, 0, 2, {"type": "string"}) == ("go", "")


def test_choices_and_days_take_the_form_the_parameter_asks_for():
    state = state_text.write(_graph(*_chat("sail on March 5, 2027 at dawn")))
    day = {"type": "string", "description": "Day as YYYY-MM-DD"}
    assert step_head.taken(state, state.text, 8, 21, day) == ("2027-03-05", "")
    flag = {"type": "boolean", "description": "with a pilot"}
    text = step_head.sources(state, "pilot", flag)
    assert step_head.taken(state, text, text.index("false"), len(text), flag) == (False, "")


def test_nothing_is_cut_without_a_word():
    long = "tell " + " ".join("word%d" % i for i in range(400)) + " end"
    parts = state_text.windows(long)
    assert len(parts) > 2 and all(len(p) <= state_text.WINDOW for p in parts)
    assert all(any(" %s " % w in " %s " % p for p in parts) for w in long.split())
    graph = _graph(*[m for i in range(9) for m in _chat("ask %d" % i, ("t%d" % i, {"a": "v" * 60}, {"b": "w" * 60}))], *_chat("now"))
    state = state_text.write(graph)
    assert state.cut and len(state.text) <= state_text.LIMIT and "t8" in state.text and "t0" not in state.text
    # what is looked for is written out however old it is
    old = _graph(*_chat("a", ("make", {}, {"dock_id": "D9"})), *[m for i in range(9) for m in _chat("ask %d" % i, ("t%d" % i, {"a": "v" * 60}, {"b": "w" * 60}))], *_chat("now"))
    assert "D9" in state_text.write(old, wanted=step_head.wanted("dock_id", "rent")).text


def test_many_tools_are_laid_out_whole_and_none_is_lost():
    tools = [_tool("tool_%d" % i, ["thing"], thing={"type": "string"}) for i in range(40)]
    cards = {t["name"]: step_head.card(t) for t in tools}
    laid = step_head.pages(list(cards), cards)
    assert [n for p in laid for n in p] == list(cards) and all(len(step_head.page(p, cards)[0]) <= step_head.PAGE for p in laid)
    text, at = step_head.page(laid[1], cards)
    assert all(text[a:b] == n for a, b, n in at)


@pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean is not installed")
def test_the_same_pages_in_lean(tmp_path):
    rng = random.Random(5)
    cases = [([(rng.randrange(1, 30), i < rng.randrange(4)) for i in range(rng.randrange(1, 12))], rng.randrange(1, 50)) for _ in range(400)]
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.with_name("RebarPages.lean").read_text() + "".join(
        "\n#eval IO.println (toString (RebarPages.pack (fun i => [%s].getD i (0, false)) %d (List.range %d)))" % (", ".join("(%d, %s)" % (s, str(n).lower()) for s, n in lines), room, len(lines)) for lines, room in cases))
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stdout[-500:]
    assert [json.loads(x) for x in done.stdout.strip().splitlines()] == [state_text.pack(lines, room) for lines, room in cases]


class Knows(step_head.StepHead):
    """Points at the words it is told to look for, wherever they are given to it."""

    def __init__(self, **looks):
        self.looks, self.reads = looks, 0

    def fits(self, pairs):
        return True

    def point(self, firsts, seconds, barred=None):
        self.reads += len(firsts)
        out = []
        for a, b in zip(firsts, seconds):
            words = next((w for n, w in self.looks.items() if a.startswith(n.replace("_", " ") + " of")), None)
            at = b.find(words) if words else -1
            out.append((at, at + len(words), 1.0) if at >= 0 else (0, 0, -1.0))
        return out


def _long(turns):
    return [m for i in range(turns) for m in _chat("ask %d" % i, ("t%d" % i, {"a": "v" * 60}, {"b": "w%d" % i, "c": "x" * 60}))]


@pytest.mark.parametrize("turns", [0, 1, 4, 16, 64])
def test_a_value_is_found_however_long_ago_it_was_brought(turns):
    graph = _graph(*_chat("find Looe", ("find", {"q": "Looe"}, {"ref": "D-9041"})), *_long(turns), *_chat("rent the one at the start"))
    head = Knows(dock_id="D-9041")
    args, origins, lacks = head.values(graph, _tool("rent", ["dock_id"], dock_id={"type": "string"}))
    assert args == {"dock_id": "D-9041"} and not lacks and chat_graph.where(graph, origins["dock_id"]).startswith("turn 0/")


def test_a_step_the_request_names_is_on_the_first_page():
    graph = _graph(*_chat("find Looe", ("find", {"q": "Looe"}, {"ref": "D-9041"})), *_long(40), *_chat("rent the dock at Looe"))
    head = Knows(dock_id="D-9041")
    head.values(graph, _tool("rent", ["dock_id"], dock_id={"type": "string"}))
    assert head.reads == 1


def test_every_value_of_a_big_result_stands_on_some_page():
    rows = [{"id": i, "note": "row %d %s" % (i, "word " * 30)} for i in range(60)]
    pages = state_text.pages(_graph(*_chat("list them", ("list", {}, {"rows": rows}))))
    assert {m.value for p in pages for m in p.marks if m.key == "id"} == set(range(60))
    assert all(p.text[m.start:m.end] == str(m.value) for p in pages for m in p.marks if not m.piece)
    assert all(len(p.text) <= state_text.LIMIT + state_text.LINE for p in pages)


def test_a_list_is_taken_whole_and_words_of_a_long_text_as_said():
    text = "word " * 25 + "code KX-7 " + "more " * 25
    pages = state_text.pages(_graph(*_chat("go", ("get", {}, {"tags": ["red", "dark blue", "9"], "log": text}))))
    state = pages[0]
    a, b = state.text.index("red"), state.text.index("dark blue") + 4
    assert step_head.taken(state, state.text, a, b, {"type": "array", "items": {"type": "string"}})[0] == ["red", "dark blue"]
    at = state.text.index("KX-7")
    assert step_head.taken(state, state.text, at, at + 4, {"type": "string"})[0] == "KX-7"
    piece = next(m for m in state.marks if m.piece)
    assert step_head.taken(state, state.text, piece.start, piece.end, {"type": "string"})[0] == text.strip()


def test_a_parameter_that_holds_others_is_filled_from_the_inside():
    place = {"type": "object", "properties": {"town": {"type": "string"}, "row": {"type": "integer"}}, "required": ["town"]}
    head = Knows(town="Looe", row="12")
    tool = _tool("ship", ["place"], place=place)
    assert head.values(_graph(*_chat("ship to Looe row 12")), tool)[0] == {"place": {"town": "Looe", "row": 12}}
    assert head.values(_graph(*_chat("ship it")), tool)[2] == ["place.town"]


def test_a_number_that_follows_from_two_others_is_worked_out():
    class Sums(Knows):
        def point(self, firsts, seconds, barred=None):
            out = []
            for a, b in zip(firsts, seconds):
                words = "product" if a.startswith("how is") else "12.35" if a.startswith("first number") else "3" if a.startswith("second number") else None
                at = b.find(words) if words else -1
                out.append((at, at + len(words), 1.0) if at >= 0 else (0, 0, -1.0))
            return out
    graph = _graph(*_chat("pay for 3 ropes", ("find", {"q": "ropes"}, {"price": 12.35})))
    pay = _tool("pay", ["amount"], amount={"type": "number"})
    args, origins, lacks = Sums().values(graph, pay)
    assert args == {"amount": 37.05} and origins == {"amount": "n3"} and not lacks
    assert Knows().values(graph, pay)[2] == ["amount"]
    assert step_head.work("share", 5, 0) is None and step_head.work("sum", 0.1, 0.2) == 0.3 and step_head.work("middle", 3, 4) == 3.5


def test_a_text_of_a_stated_form_is_put_together_from_two_past_turns():
    graph = _graph(*_chat("who keeps the kiln?", ("whois", {"q": "kiln"}, {"keeper": "marlow"})), *_chat("what is the shed called?", ("shed", {}, {"label": "north-3"})),
                   {"role": "user", "content": "open that one"})
    tool = _tool("open", ["place"], place={"type": "string", "description": "What to open, as <keeper>/<label>"})
    args, origins, lacks = Knows(keeper="marlow", label="north-3").values(graph, tool)
    assert args == {"place": "marlow/north-3"} and origins["place"].count("+") == 1 and not lacks
    assert len({chat_graph.where(graph, n) for n in origins["place"].split("+")}) == 2      # each piece can be shown
    args, _, lacks = Knows(keeper="marlow").values(graph, tool)
    assert not args and lacks == ["place"]                  # half of it is no value


@pytest.mark.parametrize("said,pieces", [("as <owner>/<name>", 3), ("{street}, {town}", 3), ("<a>:<b>:<c> of it", 5), ("the <b>name</b>", 0), ("a path like ana/shed", 0), ("only <name>", 0)])
def test_only_a_marked_form_is_read(said, pieces):
    assert len(step_head.form({"description": said})) == pieces


WORKED = PROOF.with_name("RebarWorked.lean")


@pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean is not installed")
def test_made_values_are_the_same_in_lean(tmp_path):
    from fractions import Fraction
    rng, rows, want = random.Random(8), [], []
    for _ in range(300):
        s, (a, b) = rng.choice(list(step_head.SUMS)), (Fraction(rng.randint(-60, 60), rng.randint(1, 12)) if rng.random() < .85 else Fraction(0) for _ in range(2))
        got = step_head.exact(s, a, b)
        want.append("none" if got is None else "%d/%d" % (got.numerator, got.denominator))
        rows.append("(.%s, (%d : Rat) / %d, (%d : Rat) / %d)" % (s, a.numerator, a.denominator, b.numerator, b.denominator))
    forms = []
    for _ in range(200):
        pieces = [(str(rng.randrange(4)), True) if rng.random() < .6 else (rng.choice("/,:-"), False) for _ in range(rng.randint(1, 5))]
        have = {str(i): "v%d" % i for i in range(4) if rng.random() < .8}
        got = step_head.joined(pieces, have)
        want.append("none" if got is None else got)
        forms.append("([%s], [%s])" % (", ".join(".place %s" % t if p else '.fixed "%s"' % t for t, p in pieces), ", ".join(have)))
    file = tmp_path / "Check.lean"
    file.write_text(WORKED.read_text() + """
open RebarWorked in
def one (x : Sum × Rat × Rat) : String := match exact x.1 x.2.1 x.2.2 with | none => "none" | some r => s!"{r.num}/{r.den}"
open RebarWorked in
def two (x : List Piece × List Nat) : String := (joined (fun i => if i ∈ x.2 then some s!"v{i}" else none) x.1).getD "none"
""" + "".join("def %s%d : List (%s) := [%s]\n#eval IO.println (String.intercalate \"\\n\" (%s%d.map %s))\n" % (n, i, kind, ", ".join(part[i:i + 40]), n, i, f)
              for n, f, kind, part in (("a", "one", "RebarWorked.Sum × Rat × Rat", rows), ("b", "two", "List RebarWorked.Piece × List Nat", forms)) for i in range(0, len(part), 40)))
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stdout[-900:]
    assert done.stdout.split() == want and 5 < want[:300].count("none") and 20 < want[300:].count("none") < 180
