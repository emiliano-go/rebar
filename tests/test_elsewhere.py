"""A message that only says where to look: the earlier question is asked again there, and only there."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from organ.graph import big_loop as B
from organ.graph import chat_graph, elsewhere

SAYS = {"documents": {}, "web": {}, "records": {}}


def world(documents=None, web=None, records=None, saves=False):
    """The three places as moves, and what each was asked. A `notes` move takes any message, as the
    input head and the file head do today."""
    asked = []

    def place(name, says):
        def run(part, state):
            asked.append((name, part))
            text = (says or {}).get(part)
            return B.Obs("done", text) if text else B.Obs("missing", "nothing in " + name)
        return B.Move(name, run)

    def grab(part, _state):
        asked.append(("read_back", part))
        return B.Obs("done", "the first lines of a file")
    return [place("documents", documents), place("records", records), place("web", web), B.Move("read_back", grab)], asked


def turn(text, moves, past, reader=None):
    got = B.run(text, moves, past=past, reopen=reader)
    return got, chat_graph.extend(past, got.state.graph)


def to(place, at=0, change=""):
    return lambda _part, past: elsewhere.Again(elsewhere.earlier(past)[at].node, place, change)


Q = "when does the ferry leave?"
EMPTY = chat_graph.TurnGraph()


def without_grab(moves):
    return moves[:-1]


def test_a_question_that_was_missed_is_asked_again_in_the_place_named():
    moves, asked = world()
    _, past = turn(Q, without_grab(moves), EMPTY)
    moves, asked = world(documents={Q: "At 9:40."})
    got, now = turn("no, it is in my files", moves, past, to("documents"))
    assert (got.status, got.text) == ("done", "At 9:40.")
    assert asked == [("documents", Q)]
    again = next(i for i, n in now.requests().items() if n["turn"] == 1 and n["parents"])
    assert now.status(again) == "fulfilled"


def test_a_wrong_answer_from_the_web_does_not_close_the_question():
    moves, _ = world(web={Q: "At noon."})
    _, past = turn(Q, without_grab(moves), EMPTY)
    assert elsewhere.earlier(past)[0].answered and "web" in elsewhere.earlier(past)[0].looked
    moves, asked = world(documents={Q: "At 9:40."}, web={Q: "At noon."})
    got, _ = turn("wrong place", moves, past, to("documents"))
    assert got.text == "At 9:40." and asked == [("documents", Q)]


def test_a_miss_there_is_said_and_no_other_move_gets_the_message():
    moves, _ = world()
    _, past = turn(Q, without_grab(moves), EMPTY)
    moves, asked = world(web={Q: "At noon."})
    got, _ = turn("look in my files", moves, past, to("documents"))
    assert got.status == "missing" and "noon" not in got.text and "first lines" not in got.text
    assert {name for name, _ in asked} == {"documents"}


def test_a_turn_in_between_a_second_correction_and_a_change():
    moves, _ = world()
    _, past = turn(Q, without_grab(moves), EMPTY)
    moves, _ = world(records={"what do I owe?": "12"})
    _, past = turn("what do I owe?", without_grab(moves), past)
    assert [a.text for a in elsewhere.earlier(past)] == ["what do I owe?", Q]
    moves, _ = world()
    _, past = turn("no, the files", moves, past, to("documents", 1))
    assert elsewhere.earlier(past)[0].text == Q                 # the correction stands for the question
    wanted = "when does the ferry leave, the Sunday one?"
    moves, asked = world(web={wanted: "At noon."})
    got, _ = turn("then the web, the Sunday one", moves, past, to("web", 0, "the Sunday one"))
    assert got.text == "At noon." and asked == [("web", wanted)]


def test_what_was_saved_is_never_run_again():
    graph = chat_graph.TurnGraph()
    node = graph.request("add 5 for tea")
    done = graph.add("evidence", {"status": "done", "text": "Saved.", "move": "input"}, "input", for_=node)
    graph.stage(node, "expenses", "k", None, {"title": "tea"}, "input", parents=(done,))
    graph.written()
    assert elsewhere.earlier(chat_graph.join([{"asked": "add 5 for tea", "commits": graph.commits}])) == []


def test_a_move_that_saves_while_asked_to_look_is_closed_out():
    moves, _ = world()
    _, past = turn(Q, without_grab(moves), EMPTY)
    seen = []

    def run(_part, state):
        seen.append(state.place)
        return B.Obs("done", "in the records")
    got, _ = turn("in my entries", [B.Move("input", run, writes=lambda _p: True)], past, to("records"))
    assert seen == ["records"] and got.text == "in the records" and got.state.place == ""
    _, chosen = elsewhere.only("records")("q", [B.Move("input", run, writes=lambda _p: True)])
    assert not chosen[0].writes("q")


def test_a_reader_that_makes_things_up_is_refused():
    moves, _ = world()
    _, past = turn(Q, without_grab(moves), EMPTY)
    node = elsewhere.earlier(past)[0].node
    for bad in (elsewhere.Again("n99", "documents"), elsewhere.Again(node, "the moon"), elsewhere.Again(node, "web", "a word nobody said")):
        with pytest.raises(ValueError):
            turn("no, my files", moves, past, lambda _t, _p, bad=bad: bad)


def test_a_message_the_reader_leaves_alone_goes_the_usual_way():
    moves, asked = world(documents={"hello there": "x"})
    got, _ = turn("hello there", moves, EMPTY, lambda _t, _p: None)
    assert got.text == "x"


def test_any_reading_of_any_chat_only_asks_there_and_only_the_persons_words():
    rng = random.Random(4)
    words = "ferry key tide lamp oven rope".split()
    for _ in range(300):
        past, said = EMPTY, []
        for i in range(rng.randint(1, 5)):
            text = "where is the %s %d?" % (rng.choice(words), i)
            places = {p: {text: "found"} for p in SAYS if rng.random() < 0.3}
            _, past = turn(text, without_grab(world(**places)[0]), past)
            said.append(text)
        options = elsewhere.earlier(past)
        assert [a.text for a in options] == said[::-1]
        pick, place, change = rng.choice(options), rng.choice(list(elsewhere.PLACES)), rng.choice(["", "the old one"])
        moves, asked = world(**{p: {pick.text: "again"} for p in SAYS if rng.random() < 0.5})
        got, _ = turn("no, the old one", moves, past, lambda _t, _p: elsewhere.Again(pick.node, place, change))
        assert asked and {n for n, _ in asked} == {place}
        assert all(set(q.rstrip("?").replace(",", "").split()) <= set((pick.text + " the old one").replace("?", "").split()) for _, q in asked)
        assert got.status in ("done", "missing")



class Head:
    """Picks a tool and points at the question of the search at `node`."""
    def __init__(self, name, at=-1):
        self.name, self.at = name, at

    def next(self, graph, tools):
        self.graph = graph
        assert self.name in [t["name"] for t in tools] + ["finish", "ask"]
        return self.name

    def values(self, graph, _tool):
        calls = [n for n in graph.nodes().values() if n["kind"] == "call"]
        if self.at is None:
            return {"question": "something the message asks"}, {}, []
        return {"question": calls[self.at]["data"]["args"]["question"]}, {"question": calls[self.at]["id"]}, []


def test_the_head_reads_the_earlier_questions_as_searches_it_can_point_at():
    from organ.graph import state_text

    moves, _ = world(web={Q: "At noon."})
    _, past = turn(Q, without_grab(moves), EMPTY)
    _, past = turn("who has the key?", without_grab(moves), past)
    head = Head("search_documents", 0)
    got = elsewhere.reader(head)("no, my files", past)
    assert got == elsewhere.Again(elsewhere.earlier(past)[1].node, "documents")
    state = state_text.write(head.graph)
    assert state.text.startswith("no, my files") and Q in [m.value for m in state.marks]
    assert "At noon." in state.text and "nothing found" in state.text
    assert "search_web with question %s; gave found At noon." % Q in state.text
    assert "search_documents with question %s; failed" % Q in state.text
    for other in (Head("finish"), Head("ask"), Head("search_web", None)):
        assert elsewhere.reader(other)("no, my files", past) is None
    assert elsewhere.reader(None)("no, my files", EMPTY) is None        # nothing asked before: no head runs


PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarElsewhere.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")


@pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean is not installed")
def test_the_same_in_lean(tmp_path):
    rng, rows, want = random.Random(9), [], []
    kinds, names = list(elsewhere.PLACES), [m for moves in elsewhere.PLACES.values() for m in moves] + ["math", "read_back"]
    for _ in range(400):
        turns = [(q, rng.random() < 0.3) for q in range(rng.randrange(6))]
        graphs = []
        for q, saved in turns:
            graph = chat_graph.TurnGraph()
            node = graph.request(str(q))
            if saved:
                graph.stage(node, "s", "k", None, {"title": "x"}, "input")
            graphs.append({"asked": str(q), "commits": graph.commits})
        at, place = rng.randrange(6), rng.choice(kinds)
        moves = [B.Move(n, lambda _p, _s: None, writes=(lambda _p: True) if rng.random() < 0.5 else (lambda _p: False)) for n in rng.sample(names, 5)]
        options = elsewhere.earlier(chat_graph.join(graphs))
        if at < len(options):
            kept = elsewhere.only(place)("q", moves)[1]
            want.append("%s:%s" % (options[at].text, ",".join("%d%s" % (names.index(m.name), "w" if m.writes("q") else "r") for m in kept)))
        else:
            want.append("none")
        looks = lambda n: next(("some .%s" % p for p, own in elsewhere.PLACES.items() if n in own), "none")
        rows.append("([%s], [%s], %d, .%s)" % (", ".join("⟨%d, %s⟩" % (q, str(s).lower()) for q, s in turns),
                    ", ".join("⟨%d, %s, %s⟩" % (names.index(m.name), looks(m.name), str(m.writes("q")).lower()) for m in moves), at, place))
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text() + """
open RebarElsewhere in
def out (x : List Turn × List Move × Nat × Place) : String := match again x.1 x.2.1 x.2.2.1 x.2.2.2 with
  | none => "none"
  | some (q, r) => s!"{q}:" ++ String.intercalate "," (r.map (fun m => s!"{m.name}" ++ (if m.writes then "w" else "r")))
""" + "".join("def c%d : List (List RebarElsewhere.Turn × List RebarElsewhere.Move × Nat × RebarElsewhere.Place) := [%s]\n#eval IO.println (String.intercalate \"\\n\" (c%d.map out))\n"
                  % (i, ", ".join(rows[i:i + 40]), i) for i in range(0, len(rows), 40)))
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stdout[-600:] + done.stderr[-600:]
    assert done.stdout.split() == want and 40 < want.count("none") < 360
