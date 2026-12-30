"""A refused document question gets another round on passages not judged yet, through the big loop."""
import api_big_loop
from organ.graph import big_loop


class Ctl:
    """A document store whose answer is in the third batch of passages."""
    def _strip_polite_wrapper(self, text):
        return text


    docs = {}

    def __init__(self, batches, answer_in=None):
        self.batches, self.answer_in, self.seen = batches, answer_in, []

    def documents_find(self, text, among=()):
        return {"files": [], "sure": False}

    def documents_answer(self, q, judged=(), kept=(), tables=()):
        self.seen.append(list(judged))
        n = len(self.seen)
        new = 1 if n <= self.batches else 0
        answer = None
        if n == self.answer_in:
            answer = {"tool": "docs", "action": "query", "status": "done",
                      "value": "It displaces 4,200 tonnes.", "source": "heron.txt"}
        return {"answer": answer, "judged": [*judged, "p%d" % n] if new else list(judged), "new": new, "kept": [],
                "status": "done" if answer else "abstain", "why": {"stage": "selection", "round": n}}


def documents(ctl):
    req = {"messages": [{"role": "user", "content": "How heavy is the Blue Heron?"}]}
    moves = api_big_loop.moves(req, ctl, "u", None)
    return next(m for m in moves if m.name == "documents")


def run(ctl):
    return big_loop.run("How heavy is the Blue Heron?", [documents(ctl)])


def test_a_later_round_reads_only_what_was_not_judged():
    ctl = Ctl(batches=3, answer_in=3)
    result = run(ctl)
    assert ctl.seen == [[], ["p1"], ["p1", "p2"]]
    assert "4,200" in str(result.state.done)
    rounds = [c for c in result.state.graph.commits if "why" in str(c)]
    assert len(rounds) >= 3             # every round's reasons are in the turn graph


def test_rounds_stop_when_retrieval_has_nothing_new():
    ctl = Ctl(batches=2)
    assert run(ctl).status == "pass"    # as before the rounds: a refusal is not the reply
    assert len(ctl.seen) == 3


def test_rounds_are_bounded():
    ctl = Ctl(batches=99)
    result = run(ctl)
    assert (result.status, result.text) == ("pass", "")
    assert len(ctl.seen) == 4


def test_every_move_is_told_which_try_it_is():
    told = []

    def stubborn(part, state):
        told.append(state.attempt)
        return big_loop.Obs("failed", "try %d" % state.attempt, data={"more": state.attempt < 3})

    big_loop.run("Do the thing.", [big_loop.Move("stubborn", stubborn)])
    assert told == [1, 2, 3]


def test_an_off_subject_quote_is_retried_without_that_source():
    from organ.grounded import engine
    from organ.grounded.evidence_hit import make_hit

    spans = [("She displaces 2700 tonnes and carries a crew of 10.", "blue_heron.txt"),
             ("The Blue Heron is registered at the port of Leith.", "blue_heron.txt"),
             ("The Blue Heron is a survey vessel built in 1970.", "blue_heron.txt"),
             ("She displaces 8700 tonnes and carries a crew of 25.", "teal_wren.txt")]
    reading = {"judged": set()}
    hits = [make_hit(document_id=n, text=t, query="", channel="lexical", rank=i) for i, (t, n) in enumerate(spans)]
    real = engine.retrieve_hits
    engine.retrieve_hits = lambda *a, **k: hits
    try:
        out = engine.answer_question("How many crew does the Blue Heron carry?", lambda q, k: [], reading=reading)
    finally:
        engine.retrieve_hits = real
    assert out["status"] == "done" and "crew of 10" in out["value"]
    assert all(name == "blue_heron.txt" for _, name in reading["kept"])


def test_overlapping_windows_are_judged_once():
    from organ.grounded import engine

    assert engine._merged([("A\n\nB\n\nC", "f"), ("B\n\nC\n\nD", "f"), ("B\n\nC\n\nD", "g")]) == [
        ("A\n\nB\n\nC\n\nD", "f"), ("B\n\nC\n\nD", "g")]


def test_the_loop_does_not_ask_for_the_questions_exact_words(monkeypatch):
    """The reader accepted the quote; "take" against "takes" is no reason to drop it."""
    from core_py import handle_gates

    class Engine:
        docs = {"ctx": {}}

        def _docs_answer(self, text, reading=None):
            return {"status": "done", "value": "The crossing takes 47 minutes.", "source": "ferry.md"}
    got = handle_gates._docs_first_open_answer(Engine(), "how long does it take to cross?", {"judged": set()})
    assert got and "47" in got["value"]
