"""Documents that do not answer hand the question on to the web: after their last round, not before."""
from types import SimpleNamespace

from tool_system.loop_moves import documents, web


def _turn(answers):
    ctl = SimpleNamespace(docs=object(), documents_answer=lambda part, judged, kept, tables: answers.pop(0),
                          web_allowed=lambda part: True,
                          documents_find=lambda text, among=(): {"files": [], "sure": False})
    return SimpleNamespace(ctl=ctl, plain=True)


def _refusal(new):
    return {"answer": None, "status": "abstain", "new": new, "judged": [], "kept": [], "why": ""}


def test_web_waits_for_the_last_round_then_the_miss_is_on_record():
    part = "what is the capital of Australia?"
    turn = _turn([_refusal(3), _refusal(0)])
    read, search = documents.moves(turn)["documents"], web.moves(turn)["web"]
    state = SimpleNamespace(attempt=1, misses=[], wanted={}, part=0)

    read.run(part, state)
    assert not getattr(state, "documents_failed", False)    # passages are left to judge
    waiting = search.run(part, state)
    assert waiting.data["more"] and waiting.data["refused"]  # asks for another turn, says nothing

    state.attempt = 2
    read.run(part, state)
    assert state.documents_failed and not state.documents_reading


def test_a_question_about_the_asker_never_waits_to_go_out():
    turn = _turn([_refusal(3)])
    state = SimpleNamespace(attempt=1, misses=[], wanted={}, part=0, documents_reading=True)
    assert web.moves(turn)["web"].run("what is my passport number?", state) is None


def _picked(new):
    said = {"stage": "subject", "missing": ["Lantern"], "quoted": "In notes.txt: \u201cThe fee was 35 euros.\u201d"}
    return {**_refusal(new), "why": {"tries": [{"way": "alone", "status": "abstain", "why": said}]}}


def test_the_line_the_reader_picked_is_shown_only_to_who_said_it_is_in_there():
    part = "what does the Lantern charge?"
    for place in ("documents", ""):
        move = documents.moves(_turn([_picked(2), {**_refusal(0), "why": {"stage": "nothing_new"}}]))["documents"]
        state = SimpleNamespace(attempt=1, misses=[], wanted={}, part=0, place=place)
        first = move.run(part, state)
        assert first.data["refused"] and "35 euros" not in first.text       # passages are left to judge
        state.attempt = 2
        last = move.run(part, state)
        if place:
            assert last.status == "missing" and "35 euros" in last.text and "notes.txt" in last.text and "Lantern" in last.text
        else:
            assert last is None


def test_look_online_lifts_the_rule_on_names_in_the_files_and_nothing_else():
    asked = []

    class Ctl:
        docs = object()

        def web_allowed(self, part, asked=False):
            return asked            # the files name it: only the person may send it out

        def web_look(self, question, seconds, token=None):
            asked.append(question)
            return {"status": "abstain", "reason": "no_answer_in_sources"}
    for place, went in (("", []), ("documents", []), ("web", ["who runs the Lantern Club?"])):
        state = SimpleNamespace(attempt=1, misses=[("x", SimpleNamespace(data={}))], wanted={}, part=0, place=place, kind="lookup", own_file=set(),
                                graph=SimpleNamespace(rejected=lambda _p: False))
        web.moves(SimpleNamespace(ctl=Ctl(), plain=True))["web"].run("who runs the Lantern Club?", state)
        assert asked == went
