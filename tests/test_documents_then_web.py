"""Documents that do not answer hand the question on to the web: after their last round, not before."""
from types import SimpleNamespace

from tool_system.loop_moves import documents, web


def _turn(answers):
    ctl = SimpleNamespace(docs=object(), documents_answer=lambda part, judged, kept: answers.pop(0),
                          web_allowed=lambda part: True)
    return SimpleNamespace(ctl=ctl, plain=True, engine=None)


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
