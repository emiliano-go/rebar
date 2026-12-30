"""Records refusing the words leaves the request to the others; an answer of its own does not."""
from types import SimpleNamespace

from organ.graph import big_loop as B
from tool_system.loop_moves import records
from tool_system.loop_moves.base import release


def loop(got):
    turn = SimpleNamespace(ctl=SimpleNamespace(loop_lane=lambda *_a: dict(got)))
    later = B.Move("input", lambda part, state: B.Obs("done", "asked to add"), lambda _p: True)
    return B.run("sandwich 9 today", [records.moves(turn)["records"], later], check=release)


def test_a_refusal_of_the_words_goes_on():
    assert loop({"status": "abstain", "reason": "no_action", "tool": "meetings"}).move == "input"


def test_a_screen_stays_final():
    assert loop({"status": "abstain", "reason": "unsupported"}).move == "records"
