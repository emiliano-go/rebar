"""What a person handed over is read first, and what it lacks is said: not searched for, and not
made up from its raw rows."""
from types import SimpleNamespace

import pytest

from core_py import handle_gates
from core_py.registry_api import RegistryApiMixin
from organ.graph import big_loop as B
from tool_system.loop_moves import documents, engine_lanes, web

LACKS = {"status": "done", "refused": True, "tool": "docs", "action": "query", "value": "There is no town column.", "source": "kites.csv"}


def state():
    return B.State("q", ["q"])


def received(got, name="received", refused=()):
    turn = SimpleNamespace(ctl=SimpleNamespace(loop_lane=lambda lane, part: got if lane == name else None), refused=refused, files=[])
    return engine_lanes.moves(turn)[name]


def test_a_total_from_their_file_is_the_answer():
    held = state()
    obs = received({"status": "done", "tool": "docs", "action": "query", "value": "Total 12"}).run("total?", held)
    assert obs.status == "done" and 0 in held.own_file


def test_what_the_table_lacks_is_a_miss_that_keeps_the_web_out():
    held = state()
    obs = received({**LACKS, "tables": ["kites.csv"]}).run("total by town?", held)
    assert (obs.status, obs.data["lacks"], held.tables) == ("missing", True, ["kites.csv"])
    asked = []
    turn = SimpleNamespace(ctl=SimpleNamespace(web_look=lambda *a: asked.append(a), web_allowed=lambda p: True), plain=True)
    held.misses.append(("received", obs))
    assert web.moves(turn)["web"].run("total by town?", held) is None and not asked


def test_the_tables_that_were_read_are_named_to_the_documents():
    held, told = state(), []
    held.tables = ["kites.csv"]

    def answer(part, judged, kept, tables):
        told.append(tables)
        return {"answer": None, "status": "abstain", "new": 0, "judged": [], "kept": [], "why": ""}
    documents.moves(SimpleNamespace(ctl=SimpleNamespace(docs=object(), documents_answer=answer, documents_find=lambda text, among=(): {"files": [], "sure": False})))["documents"].run("total by town?", held)
    assert told == [["kites.csv"]]


@pytest.mark.parametrize("source,kept", [("kites.csv", False), ("letter.txt", True)])
def test_a_row_of_a_table_that_lacks_it_is_no_answer(monkeypatch, source, kept):
    monkeypatch.setattr(handle_gates, "_docs_first_open_answer", lambda *a: {"status": "done", "value": "x", "source": source})
    got = RegistryApiMixin.documents_answer(SimpleNamespace(), "total by town?", tables=["kites.csv"])
    assert bool(got["answer"]) is kept


def test_their_own_table_is_what_the_reply_says_when_nothing_answers():
    moves = [B.Move("a", lambda p, s: B.Obs("missing", "Which one?")), B.Move("b", lambda p, s: B.Obs("missing", "I looked", data={"looked": True})),
             B.Move("c", lambda p, s: B.Obs("missing", "No town column.", data={"lacks": True}))]
    assert B.run("total by town", moves).text == "No town column."
    assert B.run("total by town", moves[:2]).text == "I looked"
    assert B.run("total by town", moves[:1]).text == "Which one?"


def test_a_file_that_failed_its_check_is_said():
    obs = received(None, refused=[("kites.csv", "sha256 differs")]).run("read it", state())
    assert obs.status == "failed" and "kites.csv" in obs.text


def lane(sources, command=None, business=None, lack=None):
    me = SimpleNamespace(pending=None, _received_sources=sources, _hostile_screen=lambda t: None, _negation_screen=lambda t, low: (None, None),
                         _docs_command=lambda t, low: command, _docs_data_files=lambda: ["/x/kites.csv"], _docs_read_received=lambda: "read back",
                         _docs_read_received_ready=lambda t: False)

    def ask(text):
        me._tables_lack = lack
        return business
    me._docs_file_business = ask
    return lambda name: RegistryApiMixin.loop_lane(me, name, "total by town?")


def test_every_refusal_of_a_table_names_the_tables():
    assert lane([], business=LACKS)("received")["tables"] == ["kites.csv"]            # no prose beside it
    assert lane([], lack=LACKS)("received")["tables"] == ["kites.csv"]                # prose beside it
    assert "tables" not in lane([], business={"status": "done", "value": "12"})("received")
    assert lane([])("received") is None


def test_a_file_is_read_back_only_in_the_turn_that_brought_it():
    assert lane([("a", "/a")])("read_back") == "read back" and lane([])("read_back") is None
