"""The turn graph: commits, rollback that carries through, staged changes, save and load."""
import pytest

from organ.graph.errors import GraphError
from organ.graph.turn_graph import TurnGraph


def done(text):
    return {"status": "done", "text": text}


def test_a_request_is_fulfilled_by_support_not_by_a_miss():
    g = TurnGraph()
    r = g.request("lunch plus VAT")
    g.add("miss", {"status": "missing"}, "math", for_=r)
    assert g.status(r) == "open" and not g.can_finish()
    g.add("value", done("84"), "records", for_=r)
    assert g.status(r) == "open"                          # the head has not said so yet
    g.mark(r, "fulfilled", "")
    assert g.status(r) == "fulfilled" and g.can_finish()


def test_revert_carries_to_everything_built_on_it():
    g = TurnGraph()
    a = g.request("the VAT rate")
    b = g.request("add it to that", needs=a)
    rate = g.add("evidence", done("10%"), "documents", for_=a)
    total = g.add("value", done("92.4"), "math", for_=b, parents=(rate,))
    g.mark(a, "fulfilled", "")
    g.mark(b, "fulfilled", "")
    assert g.can_finish()
    g.revert(rate, "rate for another year")
    assert total not in g.nodes() and g.status(a) == g.status(b) == "open"
    assert g.open_requests() == [a]                       # b waits for a again
    assert total in g.nodes(live_only=False)             # still on record
    assert g.commits[-1]["decision"] == "repair"


def test_a_change_waits_for_fulfilment_and_checks_what_was_there():
    records = {("meetings", "m1"): None}
    g = TurnGraph()
    a, b = g.request("book it"), g.request("and tell me the total")
    g.stage(a, "meetings", "m1", None, {"title": "Sync"}, "schedule")
    assert g.staged_value("meetings", "m1") == {"title": "Sync"}
    assert records[("meetings", "m1")] is None
    read = lambda s, k: records[(s, k)]
    write = lambda d: records.__setitem__((d["store"], d["key"]), d["after"])
    with pytest.raises(GraphError):
        g.apply(read, write)                              # b is still open
    g.add("value", done("5"), "math", for_=b)
    g.mark(a, "fulfilled", "")
    g.mark(b, "fulfilled", "")
    records[("meetings", "m1")] = {"title": "Someone else"}
    with pytest.raises(GraphError):
        g.apply(read, write)
    records[("meetings", "m1")] = None
    assert len(g.apply(read, write)) == 1 and records[("meetings", "m1")] == {"title": "Sync"}
    assert g.apply(read, write) == []                     # never twice


def test_a_reverted_change_never_reaches_the_records():
    g = TurnGraph()
    a = g.request("save it")
    change = g.stage(a, "notes", "x", None, "y", "memory")
    g.revert(change, "wrong note")
    g.add("evidence", done("kept"), "memory", for_=a)
    g.mark(a, "fulfilled", "")
    written = []
    assert g.apply(lambda s, k: None, written.append) == [] and written == []


def test_waiting_and_save_load():
    g = TurnGraph()
    a = g.request("cancel the meeting")
    g.mark(a, "waiting", "which one?")
    again = TurnGraph.from_jsonl(g.to_jsonl())
    assert again.status(a) == "waiting" and again.open_requests() == []
    again.add("evidence", done("the 3pm one"), "user", for_=a)
    again.mark(a, "fulfilled", "")
    assert again.status(a) == "fulfilled"
    with pytest.raises(GraphError):
        TurnGraph.from_jsonl("\n".join(g.to_jsonl().splitlines()[1:]))


def test_a_rolled_back_answer_is_remembered_as_rejected():
    from organ.graph.turn_graph import TurnGraph

    g = TurnGraph()
    request = g.request("how tall is it?")
    node = g.add("evidence", {"status": "done", "text": "wrong", "move": "engine"}, "engine", for_=request)
    assert not g.rejected("how tall is it?")
    g.revert(node, "not it")
    assert g.rejected("how tall is it?") and not g.rejected("something else")
