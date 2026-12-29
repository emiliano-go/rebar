"""The question's own results are read before a name from the passages is searched for."""
from organ import web_find, web_loop


def test_unread_results_come_before_a_second_hop(monkeypatch):
    done = []
    monkeypatch.setattr(web_loop._Run, "missing", lambda self: [])
    monkeypatch.setattr(web_loop._Run, "read", lambda self, reason, limit: done.append(reason) or True)
    monkeypatch.setattr(web_loop._Run, "search", lambda self, q, reason: done.append(reason) or True)
    monkeypatch.setattr(web_find, "hop_entity", lambda passages, terms: "Bond Capital")
    run = web_loop._Run("What is the capital of Canada?", dict(web_loop.DEFAULT_BUDGET), None)
    assert run.next_round()
    assert done == ["next sites"]
