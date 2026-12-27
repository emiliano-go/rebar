import os
from types import SimpleNamespace


class _Call:
    def __init__(self, name, args=None):
        self.name = name
        self.args = args or {}

    def render(self):
        return "%s(%s)" % (self.name, ", ".join("%s=%r" % (k, v) for k, v in self.args.items()))


class _Agent:
    def __init__(self):
        self.turn_text = "please do the task"
        self.state = SimpleNamespace(last_result={})
        self.calls = []

    def replay(self, calls):
        self.calls = list(calls)
        return ["ok" for _ in calls], {}


def test_precondition_filter_removes_redundant_helper(monkeypatch):
    from organ.mt_precondition_organ import filter_plan
    monkeypatch.setenv("REBAR_MT_PRECONDITION_ORGAN", "1")
    agent = _Agent()
    calls = [_Call("get_symbol_by_name", {"name": "AAPL"}),
             _Call("get_stock_info", {"symbol": "AAPL"})]
    out = filter_plan(agent, "get stock price for AAPL", calls)
    assert [c.name for c in out] == ["get_stock_info"]


def test_empty_guard_requires_evidence_and_score(monkeypatch):
    from organ.mt_empty_guard import should_retry
    monkeypatch.setenv("REBAR_EMPTY_TURN_GUARD", "1")
    method = SimpleNamespace(name="add_to_watchlist")
    assert not should_retry(method, [(0.5, "add_to_watchlist")], action_evidence=True)
    assert should_retry(method, [(2.5, "add_to_watchlist")], action_evidence=True)
    assert not should_retry(None, [(5.0, "x")], action_evidence=True)


def test_pending_goal_fires_once():
    from organ.mt_pending import PendingGoal
    item = SimpleNamespace(text="send it", reason="missing:message",
                           method=SimpleNamespace(name="send_message"), args={})
    goal = PendingGoal.from_item(item, 3)
    assert goal.method == "send_message"
    assert goal.missing_params == ["message"]
    assert goal.origin_turn == 3
    assert goal.fire() and not goal.fire()


def test_order_format_topological_and_types():
    from organ.mt_order_format import order_and_format
    class M:
        required = ["symbol"]
        params = ["symbol"]
        properties = {"symbol": {"type": "string"}}
        def __init__(self): self.name = "get_stock_info"; self.description = "Get stock info"
        def param_type(self, p): return "string"
        def param_desc(self, p): return "stock symbol"
    agent = SimpleNamespace(method=lambda name: M() if name == "get_stock_info" else None)
    calls = [_Call("get_stock_info", {"symbol": "AAPL"})]
    out = order_and_format(agent, calls)
    assert out[0].name == "get_stock_info"
