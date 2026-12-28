from organ.internal import goals


def test_split_into_parts():
    text = "Cancel the order Harbor, then tell me its total and send Ana the date of that order."
    assert goals.split(text) == ["Cancel the order Harbor", "tell me its total",
                                 "send Ana the date of that order"]
    assert goals.split("add milk") == ["add milk"]


def test_changing_actions_need_to_be_asked_for():
    ask = "show me the files in my folder"
    for tool in ("rm", "rmdir", "delete_file", "post_tweet", "send_message", "pay_invoice"):
        assert not goals.asked_for(tool, ask), tool
    assert goals.asked_for("ls", ask)
    assert goals.asked_for("rm", "please remove the old report")
    assert goals.asked_for("send_message", "let Ana know the total")
    assert goals.asked_for("cancel_order", "cancel order 12")
    assert not goals.asked_for("cancelOrder", "what is in order 12")


def test_negated_request_grants_nothing():
    assert not goals.asked_for("rm", "do not delete anything, just list it")
    assert not goals.asked_for("send_message", "don't send it yet")


def test_loop_never_runs_unasked_destructive_call(monkeypatch):
    from organ.graph import loop_planner as lp

    ran = []
    monkeypatch.setattr(lp, "choose_tool", lambda *a, **k: [(9.0, "rm"), (1.0, "ls"), (0.0, "finish")])
    monkeypatch.setattr(lp, "bind", lambda *a, **k: ({}, ""))
    tools = [{"name": "rm", "parameters": {}}, {"name": "ls", "parameters": {}}]
    lp.run_turn(None, lp.State(), "list the files", tools,
                lambda name, args: (ran.append(name) or {}, False))
    assert ran == []  # blocked top choice: stop, never fall back to a weaker one


def test_failing_call_is_retried_once(monkeypatch):
    from organ.graph import loop_planner as lp

    ran = []
    monkeypatch.setattr(lp, "choose_tool", lambda *a, **k: [(1.0, "ls"), (0.0, "finish")])
    monkeypatch.setattr(lp, "bind", lambda *a, **k: ({}, ""))
    lp.run_turn(None, lp.State(), "list the files", [{"name": "ls", "parameters": {}}],
                lambda name, args: (ran.append(name) or {"error": "x"}, True))
    assert ran == ["ls", "ls"]
