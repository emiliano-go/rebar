import json

import pytest

from organ.graph import big_loop
from organ.graph.big_loop import Move, Obs


def test_a_node_keeps_everything_the_move_reported():
    def move(part, state):
        return Obs("done", "four", data={"trace": "Math: done", "gate": {"probability": 0.9}})

    result = big_loop.run("two and two?", [Move("math", move)])
    nodes = [n["data"] for n in result.state.graph.nodes().values() if "move" in n["data"]]
    assert nodes[0]["data"]["gate"] == {"probability": 0.9}


def test_a_turn_that_crashes_leaves_its_graph(tmp_path):
    import api_big_loop

    def boom(part, state):
        raise ValueError("broken organ")

    with pytest.raises(ValueError) as caught:
        big_loop.run("two and two?", [Move("math", boom)])
    api_big_loop.record(str(tmp_path), "two and two?", "crashed", caught.value.graph)
    line = json.loads((tmp_path / "turn_graphs.jsonl").read_text())
    assert line["status"] == "crashed" and line["commits"]


def test_every_run_is_timed_with_its_try_and_why_the_part_stopped():
    def reads_on(part, state):
        return Obs("missing", "try %d" % state.attempt, data={"more": state.attempt < 2, "refused": True})

    result = big_loop.run("Do the thing.", [Move("reads", reads_on), Move("idle", lambda p, s: None)])
    runs = [e for e in result.state.log if "move" in e]
    assert [(e["move"], e["attempt"], e["round"]) for e in runs] == [("reads", 1, 1), ("idle", 1, 1), ("reads", 2, 2)]
    assert all(e["ms"] >= 0 for e in runs)
    assert result.state.log[-1] == {"part": runs[0]["part"], "rounds": 2, "stop": "nothing new"}


def test_a_crash_names_the_organ_and_the_turn_says_one_line_without_the_request(tmp_path, capsys):
    import api_big_loop

    def boom(part, state):
        raise ValueError("broken organ")

    with pytest.raises(ValueError) as caught:
        big_loop.run("a private question?", [Move("math", boom)])
    api_big_loop.record(str(tmp_path), "a private question?", "crashed: ValueError: x", caught.value.graph,
                        loop=caught.value.loop, turn="t1", ms=3.0)
    line = json.loads((tmp_path / "turn_graphs.jsonl").read_text())
    ran = [e for e in line["loop"] if e.get("move") == "math"]      # after what was read off the words
    assert ran[0]["outcome"] == "crashed" and ran[0]["error"] == "ValueError"
    said = capsys.readouterr().err
    assert "rebar error crash move=math" in said
    assert "turn=t1 status=crashed" in said and "crashed=math" in said and "private" not in said


def test_the_report_summarises_without_quoting_anyone(tmp_path):
    import runpy

    report = runpy.run_path("scripts/loop_report.py")["report"]
    turn = {"ms": 40.0, "status": "done", "request": "a private question?", "loop": [
        {"part": 0, "move": "web", "outcome": "done", "action": "finish", "attempt": 2, "ms": 30.0,
         "judged": [{"way": "alone", "outcome": "refused", "stage": "subject", "decision": None}]},
        {"part": 0, "stop": "finish", "rounds": 2}]}
    out = report([turn])
    assert "('web', 2)" in out and "('web', 'alone', 'subject')" in out and "private" not in out


def test_each_level_says_more_and_only_trace_says_the_words(monkeypatch, capsys):
    def said(level):
        monkeypatch.setenv("REBAR_OBSERVE", level)
        big_loop.run("a private question?", [Move("math", lambda p, s: Obs("done", "a private answer"))])
        return capsys.readouterr().err

    assert said("off") == "" and said("info") == ""
    debug = said("debug")
    assert "rebar debug move" in debug and "move=math" in debug and "rebar debug stop" in debug
    assert "private" not in debug
    assert "private question" in said("trace")
    monkeypatch.setenv("REBAR_OBSERVE", "loud")
    with pytest.raises(ValueError):
        said("loud")
