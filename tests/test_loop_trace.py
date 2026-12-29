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
