from types import SimpleNamespace

from organ.mt_state import (
    OODAController,
    classify,
    compile_state,
    contrastive_examples,
    gate_calls,
)


def catalogue():
    return {
        "read_file": SimpleNamespace(
            name="read_file", properties={"path": {"type": "string"}},
            required=("path",)),
        "write_file": SimpleNamespace(
            name="write_file",
            properties={"path": {"type": "string"},
                        "body": {"type": "string"}},
            required=("path", "body")),
    }


def test_compile_state_reads_agent_shape():
    class Agent:
        turn_no = 2
        catalogue = catalogue()
        pending = []
        state = SimpleNamespace(
            text="write the report", cwd="/tmp", open_files=("a.txt",),
            last_result={"method": "read_file", "result": "old text"},
            missing={})

    snap = compile_state(Agent())
    assert snap.turn == 2
    assert snap.text == "write the report"
    assert snap.cwd == "/tmp"
    assert snap.last_method == "read_file"
    assert snap.available == ("read_file", "write_file")
    assert "cwd=/tmp" in snap.lines()


def test_classify_four_way_actions():
    cat = catalogue()
    empty = compile_state({"available": list(cat), "text": "do it"})
    assert classify(empty, [{"read_file": {"path": "a.txt"}}], cat).mode == "execute"
    ask = classify(empty, [{"read_file": {}}], cat)
    assert ask.mode == "ask"
    assert ask.missing["read_file"] == ("path",)
    decline = classify(empty, [{"delete_everything": {}}], cat)
    assert decline.mode == "decline"
    pending = compile_state({"available": list(cat), "pending": ["finish"],
                             "pending_method": "read_file"})
    assert classify(pending, [], cat).mode == "retrieve"


def test_gate_calls_rejects_a_batch_with_invalid_call():
    cat = catalogue()
    snap = compile_state({"available": list(cat)})
    calls = [{"read_file": {"path": "a.txt"}}, {"read_file": {}},
             {"nope": {}}]
    assert gate_calls(snap, calls, cat) == []
    assert gate_calls(snap, calls[:1], cat) == [{"read_file": {"path": "a.txt"}}]


def test_ooda_step_exposes_orientation_and_decision():
    cat = catalogue()
    agent = SimpleNamespace(
        turn_no=1, catalogue=cat, pending=[], text="write report",
        state=SimpleNamespace(text="write report", cwd="/tmp", open_files=(),
                              last_result={}, missing={}))
    result = OODAController().step(
        agent, [{"write_file": {"path": "r.txt", "body": "ok"}}], cat)
    assert result.orient == ()
    assert result.decision.mode == "execute"


def test_state_contrastive_examples_all_match_labels():
    examples = contrastive_examples(catalogue())
    assert [e["label"] for e in examples] == [
        "execute", "ask", "retrieve", "decline"]
    assert all(e["valid"] for e in examples)
