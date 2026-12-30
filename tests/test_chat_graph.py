"""The chat's earlier calls and results as a graph, and what a new message may take from it."""
import json

from organ.graph import chat_graph
from organ.graph.turn_graph import TurnGraph


def _chat(*calls):
    out = [{"role": "user", "content": "please"}]
    for i, (tool, args, back) in enumerate(calls):
        out += [{"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "function": {"name": tool, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": str(i), "content": json.dumps(back)}]
    return out + [{"role": "assistant", "content": "Your code is ZZ-1."}, {"role": "user", "content": "and now that one"}]


def _supply(chat, param, tool):
    values = chat_graph.held(chat_graph.build(chat, lambda m: m["content"]))
    got = chat_graph.supply(values, lambda v: (True, v), lambda h: chat_graph.names(h, param, tool))
    return got and got[0]


def test_what_a_call_brought_is_known_by_its_tool():
    chat = _chat(("create_hive", {"name": "Clover"}, {"id": "hv_7"}))
    assert _supply(chat, "hive_id", "archive_hive") == "hv_7"
    assert _supply(chat, "id", "archive_hive") == "hv_7"
    assert _supply(chat, "id", "cancel_loan") is None
    assert _supply(chat, "loan_id", "cancel_loan") is None


def test_what_a_call_was_given_counts_too():
    assert _supply(_chat(("get_tide", {"harbour": "Looe"}, {"high": "06:10"})), "harbour", "get_wind") == "Looe"


def test_the_latest_wins_and_two_at_once_are_not_guessed():
    one, two = ("create_hive", {}, {"id": "a"}), ("create_hive", {}, {"id": "b"})
    assert _supply(_chat(one, two), "hive_id", "archive_hive") == "b"
    assert _supply(_chat(("find_hive", {}, [{"id": "a"}, {"id": "b"}])), "hive_id", "archive_hive") is None


def test_a_failed_call_brought_nothing():
    assert _supply(_chat(("create_hive", {}, {"error": "full", "id": "a"})), "hive_id", "archive_hive") is None


def test_replies_are_not_read():
    graph = chat_graph.build(_chat(("create_hive", {}, {"id": "a"})), lambda m: m["content"])
    assert "ZZ-1" not in graph.to_jsonl()


def _line(chat, asked, *found, applied=True):
    """One recorded turn, as api_big_loop.record leaves it."""
    graph = TurnGraph()
    node = graph.request(asked)
    for kind, data in found:
        if kind == "change":
            graph.stage(node, "tasks", "t1", None, data, "input")
        else:
            graph.add("evidence", {"status": "done", "text": "I found Wrong Name.", "value": "", "data": data}, "documents", for_=node)
    if applied:
        graph.written()
    return json.dumps({"chat": chat, "asked": asked, "request": asked, "turn": asked[:3], "commits": graph.commits}) + "\n"


def test_past_turns_are_read_from_their_graphs(tmp_path):
    file = tmp_path / "turn_graphs.jsonl"
    quote = {"why": {"tries": [{"status": "abstain", "why": {"picked": [0], "sentences": [{"text": "Bad Guess."}]}},
                               {"status": "done", "why": {"picked": [1], "sentences": [{"text": "x"}, {"text": "Ada runs it."}]}}]}}
    file.write_text(_line("other", "who runs it?", ("e", quote)) + _line("c", "who runs it?", ("e", quote))
                    + _line("c", "add glue", ("change", {"title": "glue", "owner": "Someone"}))
                    + _line("c", "add tar", ("change", {"title": "tar"}), applied=False))
    past = chat_graph.talk(chat_graph.join(chat_graph.recorded(file, "c", ["who runs it?", "add glue", "add tar", "never seen"])))
    assert [t.asked for t in past] == ["who runs it?", "add glue", "add tar", "never seen"]
    assert past[0].found == ("Ada runs it.",)           # not the reply's words, nor a try that failed
    assert past[1].things == ("glue",) and "Someone" not in past[1].found
    assert past[2].things == () and past[3].found == ()     # not written: it did not happen


def test_no_record_is_no_past(tmp_path):
    assert chat_graph.recorded(tmp_path / "none", "c", []) == []
    assert chat_graph.recorded(tmp_path / "none", "", []) == []
