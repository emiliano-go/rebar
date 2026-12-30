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


def _user(text):
    return {"role": "user", "content": text}


def _text(message):
    return message["content"]


def test_own_steps_and_the_clients_calls_are_one_past(tmp_path):
    file = tmp_path / "turn_graphs.jsonl"
    file.write_text(_line("c", "add glue", ("change", {"title": "glue"})) + _line("c", "make a hive"))
    chat = [_user("add glue"), {"role": "assistant", "content": "ok"}, _user("make a hive"),
            *_chat(("create_hive", {"name": "Clover"}, {"id": "hv_7"}))[1:3], _user("close it")]
    past = chat_graph.whole(chat, chat_graph.recorded(file, "c", ["add glue", "make a hive"]), _text)
    assert [s.line for s in chat_graph.steps(past)] == ["create: title glue", "create_hive: with name Clover, gave id hv_7"]
    assert "close it" not in past.to_jsonl()
    id_ = next(h for h in chat_graph.held(past) if h.value == "hv_7")
    assert chat_graph.where(past, id_.node) == "mak/n3"


def test_where_a_value_stands_does_not_move_when_the_chat_grows():
    first = [_user("one"), *_chat(("create_hive", {}, {"id": "a"}))[1:3]]
    short = chat_graph.whole([*first, _user("x")], [], _text)
    long = chat_graph.whole([*first, _user("x"), _user("y")], [], _text)
    assert {chat_graph.where(g, h.node) for g in (short, long) for h in chat_graph.held(g)} == {"turn 0/n3"}


def test_only_a_request_nothing_came_of_is_left_open():
    call = _chat(("create_hive", {}, {"id": "a"}))[1:3]
    assert chat_graph.left_open(chat_graph.whole([_user("weigh it"), _user("ok?")], [], _text)) == "weigh it"
    assert chat_graph.left_open(chat_graph.whole([_user("weigh it"), *call, _user("ok?")], [], _text)) == ""
    assert chat_graph.left_open(TurnGraph()) == ""


def test_the_turn_in_hand_goes_on_top_as_the_next_one():
    """The same graph as if the turn in hand were already recorded: what is proven of `join` holds."""
    turns = [json.loads(_line("c", "a", ("change", {"title": "glue"}))), json.loads(_line("c", "b", ("e", {})))]
    past, now = chat_graph.join(turns[:1]), TurnGraph(turns[1]["commits"])
    before = past.commits, now.commits
    got, want = chat_graph.extend(past, now), chat_graph.join([turns[0], {**turns[1], "turn": ""}])
    assert got.commits == want.commits and (past.commits, now.commits) == before
    assert chat_graph.extend(past, TurnGraph()).commits == past.commits


def test_every_round_sees_the_past_and_what_this_turn_did():
    from organ.graph import big_loop
    seen = []

    class Head:
        def decide(self, view):
            seen.append(view.before)
            return big_loop.Decision("continue" if len(seen) == 1 else "finish")
    past = chat_graph.join([json.loads(_line("c", "add glue", ("change", {"title": "glue"})))])

    def move(name):
        return big_loop.Move(name, lambda part, state: big_loop.Obs("done", name, data={"n": len(chat_graph.steps(state.past))}))
    got = big_loop.run("who?", [move("one"), move("two")], head=Head(), past=past)
    assert got.data["n"] == 1 and [v[0] for v in seen] == ["create: title glue"] * 2 and all(len(v) == 2 for v in seen)


def test_a_sum_is_a_step_with_its_figures():
    turn = json.loads(_line("c", "what is 12 times 7?", ("e", {"result": {"tool": "calculator", "expression": "12 * 7", "result": "84"}})))
    assert [x.line for x in chat_graph.steps(chat_graph.join([turn]))] == ["calculation: of 12 * 7, result 84"]


def test_the_head_is_trained_on_the_lines_it_will_read():
    from training.understand import next_data
    entry = {"title": "glue", "amount": 4}
    assert next_data.past("saved", entry).line == [x.line for x in chat_graph.steps(chat_graph.join([json.loads(_line("c", "a", ("change", entry)))]))][0]
    assert next_data.past("worked out", {"of": "12 * 7", "result": "84"}).line == "calculation: of 12 * 7, result 84"
    called = next_data.past("called", {"verb": "get", "kind": "hive", "title": "Clover", "count": 3})
    chat = [_user("a"), *_chat(("get_hive", {"name": "Clover"}, {"count": 3}))[1:3], _user("b")]
    assert called.line == chat_graph.steps(chat_graph.whole(chat, [], _text))[0].line


def test_every_field_the_data_talks_about_is_in_the_line():
    from training.understand import next_data
    for fields in next_data.FIELDS:
        assert all(f in next_data.past("saved", dict.fromkeys(fields, "x")).line for f in fields)
