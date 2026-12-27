import json

from organ.internal.memory_review import review


def kinds(*texts):
    rows = [(f"s{i}", t) for i, t in enumerate(texts)]
    return [(c.kind, c.older, c.newer) for c in review(rows)]


def test_repeats_merge_into_the_newest():
    assert kinds("My sister's name is Priya.", "my sister's name is priya") == [("repeat", "s0", "s1")]
    assert kinds("I'm a nurse", "I am a nurse") == [("repeat", "s0", "s1")]


def test_a_stated_change_retires_the_old_value():
    assert kinds("my dentist is Dr. Weber", "my dentist is now Dr. Silva") == [("replaced", "s0", "s1")]
    assert kinds("I live in Leeds", "actually I live in York") == [("replaced", "s0", "s1")]


def test_two_values_without_a_change_word_both_stay():
    assert kinds("my friend is Ana", "my friend is Bo") == [("conflict", "s0", "s1")]
    assert kinds("I like tea", "my car is red") == []


def test_server_pass_marks_and_logs_but_keeps_everything(tmp_path, monkeypatch):
    import api_graph_memory
    import api_memory_review

    path = api_graph_memory._path(str(tmp_path), "default")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([{"id": "a", "text": "I live in Leeds", "superseded": False},
                                {"id": "b", "text": "I now live in York", "superseded": False}]))
    assert api_memory_review.review_user(str(tmp_path), "default") == 1
    rows = json.loads(path.read_text())
    assert [r["superseded"] for r in rows] == [True, False] and len(rows) == 2
    assert "replaced" in path.with_name("memory_review.jsonl").read_text()
    assert api_memory_review.review_user(str(tmp_path), "default") == 0
