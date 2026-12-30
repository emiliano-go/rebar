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


def test_a_change_word_never_hides_a_fact_about_something_else():
    assert kinds("I am allergic to peanuts", "I'm now vegetarian") == [("conflict", "s0", "s1")]
    assert kinds("My sister is a nurse", "my sister is now in Leeds") == [("conflict", "s0", "s1")]
    assert kinds("I live in a flat", "I now live in York") == [("conflict", "s0", "s1")]


def _saved(tmp_path, *texts):
    import api_graph_memory

    path = api_graph_memory._path(str(tmp_path), "default")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([{"id": str(i), "text": t, "superseded": False}
                                for i, t in enumerate(texts)]))
    return path


def test_a_conflict_is_logged_once(tmp_path):
    import api_memory_review

    path = _saved(tmp_path, "my friend is Ana", "my friend is Bo")
    api_memory_review.review_user(str(tmp_path), "default")
    api_memory_review.review_user(str(tmp_path), "default")
    assert path.with_name("memory_review.jsonl").read_text().count("conflict") == 1


def test_no_review_while_a_correction_waits_for_yes(tmp_path, monkeypatch):
    import types

    import api_graph_memory
    import api_memory_review

    path = _saved(tmp_path, "I live in Leeds", "I now live in York")
    waiting = types.SimpleNamespace()
    monkeypatch.setitem(api_graph_memory._USERS, str(path), waiting)
    monkeypatch.setitem(api_graph_memory._WAITING, "default\x1fone chat", object())
    assert api_memory_review.review_user(str(tmp_path), "default") == 0
    assert api_graph_memory._USERS[str(path)] is waiting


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
