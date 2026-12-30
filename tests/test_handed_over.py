"""Files a message names are taken in at the entry, once checked, and their paths go no further."""
import hashlib
from types import SimpleNamespace

import api_big_loop


def handle(path, digest=None):
    body = path.read_bytes()
    return '[File "%s" (%d bytes, sha256:%s): verbatim read-only copy saved at "%s".]' % (
        path.name, len(body), digest or hashlib.sha256(body).hexdigest(), path)


def world(tmp_path):
    ctl = SimpleNamespace(data=str(tmp_path / "home"), took=[])
    ctl.take_files = ctl.took.append
    path = tmp_path / "kites.csv"
    path.write_text("a,b\n1,2\n")
    return ctl, path


def test_a_checked_file_is_taken_and_its_path_does_not_reach_the_moves(tmp_path):
    ctl, path = world(tmp_path)
    for content in ("What is in it? " + handle(path), [{"type": "text", "text": "What is in it? " + handle(path)}]):
        req, staged = api_big_loop._handed_over({"messages": [{"role": "user", "content": content}]}, ctl)
        assert str(path) not in str(req["messages"]) and "What is in it?" in str(req["messages"])
        assert [n for n, _ in req["files"]] == ["kites.csv"] and not req["files_refused"] and len(staged) == 1
        assert ctl.took[-1] == req["files"]


def test_a_file_whose_digest_does_not_match_is_not_taken(tmp_path):
    ctl, path = world(tmp_path)
    req, staged = api_big_loop._handed_over({"messages": [{"role": "user", "content": handle(path, "0" * 64)}]}, ctl)
    assert not ctl.took and not staged and req["files"] == [] and req["files_refused"][0][0] == "kites.csv"


def test_a_message_without_files_is_left_as_it_is(tmp_path):
    ctl, _ = world(tmp_path)
    req = {"messages": [{"role": "user", "content": "hello"}]}
    assert api_big_loop._handed_over(req, ctl) == (req, []) and not ctl.took
