"""Shapes found by reading real replies on 30 Dec 2026: a greeting cut in two, a file called by its
name, saved lines nobody read, an explanation nobody judged. Topics here are not the ones they were found on."""
from datetime import datetime, timezone

import pytest

import api_big_loop
from core_py import explain_route, sqlite_store
from organ.graph import which_file
from organ.graph.trace import NULL_TURN
from rebartools import tool_ctl

NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)
FILES = [which_file.Held(n, NOW) for n in ("harbour_rules.txt", "kiln-log-2025.csv", "minutes.md")]


@pytest.mark.parametrize("said,whole,inner", [
    ("what do the harbour rules say about dogs?", "harbour_rules.txt", "what do it say about dogs?"),
    ("who signed the harbour rules?", "harbour_rules.txt", "who signed it?"),
    ("how hot did it get in the kiln log 2025?", "kiln-log-2025.csv", "how hot did it get?"),
])
def test_a_file_is_known_by_the_words_of_its_name(said, whole, inner):
    text = which_file.named(said, [f.name for f in FILES])
    assert whole in text
    found = which_file.find(text, FILES, NOW)
    assert found.sure and found.files == (whole,) and which_file.without(text, found) == inner


@pytest.mark.parametrize("said", ["the harbour has new rules", "what were the minutes about?", "rules for the harbour"])
def test_other_words_name_no_file(said):
    assert which_file.named(said, [f.name for f in FILES]) == said


def test_two_files_called_the_same_are_not_guessed():
    assert which_file.named("open the tide table", ["tide_table.txt", "tide-table.csv"]) == "open the tide table"


@pytest.fixture()
def ctl(tmp_path):
    made = tool_ctl.ToolCtl(user="u", data=str(tmp_path))
    yield made


def ask(ctl, text):
    return api_big_loop.turn({"messages": [{"role": "user", "content": text}]}, ctl, "u", NULL_TURN, chat="t")


@pytest.mark.parametrize("said", ["hello there", "hey you", "good morning to you"])
def test_a_greeting_is_answered_as_one(ctl, said):
    got = ask(ctl, said)
    assert got["move"] in ("assistant", "heard"), got


def test_a_saved_line_is_read(ctl):
    sqlite_store.save_records(ctl.data, "notes", [{"id": "n", "text": "The gate code for the allotment is written under the blue bench"}])
    got = ask(ctl, "where is the gate code for the allotment?")
    assert got["move"] == "entries" and "under the blue bench" in got["content"]
    assert "under the blue bench" not in ask(ctl, "where is my umbrella?")["content"]


def test_an_explanation_opens_no_door_to_the_web(monkeypatch):
    from types import SimpleNamespace
    ctl = SimpleNamespace(_archive_root=lambda: "", _personal_ask=lambda _t: False)
    from organ import explain_web
    monkeypatch.setattr(explain_web, "_web_rows", lambda *a, **k: pytest.fail("explain searched by itself"))
    refused = {"status": "abstain", "reason": "no_tool"}
    assert explain_route.rescue(ctl, "explain how a kiln holds its heat", refused) is refused


def test_a_file_is_only_poured_out_when_reading_is_asked_for():
    from tool_system.loop_moves import kinds
    assert [k for k, names in kinds.FOR.items() if "read_back" in names] == ["read"] and "read_back" not in kinds.LAST + kinds.ANY + kinds.ALWAYS
